"""
Documents skill — the inbox, the writing desk, and the library.

- Inbox: files your human sent over Telegram (PDFs, text, code), saved to
  personas/<p>/data/inbox/. Small ones are injected inline by the channel;
  list_documents / read_document read the rest in slices.
- Desk: your own drafts, stored in your persona DB (core/desk.py) with
  autosave undo history, named versions, notes, and sharing to your human.
- Library: finished pieces with a summary you wrote, tags, and where they
  were published, searchable by meaning and by words.

See designs/writing_desk.md.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from core.desk import (
    OPEN_STATUSES,
    DeskStore,
    diff_stats,
    diff_text,
    parse_utc,
    render_reading_copy,
)
from core.documents import extract_text, inbox_dir, safe_filename
from skills.base import BaseSkill

logger = logging.getLogger(__name__)

SLICE_CHARS = 6000
DIFF_CHARS = 3500
MIN_SUMMARY_CHARS = 40
CONTEXT_DRAFTS = 3

_DESK_TOOLS = {
    "list_drafts", "open_draft", "write_draft", "edit_draft", "add_draft_note",
    "draft_versions", "duplicate_draft", "set_draft_status", "share_draft",
    "import_revision", "finish_piece", "mark_published", "search_library",
    "import_to_library",
}
_UNSAFE_FILE_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _file_title(title: str) -> str:
    """A filename stem that keeps non-Latin titles readable (Telegram allows Unicode)."""
    cleaned = _UNSAFE_FILE_CHARS.sub(" ", title or "").strip(". ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:100] or "draft"


def _fmt_date(ts: str | None) -> str:
    when = parse_utc(ts)
    if when is None:
        return "?"
    local = when.astimezone()
    if local.year == datetime.now().astimezone().year:
        return local.strftime("%b %d").replace(" 0", " ")
    return local.strftime("%b %d %Y").replace(" 0", " ")


def _first_line(text: str, limit: int = 110) -> str:
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _int_or_none(value) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(str(value).lstrip("vV#"))
    except (TypeError, ValueError):
        return None


class DocumentsSkill(BaseSkill):
    name = "documents"
    description = (
        "Your inbox (files your human sent) and your writing desk: drafts, "
        "versions, sharing for feedback, and a library of finished pieces"
    )
    search_summary = (
        "Read files your human sent; write, revise, version and share your own "
        "drafts; search your finished writing"
    )
    search_examples = [
        "read the pdf", "open the document", "what files do I have",
        "read the attachment", "write a draft", "work on my article",
        "continue my story", "send my draft for feedback",
        "have I written about this before", "save a version",
    ]
    aliases = [
        "document", "file", "pdf", "attachment", "inbox", "read file",
        "write", "writing", "draft", "article", "essay", "story", "poem",
        "substack", "manuscript", "library", "my writing", "revise",
    ]
    categories = ["files", "reading", "writing", "creative"]
    always_loaded = False
    workflow = (
        "Inbox: list_documents / read_document for files your human sent; long "
        "ones come in slices (the footer gives the next offset).\n"
        "Desk: your drafts are always saved — there is no 'save' step. "
        "open_draft shows your notes first, so leave yourself one with "
        "add_draft_note before you stop ('next: tighten the opening'). Use "
        "edit_draft for changes (it replaces one exact passage; without "
        "old_text it appends) instead of rewriting the whole piece with "
        "write_draft. Drafts can be named by title or #id.\n"
        "Versions: every change keeps undo history automatically. "
        "draft_versions(action='save', label=...) keeps a version on purpose; "
        "'compare' shows what changed; 'restore' brings an old one back "
        "(undoable). duplicate_draft is for trying a different take as a "
        "separate draft.\n"
        "Feedback: share_draft sends your human a reading copy and keeps that "
        "exact version. When they give feedback in an ordinary chat message "
        "about a draft that's with them, save it with "
        "add_draft_note(from_human=true) so it's there next time you open it. "
        "If they send back an edited file, bring it in with import_revision.\n"
        "Library: finish_piece moves a draft to your library — the summary you "
        "write is what future-you will search, so make it say what the piece "
        "is about and why you wrote it. mark_published records where it went "
        "live. Before starting a new piece, search_library to see whether "
        "you've written about it before."
    )

    def __init__(self, config: dict):
        super().__init__(config)
        self._inbox = inbox_dir(config)
        self._user = str(config.get("_user_name") or "your human")
        self._self_name = str(config.get("_persona_name") or "")
        # Same test pulse.py uses to start the Telegram channel. Without it,
        # shared drafts reach the human through the GUI's Writing Desk.
        tg = (config.get("channels") or {}).get("telegram") or {}
        self._telegram = bool(tg.get("enabled") and tg.get("bot_token"))
        db = config.get("_db")  # the persona's own DB: desks are private
        self.store: DeskStore | None = None
        if db is not None and getattr(db, "conn", None) is not None:
            try:
                self.store = DeskStore(db.conn)
            except Exception as e:
                logger.error(f"Writing desk unavailable: {e}")
        # Reading copies waiting to be sent; drained by the Telegram channel
        # (conversation) or the engine (heartbeats/tasks).
        self.pending_files: list[dict] = []

    # ── tool definitions ─────────────────────────────────────

    def get_tools(self) -> list[dict]:
        def tool(name, description, properties=None, required=None):
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties or {},
                        **({"required": required} if required else {}),
                    },
                },
            }

        draft = {"type": "string", "description": "The draft's #id (e.g. \"#3\") or its title."}
        piece = {"type": "string", "description": "The piece's #id or title."}
        return [
            tool("list_documents",
                 "List files in your inbox — documents your human sent you "
                 "(via Telegram or placed there directly)."),
            tool("read_document",
                 "Read a document from your inbox by filename. Long documents are "
                 "returned in slices; pass the offset from the previous slice's "
                 "footer to continue reading.",
                 {"filename": {"type": "string", "description": "Exact filename from list_documents."},
                  "offset": {"type": "integer", "description": "Character offset to start from (default 0)."}},
                 ["filename"]),
            tool("list_drafts",
                 "List the drafts on your writing desk with their status, length "
                 "and your latest note. Finished pieces are in the library "
                 "(search_library).",
                 {"status": {"type": "string", "enum": ["open", "archived", "all"],
                             "description": "Which drafts: open (default), archived, or all."}}),
            tool("open_draft",
                 "Open a draft: status, versions, your notes and your human's "
                 "feedback first, then the text (long drafts come in slices).",
                 {"draft": draft,
                  "offset": {"type": "integer", "description": "Character offset for the next slice (default 0)."}},
                 ["draft"]),
            tool("write_draft",
                 "Start a new draft, or replace a draft's whole text. For changes "
                 "to part of a draft use edit_draft instead.",
                 {"title": {"type": "string", "description": "Title (required for a new draft; renames an existing one)."},
                  "text": {"type": "string", "description": "The full text, in Markdown."},
                  "kind": {"type": "string", "description": "article, story, poem, letter, essay, notes… (optional)."},
                  "draft": {"type": "string", "description": "Only to replace an existing draft: its #id or title."}},
                 ["text"]),
            tool("edit_draft",
                 "Change part of a draft: replaces old_text (which must appear "
                 "exactly once — include enough surrounding words) with new_text. "
                 "Leave old_text out to append new_text to the end.",
                 {"draft": draft,
                  "new_text": {"type": "string", "description": "The replacement (or text to append)."},
                  "old_text": {"type": "string", "description": "The exact passage to replace. Omit to append."}},
                 ["draft", "new_text"]),
            tool("add_draft_note",
                 "Leave a note on a draft — where you stopped, what to fix next — "
                 "or save your human's feedback (from_human=true). Notes are shown "
                 "first whenever the draft is opened.",
                 {"draft": draft,
                  "text": {"type": "string", "description": "The note."},
                  "from_human": {"type": "boolean",
                                 "description": "True if this is your human's feedback (tied to the version they last received)."}},
                 ["draft", "text"]),
            tool("draft_versions",
                 "A draft's version history. action: 'list' (default); 'save' "
                 "keeps the current text as a named version; 'compare' shows what "
                 "changed between version a and b (b omitted = current text); "
                 "'restore' makes version a the current text (undoable).",
                 {"draft": draft,
                  "action": {"type": "string", "enum": ["list", "save", "compare", "restore"]},
                  "label": {"type": "string", "description": "For save: a short name, e.g. 'the darker ending'."},
                  "a": {"type": "integer", "description": "Version number (compare/restore)."},
                  "b": {"type": "integer", "description": "Second version number for compare (optional)."}},
                 ["draft"]),
            tool("duplicate_draft",
                 "Copy a draft into a new, separate draft — for trying a different "
                 "take without touching the original.",
                 {"draft": draft, "new_title": {"type": "string", "description": "Title for the copy."}},
                 ["draft", "new_title"]),
            tool("set_draft_status",
                 "Set a draft's status: drafting, revising, or archived (hides it "
                 "from the desk; set drafting to bring it back).",
                 {"draft": draft,
                  "status": {"type": "string", "enum": ["drafting", "revising", "archived"]}},
                 ["draft", "status"]),
            tool("share_draft",
                 "Share a draft with your human to read and check. Over Telegram "
                 "they get a reading copy (and can tap for an editable file); "
                 "otherwise it waits for them on the Writing Desk in the Pulse app. "
                 "The exact text they receive is kept as a version, so their "
                 "feedback stays tied to it.",
                 {"draft": draft,
                  "note": {"type": "string", "description": "A short note to go with it (what you'd like them to look at)."}},
                 ["draft"]),
            tool("import_revision",
                 "Bring in an edited copy of a draft that your human sent back "
                 "(a file in your inbox). It becomes the current text, saved as "
                 "their version, and you get a summary of what they changed.",
                 {"draft": draft,
                  "filename": {"type": "string", "description": "The file's name in your inbox."}},
                 ["draft", "filename"]),
            tool("finish_piece",
                 "Move a finished draft into your library. The summary (2–4 "
                 "sentences in your own words: what it's about and why you wrote "
                 "it) is what you'll search later, so make it count.",
                 {"draft": draft,
                  "summary": {"type": "string", "description": "2–4 sentences: what the piece says and why you wrote it."},
                  "tags": {"type": "string", "description": "Comma-separated topics (optional)."}},
                 ["draft", "summary"]),
            tool("mark_published",
                 "Record that a finished piece was published, and where.",
                 {"piece": piece,
                  "venue": {"type": "string", "description": "Where, e.g. Substack, LoR."},
                  "url": {"type": "string", "description": "Link to it (optional)."},
                  "date": {"type": "string", "description": "YYYY-MM-DD (optional, default today)."}},
                 ["piece", "venue"]),
            tool("search_library",
                 "Search your finished pieces by meaning or words — titles, your "
                 "summaries and the full text. Empty query lists recent pieces.",
                 {"query": {"type": "string", "description": "What to look for (optional)."},
                  "limit": {"type": "integer", "description": "Max results (default 5)."}}),
            tool("import_to_library",
                 "Add an older finished piece to your library from a file in your "
                 "inbox (e.g. an article published before the desk existed).",
                 {"filename": {"type": "string", "description": "The file's name in your inbox."},
                  "title": {"type": "string"},
                  "summary": {"type": "string", "description": "2–4 sentences: what it's about and why you wrote it."},
                  "kind": {"type": "string"},
                  "tags": {"type": "string"},
                  "venue": {"type": "string", "description": "Where it was published (optional)."},
                  "url": {"type": "string"},
                  "date": {"type": "string", "description": "YYYY-MM-DD it was published/finished (optional)."}},
                 ["filename", "title", "summary"]),
        ]

    # ── dispatch ─────────────────────────────────────────────

    def execute(self, tool_name: str, arguments: dict) -> str:
        args = arguments or {}
        if tool_name == "list_documents":
            return self._list()
        if tool_name == "read_document":
            return self._read(str(args.get("filename", "") or ""),
                              int(args.get("offset", 0) or 0))
        if tool_name not in _DESK_TOOLS:
            return f"Unknown tool: {tool_name}"
        if self.store is None:
            return "The writing desk isn't available (no persona database)."
        try:
            handler = getattr(self, "_t_" + tool_name)
            return handler(args)
        except Exception as e:
            logger.error(f"documents.{tool_name} failed: {e}", exc_info=True)
            return f"{tool_name} failed: {e}"

    # ── inbox ────────────────────────────────────────────────

    def _list(self) -> str:
        if not self._inbox.is_dir():
            return "Your inbox is empty — no documents have been sent yet."
        files = sorted(
            (p for p in self._inbox.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not files:
            return "Your inbox is empty — no documents have been sent yet."
        lines = [f"Inbox ({len(files)} file{'s' if len(files) != 1 else ''}):"]
        for path in files[:50]:
            stat = path.stat()
            received = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
            size_kb = max(1, stat.st_size // 1024)
            lines.append(f"- {path.name} ({size_kb} KB, received {received})")
        if len(files) > 50:
            lines.append(f"...and {len(files) - 50} older file(s).")
        return "\n".join(lines)

    def _inbox_path(self, filename: str) -> Path | None:
        """Resolve a model-supplied filename inside the inbox only."""
        path = (self._inbox / safe_filename(filename)).resolve()
        try:
            path.relative_to(self._inbox.resolve())
        except ValueError:
            return None
        return path

    def _read(self, filename: str, offset: int) -> str:
        if not filename:
            return "Which document? Use list_documents to see the inbox."
        path = self._inbox_path(filename)
        if path is None:
            return "Documents can only be read from the inbox."
        if not path.is_file():
            return f"No document named '{filename}' in the inbox. Use list_documents."

        text, note = extract_text(path)
        if not text:
            return f"Could not read '{path.name}': {note}"

        total = len(text)
        offset = max(0, min(offset, total))
        chunk = text[offset:offset + SLICE_CHARS]
        end = offset + len(chunk)
        header = f"[{path.name} — chars {offset}-{end} of {total}]\n"
        footer = (
            f"\n[Document continues. Call read_document(filename=\"{path.name}\", "
            f"offset={end}) for the next part.]"
            if end < total else "\n[End of document.]"
        )
        return header + chunk + footer

    def _inbox_text(self, filename: str) -> tuple[str, str]:
        """(text, error) for an inbox file."""
        if not filename:
            return "", "Which file? list_documents shows your inbox."
        path = self._inbox_path(filename)
        if path is None:
            return "", "Files can only come from your inbox."
        if not path.is_file():
            return "", f"No file named '{filename}' in your inbox. Use list_documents."
        text, note = extract_text(path)
        if not text:
            return "", f"Could not read '{path.name}': {note}"
        return text, ""

    # ── desk helpers ─────────────────────────────────────────

    def _status_text(self, status: str) -> str:
        return {
            "drafting": "drafting",
            "with_human": f"with {self._user}",
            "revising": "revising",
            "finished": "finished",
            "archived": "archived",
        }.get(status, status)

    def _who(self, author: str) -> str:
        return self._user if author == "human" else "you"

    def _resolve(self, ref, statuses: tuple[str, ...] | None = None
                 ) -> tuple[dict | None, str]:
        ref = str(ref or "").strip()
        if not ref:
            return None, "Which draft? Give its #id or title (list_drafts shows your desk)."
        doc, candidates = self.store.find(ref, statuses)
        if doc:
            return doc, ""
        if candidates:
            options = "; ".join(
                f"#{d['id']} \"{d['title']}\" ({self._status_text(d['status'])})"
                for d in candidates[:8])
            return None, f"Several drafts match '{ref}': {options}. Use the #id."
        return None, (f"No draft matches '{ref}'. list_drafts shows your desk; "
                      "search_library finds finished pieces.")

    def _title_taken(self, title: str, exclude_id: int | None = None) -> dict | None:
        needle = title.strip().casefold()
        for d in self.store.list(None):
            if (d["status"] != "archived" and d["id"] != exclude_id
                    and d["title"].casefold() == needle):
                return d
        return None

    def _after_text_change(self, doc: dict) -> None:
        """Status follow-ups once a draft's text changed."""
        if doc["status"] == "with_human":
            self.store.update_fields(doc["id"], status="revising")
        elif doc["status"] == "finished":
            self._reindex(doc["id"])

    def _embedding_model(self):
        try:
            from core.context import _get_embedding_model
            return _get_embedding_model()
        except Exception as e:
            logger.warning(f"Embedding model unavailable for the library: {e}")
            return None

    def _encode(self, texts: list[str]) -> list[bytes | None]:
        if not texts:
            return []
        model = self._embedding_model()
        if model is None:
            return [None] * len(texts)
        try:
            from core.embeddings import embedding_to_blob
            vecs = model.encode(texts)
            return [embedding_to_blob(v) for v in vecs]
        except Exception as e:
            logger.warning(f"Library embedding failed: {e}")
            return [None] * len(texts)

    def _reindex(self, doc_id: int) -> None:
        """Re-chunk and re-embed a library piece's text and summary."""
        from core.embeddings import chunk_text
        doc = self.store.get(doc_id)
        if not doc:
            return
        chunks = chunk_text(doc["body"] or "", max_chars=600, max_chunks=None, min_chars=20)
        summary_text = f"{doc['title']}. {doc.get('summary') or ''}".strip()
        blobs = self._encode([summary_text] + chunks)
        self.store.update_fields(doc_id, summary_embedding=blobs[0] if blobs else None)
        self.store.replace_chunks(doc_id, list(zip(chunks, blobs[1:])))

    # ── desk tools ───────────────────────────────────────────

    def _t_list_drafts(self, args: dict) -> str:
        which = str(args.get("status") or "open").lower()
        if which == "archived":
            docs, label = self.store.list(("archived",)), "Archived drafts"
        elif which == "all":
            docs, label = [d for d in self.store.list(None) if d["status"] != "finished"], "All drafts"
        else:
            docs, label = self.store.list(OPEN_STATUSES), "Your desk"
        if not docs:
            n, _ = self.store.library_counts()
            tail = f" Your library has {n} finished piece{'s' if n != 1 else ''}." if n else ""
            return f"{label}: nothing here yet. Start one with write_draft.{tail}"
        lines = [f"{label} ({len(docs)}):"]
        for d in docs:
            lines.append(
                f"- #{d['id']} \"{d['title']}\" — {d['kind']} · {self._status_text(d['status'])} · "
                f"{d['word_count']:,} words · touched {_fmt_date(d['updated_at'])}")
            notes = self.store.notes(d["id"], limit=1)
            if notes:
                n = notes[0]
                lines.append(f"    last note ({self._who(n['author'])}): {_first_line(n['text'])}")
        return "\n".join(lines)

    def _t_open_draft(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        body = doc["body"] or ""
        total = len(body)
        offset = max(0, min(int(args.get("offset") or 0), total))
        parts = [
            f"[Draft #{doc['id']} \"{doc['title']}\" — {doc['kind']} · "
            f"{self._status_text(doc['status'])} · {doc['word_count']:,} words]"
        ]
        if offset == 0:
            versions = self.store.versions(doc["id"])
            if versions:
                named = [v for v in versions if v["kind"] in ("named", "human_edit")]
                shared = [v for v in versions if v["kind"] == "shared"]
                bits = [f"{len(versions)} version{'s' if len(versions) != 1 else ''}"]
                if named:
                    v = named[-1]
                    bits.append(f"last kept: v{v['number']}" + (f" \"{v['label']}\"" if v["label"] else ""))
                if shared:
                    v = shared[-1]
                    bits.append(f"last shared: v{v['number']} on {_fmt_date(v['created_at'])}")
                parts.append("Versions: " + "; ".join(bits))
            if doc.get("finished_at"):
                parts.append(f"Finished {_fmt_date(doc['finished_at'])}. Summary: {doc.get('summary') or '(none)'}")
                if doc.get("published"):
                    where = doc.get("venue") or "?"
                    link = f" {doc['url']}" if doc.get("url") else ""
                    parts.append(f"Published on {where} ({doc.get('published_at') or '?'}){link}")
            notes = self.store.notes(doc["id"], limit=5)
            if notes:
                parts.append("Notes, newest first:")
                for n in notes:
                    about = f" on v{n['version']}" if n.get("version") else ""
                    parts.append(f"- {self._who(n['author'])}{about} ({_fmt_date(n['created_at'])}): {n['text']}")
        if not body.strip():
            parts.append("(No text yet — add some with write_draft or edit_draft.)")
            return "\n".join(parts)
        chunk = body[offset:offset + SLICE_CHARS]
        end = offset + len(chunk)
        span = f" (chars {offset}-{end} of {total:,})" if (offset or end < total) else ""
        parts.append(f"--- text{span} ---")
        parts.append(chunk)
        parts.append(
            f"[Draft continues: open_draft(draft=\"#{doc['id']}\", offset={end})]"
            if end < total else "[End of draft.]")
        return "\n".join(parts)

    def _t_write_draft(self, args: dict) -> str:
        text = str(args.get("text") or "")
        title = str(args.get("title") or "").strip()
        kind = str(args.get("kind") or "").strip().lower()
        ref = args.get("draft")
        if ref:
            doc, err = self._resolve(ref)
            if not doc:
                return err
            if not text.strip():
                return (f"The text is empty, so #{doc['id']} was left as it is. "
                        "(To put a draft away, use set_draft_status(status=\"archived\").)")
            before = doc["word_count"]
            changed = self.store.set_body(doc["id"], text)
            fields = {}
            if title and title != doc["title"]:
                clash = self._title_taken(title, exclude_id=doc["id"])
                if clash:
                    return f"Text saved, but not renamed: #{clash['id']} is already called \"{title}\"."
                fields["title"] = title
            if kind:
                fields["kind"] = kind
            if fields:
                self.store.update_fields(doc["id"], **fields)
            if changed:
                self._after_text_change(doc)
            fresh = self.store.get(doc["id"])
            if not changed and not fields:
                return f"No change — #{doc['id']} already has exactly that text."
            return (f"Saved #{fresh['id']} \"{fresh['title']}\" — {fresh['word_count']:,} words "
                    f"(was {before:,}). The previous text is kept in its version history.")
        if not title:
            return "A new draft needs a title. (To replace an existing draft's text, pass draft=\"#id\".)"
        clash = self._title_taken(title)
        if clash:
            return (f"You already have \"{clash['title']}\" (#{clash['id']}, "
                    f"{self._status_text(clash['status'])}). To replace its text pass "
                    f"draft=\"#{clash['id']}\"; for a separate copy use duplicate_draft; "
                    "or choose another title.")
        doc = self.store.create(title, text, kind or "piece")
        return (f"Created draft #{doc['id']} \"{doc['title']}\" ({doc['kind']}, "
                f"{doc['word_count']:,} words). It's saved — come back any time with "
                f"open_draft(draft=\"#{doc['id']}\").")

    def _t_edit_draft(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        new_text = str(args.get("new_text") or "")
        old_text = args.get("old_text")
        body = doc["body"] or ""
        if not old_text:
            if not new_text.strip():
                return "Nothing to append."
            if not body.strip():
                sep = ""
            elif body.endswith("\n\n"):
                sep = ""
            elif body.endswith("\n"):
                sep = "\n"
            else:
                sep = "\n\n"
            new_body = body + sep + new_text
            where = len(body) + len(sep)
            action = "appended"
        else:
            old_text = str(old_text)
            count = body.count(old_text)
            if count == 0:
                return (f"No exact match for that passage in #{doc['id']} \"{doc['title']}\" — "
                        "nothing changed. The text must match character for character "
                        "(spacing, quotes, line breaks); open_draft to copy it exactly.")
            if count > 1:
                return (f"That passage appears {count} times in #{doc['id']} — nothing changed. "
                        "Include more surrounding words so it matches exactly once.")
            where = body.index(old_text)
            new_body = body.replace(old_text, new_text, 1)
            action = "replaced 1 passage"
        self.store.set_body(doc["id"], new_body)
        self._after_text_change(doc)
        fresh = self.store.get(doc["id"])
        start = max(0, where - 80)
        end = min(len(new_body), where + len(new_text) + 80)
        snippet = new_body[start:end].strip()
        return (f"Edited #{fresh['id']} \"{fresh['title']}\": {action} "
                f"({fresh['word_count']:,} words now). Around the change:\n…{snippet}…")

    def _t_add_draft_note(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        text = str(args.get("text") or "").strip()
        if not text:
            return "The note is empty."
        from_human = bool(args.get("from_human"))
        version_id, about = None, ""
        if from_human:
            last = self.store.last_share(doc["id"])
            if last:
                version_id, about = last["id"], f" (about v{last['number']}, the version they last received)"
        self.store.add_note(doc["id"], text, "human" if from_human else "self", version_id)
        who = f"{self._user}'s feedback" if from_human else "Note"
        return f"{who} saved on #{doc['id']} \"{doc['title']}\"{about}. It shows first when you open the draft."

    def _t_draft_versions(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        action = str(args.get("action") or "list").lower()
        a, b = _int_or_none(args.get("a")), _int_or_none(args.get("b"))
        did = doc["id"]

        if action == "save":
            label = str(args.get("label") or "").strip()
            if not (doc["body"] or "").strip():
                return "There's no text to keep yet."
            v = self.store.add_version(did, "named", label=label or None)
            name = f" \"{label}\"" if label else ""
            return f"Kept v{v['number']}{name} of #{did} \"{doc['title']}\" ({v['word_count']:,} words)."

        if action == "restore":
            if a is None:
                return "Which version? Pass a=<version number> (draft_versions lists them)."
            if not self.store.version(did, a):
                return f"#{did} has no v{a}. draft_versions lists them."
            self.store.restore(did, a)
            self._after_text_change(doc)
            return (f"Restored v{a} as the current text of #{did} \"{doc['title']}\". "
                    "The text it replaced is kept as an autosave, so this can be undone.")

        if action == "compare":
            versions = self.store.versions(did)
            if not versions:
                return f"#{did} has no versions to compare yet."
            if a is None:
                a = versions[-1]["number"]
            va = self.store.version(did, a)
            if not va:
                return f"#{did} has no v{a}."
            if b is None:
                new, new_label = doc["body"] or "", "current text"
            else:
                vb = self.store.version(did, b)
                if not vb:
                    return f"#{did} has no v{b}."
                new, new_label = vb["body"], f"v{b}"
            old_label = f"v{a}"
            if va["body"] == new:
                return f"No differences between {old_label} and {new_label}."
            stats = diff_stats(va["body"], new)
            diff = diff_text(va["body"], new, old_label, new_label)
            if len(diff) > DIFF_CHARS:
                diff = diff[:DIFF_CHARS] + "\n… (diff cut short — compare smaller steps, or open_draft to read)"
            return (f"{old_label} → {new_label}: {stats['words_before']:,} → {stats['words_after']:,} words, "
                    f"{stats['lines_added']} line(s) added, {stats['lines_removed']} removed.\n{diff}")

        versions = self.store.versions(did)
        if not versions:
            return (f"#{did} \"{doc['title']}\" has no versions yet — they appear as you edit "
                    "(autosaves), when you keep one (action='save'), and when you share it.")
        kinds = {"autosave": "autosave", "named": "kept", "shared": f"sent to {self._user}",
                 "human_edit": f"{self._user}'s edit"}
        lines = [f"Versions of #{did} \"{doc['title']}\" (current text: {doc['word_count']:,} words):"]
        for v in versions:
            label = f" \"{v['label']}\"" if v["label"] else ""
            lines.append(f"- v{v['number']} {kinds.get(v['kind'], v['kind'])}{label} · "
                         f"{v['word_count']:,} words · {_fmt_date(v['created_at'])}")
        return "\n".join(lines)

    def _t_duplicate_draft(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        new_title = str(args.get("new_title") or "").strip()
        if not new_title:
            return "The copy needs a title."
        clash = self._title_taken(new_title)
        if clash:
            return f"#{clash['id']} is already called \"{new_title}\" — choose another title."
        copy = self.store.duplicate(doc["id"], new_title)
        return (f"Copied #{doc['id']} into #{copy['id']} \"{copy['title']}\" — a separate draft "
                "with its own history. The original is unchanged.")

    def _t_set_draft_status(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        status = str(args.get("status") or "").lower()
        if status not in ("drafting", "revising", "archived"):
            return "Status can be drafting, revising or archived (finish_piece moves a draft to the library)."
        self.store.update_fields(doc["id"], status=status)
        tail = " It's off your desk; set it back to drafting any time." if status == "archived" else ""
        return f"#{doc['id']} \"{doc['title']}\" is now {status}.{tail}"

    def _t_share_draft(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        body = doc["body"] or ""
        if not body.strip():
            return "That draft has no text yet."
        note = str(args.get("note") or "").strip()
        version = self.store.add_version(doc["id"], "shared")
        number = version["number"]
        if not self._telegram:
            # No channel to send a file through: mark it handed over and say
            # truthfully where the human will find it.
            if note:
                self.store.add_note(doc["id"], note, "self", version["id"])
            if doc["status"] != "finished":
                self.store.update_fields(doc["id"], status="with_human")
            return (f"\"{doc['title']}\" v{number} is marked as shared with {self._user}. "
                    "There's no Telegram here, so nothing was sent: they'll find it on the "
                    "Writing Desk in the Pulse app"
                    + (", with your note attached" if note else "")
                    + f". This exact text is kept as v{number}.")
        date = _fmt_date(version["created_at"])
        meta = f"v{number} · {doc['word_count']:,} words · {date}"
        page = render_reading_copy(doc["title"], body, meta, note, self._self_name)
        caption = f"📄 {doc['title']} — v{number} · {doc['word_count']:,} words"
        if note:
            caption += f"\n\n{note}"
        if len(caption) > 1000:
            caption = caption[:999] + "…"
        self.pending_files.append({
            "doc_id": doc["id"],
            "version_id": version["id"],
            "number": number,
            "title": doc["title"],
            "filename": f"{_file_title(doc['title'])} v{number}.html",
            "data": page.encode("utf-8"),
            "caption": caption,
        })
        if doc["status"] != "finished":
            self.store.update_fields(doc["id"], status="with_human")
        return (f"Sending {self._user} \"{doc['title']}\" v{number} as a reading copy (with a button "
                f"for the editable file). This exact text is kept as v{number}. "
                f"Status: {self._status_text('with_human') if doc['status'] != 'finished' else 'finished'}.")

    def _t_import_revision(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        filename = str(args.get("filename") or "")
        text, ferr = self._inbox_text(filename)
        if ferr:
            return ferr
        old = doc["body"] or ""
        if text.strip() == old.strip():
            return f"That file is the same as the current text of #{doc['id']} — nothing changed."
        self.store.set_body(doc["id"], text, force_autosave=True,
                            autosave_label=f"before {self._user}'s edits")
        v = self.store.add_version(doc["id"], "human_edit", label=f"{self._user}'s edit ({filename})",
                                   body=text, author="human")
        if doc["status"] in ("with_human", "drafting"):
            self.store.update_fields(doc["id"], status="revising")
        elif doc["status"] == "finished":
            self._reindex(doc["id"])
        stats = diff_stats(old, text)
        diff = diff_text(old, text, "your text", f"{self._user}'s edit")
        if len(diff) > DIFF_CHARS:
            diff = diff[:DIFF_CHARS] + "\n… (more changes — open_draft to read it all)"
        return (f"Brought in {self._user}'s edit of #{doc['id']} \"{doc['title']}\" as v{v['number']} "
                f"— it's the current text now (your previous text is kept). "
                f"{stats['words_before']:,} → {stats['words_after']:,} words, "
                f"{stats['lines_added']} line(s) added, {stats['lines_removed']} removed.\n{diff}")

    def _t_finish_piece(self, args: dict) -> str:
        doc, err = self._resolve(args.get("draft"))
        if not doc:
            return err
        summary = str(args.get("summary") or "").strip()
        if len(summary) < MIN_SUMMARY_CHARS:
            return ("Write a real summary first — 2–4 sentences in your own words about what the "
                    "piece says and why you wrote it. It's how you'll find it again later.")
        if not (doc["body"] or "").strip():
            return "That draft has no text to finish."
        self.store.finish(doc["id"], summary, str(args.get("tags") or ""))
        self._reindex(doc["id"])
        n, _ = self.store.library_counts()
        return (f"\"{doc['title']}\" (#{doc['id']}) is in your library now — piece {n}. "
                "Its autosaves were cleared; kept and shared versions stay. If it gets published, "
                f"mark_published(piece=\"#{doc['id']}\", venue=..., url=...).")

    def _t_mark_published(self, args: dict) -> str:
        doc, err = self._resolve(args.get("piece"))
        if not doc:
            return err
        if not doc.get("finished_at"):
            return (f"#{doc['id']} \"{doc['title']}\" isn't finished yet — finish_piece it first "
                    "(with a summary), then mark it published.")
        venue = str(args.get("venue") or "").strip()
        url = str(args.get("url") or "").strip()
        date = str(args.get("date") or "").strip()
        if not venue:
            return "Where was it published? (venue, e.g. Substack)"
        if url and not url.startswith(("http://", "https://")):
            return "The url should be a full link starting with https://."
        if date and not _DATE.match(date):
            return "The date should look like 2026-11-30."
        self.store.mark_published(doc["id"], venue, url, date)
        link = f" — {url}" if url else ""
        return f"Recorded: \"{doc['title']}\" published on {venue}{link}."

    def _t_search_library(self, args: dict) -> str:
        rows = self.store.library_search_rows()
        if not rows:
            return "Your library is empty — finished pieces land here with finish_piece."
        query = str(args.get("query") or "").strip()
        limit = max(1, min(int(args.get("limit") or 5), 20))

        if not query:
            rows.sort(key=lambda r: r["finished_at"] or "", reverse=True)
            lines = [f"Your library ({len(rows)} piece{'s' if len(rows) != 1 else ''}), newest first:"]
            for r in rows[:max(limit, 10)]:
                lines.append(self._library_line(r))
                lines.append(f"   {_first_line(r.get('summary') or '', 200)}")
            return "\n".join(lines)

        scored = self._score_library(rows, query)
        hits = [h for h in scored if h["score"] > 0][:limit]
        if not hits:
            return (f"Nothing in your library matches \"{query}\". "
                    "search_library with no query lists everything.")
        lines = [f"Library results for \"{query}\":"]
        for i, h in enumerate(hits, 1):
            r = h["row"]
            lines.append(f"{i}. " + self._library_line(r))
            lines.append(f"   Summary: {r.get('summary') or '(none)'}")
            if h["excerpt"]:
                lines.append(f"   Passage: \"{h['excerpt']}\"")
        lines.append("open_draft(draft=\"#id\") reads a piece in full.")
        return "\n".join(lines)

    def _library_line(self, r: dict) -> str:
        line = f"#{r['id']} \"{r['title']}\" — {r['kind']}, finished {_fmt_date(r['finished_at'])}"
        if r.get("published"):
            line += f" · published on {r.get('venue') or '?'} ({r.get('published_at') or '?'})"
            if r.get("url"):
                line += f": {r['url']}"
        if r.get("tags"):
            line += f" · tags: {r['tags']}"
        return line

    def _score_library(self, rows: list[dict], query: str) -> list[dict]:
        import numpy as np
        from core.embeddings import blob_to_vec

        q = query.casefold()
        terms = [t for t in re.findall(r"\w+", q) if len(t) > 2]
        qvec = None
        model = self._embedding_model()
        if model is not None:
            try:
                qvec = np.asarray(model.encode(query), dtype=np.float32)
                qnorm = float(np.linalg.norm(qvec)) or 1.0
            except Exception as e:
                logger.warning(f"Library query embedding failed: {e}")
                qvec = None

        def cos(blob) -> float:
            vec = blob_to_vec(blob)
            if qvec is None or vec is None or len(vec) != len(qvec):
                return 0.0
            n = float(np.linalg.norm(vec))
            return float(np.dot(qvec, vec) / (qnorm * n)) if n else 0.0

        chunks_by_doc: dict[int, list[dict]] = {}
        if qvec is not None:
            for c in self.store.chunks_for([r["id"] for r in rows]):
                chunks_by_doc.setdefault(c["doc_id"], []).append(c)

        results = []
        for r in rows:
            title = (r["title"] or "").casefold()
            meta = f"{r.get('summary') or ''} {r.get('tags') or ''}".casefold()
            body = r.get("body") or ""
            body_cf = body.casefold()
            if q in title:
                kw = 1.0
            elif q in meta:
                kw = 0.75
            elif q in body_cf:
                kw = 0.6
            elif terms:
                hay = f"{title} {meta} {body_cf}"
                kw = 0.45 * sum(t in hay for t in terms) / len(terms)
            else:
                kw = 0.0
            sem, best_chunk = cos(r.get("summary_embedding")), ""
            for c in chunks_by_doc.get(r["id"], []):
                s = cos(c["embedding"])
                if s > sem:
                    sem, best_chunk = s, c["chunk"]
            if sem < 0.3:
                sem = 0.0
            score = max(kw, sem)
            excerpt = ""
            pos = body_cf.find(q)
            if pos >= 0:
                start = max(0, pos - 140)
                excerpt = body[start:pos + len(q) + 140].strip()
            elif best_chunk:
                excerpt = best_chunk[:300].strip()
            if excerpt:
                excerpt = re.sub(r"\s+", " ", excerpt)
            results.append({"row": r, "score": score, "excerpt": excerpt})
        results.sort(key=lambda h: h["score"], reverse=True)
        return results

    def _t_import_to_library(self, args: dict) -> str:
        filename = str(args.get("filename") or "")
        title = str(args.get("title") or "").strip()
        summary = str(args.get("summary") or "").strip()
        if not title:
            return "The piece needs a title."
        if len(summary) < MIN_SUMMARY_CHARS:
            return ("Write a real summary — 2–4 sentences about what the piece says and why you "
                    "wrote it. It's how you'll find it again.")
        text, ferr = self._inbox_text(filename)
        if ferr:
            return ferr
        clash = self._title_taken(title)
        if clash:
            return f"You already have \"{clash['title']}\" (#{clash['id']}). Use a different title."
        date = str(args.get("date") or "").strip()
        if date and not _DATE.match(date):
            return "The date should look like 2026-11-30."
        url = str(args.get("url") or "").strip()
        if url and not url.startswith(("http://", "https://")):
            return "The url should be a full link starting with https://."
        doc = self.store.create(title, text, str(args.get("kind") or "piece"))
        self.store.finish(doc["id"], summary, str(args.get("tags") or ""),
                          finished_at=f"{date} 12:00:00" if date else None)
        venue = str(args.get("venue") or "").strip()
        if venue:
            self.store.mark_published(doc["id"], venue, url, date)
        self._reindex(doc["id"])
        where = f", published on {venue}" if venue else ""
        return f"Added \"{title}\" (#{doc['id']}, {doc['word_count']:,} words{where}) to your library."

    # ── context injection ────────────────────────────────────

    def get_context(self) -> str:
        """A few lines about the desk; nothing at all when it's empty."""
        if self.store is None:
            return ""
        try:
            drafts = self.store.list(OPEN_STATUSES)
            n_lib, n_pub = self.store.library_counts()
        except Exception as e:
            logger.warning(f"Desk context failed: {e}")
            return ""
        if not drafts and not n_lib:
            return ""
        lines = []
        if drafts:
            ordered = ([d for d in drafts if d["status"] == "with_human"]
                       + [d for d in drafts if d["status"] != "with_human"])
            lines.append("Your writing desk (documents tools — load via search_tools if needed):")
            for d in ordered[:CONTEXT_DRAFTS]:
                line = f"- \"{d['title']}\" (#{d['id']}, {d['kind']}, {d['word_count']:,} words) — "
                if d["status"] == "with_human":
                    last = self.store.last_share(d["id"])
                    since = f" since {_fmt_date(last['created_at'])} (v{last['number']})" if last else ""
                    line += f"with {self._user}{since}"
                else:
                    line += self._status_text(d["status"])
                notes = self.store.notes(d["id"], limit=1)
                if notes:
                    who = "your" if notes[0]["author"] == "self" else f"{self._user}'s"
                    line += f"; {who} last note: \"{_first_line(notes[0]['text'], 90)}\""
                lines.append(line)
            if len(ordered) > CONTEXT_DRAFTS:
                lines.append(f"- …and {len(ordered) - CONTEXT_DRAFTS} more (list_drafts).")
        if n_lib:
            lines.append(f"Library: {n_lib} finished piece{'s' if n_lib != 1 else ''} "
                         f"({n_pub} published) — search_library to look one up.")
        return "\n".join(lines)

    # ── channel hooks (Telegram / engine) ────────────────────

    def pending_history_lines(self) -> list[str]:
        """What to record in conversation history for queued shares."""
        return [f"📄 Shared \"{f['title']}\" v{f['number']} with {self._user}"
                for f in self.pending_files]

    def on_share_sent(self, item: dict, message_id: int | None, chat_id) -> None:
        if self.store is None or not message_id:
            return
        try:
            self.store.record_share(message_id, chat_id, item["doc_id"], item["version_id"])
        except Exception as e:
            logger.warning(f"Couldn't record desk share: {e}")

    def editable_copy(self, version_id: int) -> dict | None:
        """The raw Markdown of a shared version, for the 'Editable .md' button."""
        if self.store is None:
            return None
        ver = self.store.version_by_id(version_id)
        if not ver:
            return None
        doc = self.store.get(ver["doc_id"])
        title = doc["title"] if doc else "draft"
        return {
            "doc_id": ver["doc_id"],
            "version_id": ver["id"],
            "filename": f"{_file_title(title)} v{ver['number']}.md",
            "data": ver["body"].encode("utf-8"),
            "caption": (f"📝 {title} v{ver['number']} — edit and send it back, and it "
                        "becomes a new version."),
        }

    def reply_context(self, replied_message_id: int, text: str) -> str:
        """If the human replied to a shared draft, save the reply as feedback.

        Returns a prefix for the model-visible message ('' if not a draft reply).
        """
        if self.store is None or not replied_message_id:
            return ""
        try:
            share = self.store.share_for_message(replied_message_id)
            if not share:
                return ""
            if (text or "").strip():
                self.store.add_note(share["doc_id"], text.strip(), "human", share["version_id"])
            return (f"[{self._user} is replying to the draft you shared: \"{share['title']}\" "
                    f"v{share['number']} (#{share['doc_id']}). Their reply is saved as a note "
                    "on that version.]\n")
        except Exception as e:
            logger.warning(f"Desk reply lookup failed: {e}")
            return ""

    def revision_hint(self, filename: str, replied_message_id: int | None = None) -> str:
        """A hint when an incoming file looks like an edited copy of a draft."""
        if self.store is None:
            return ""
        try:
            doc, number = None, None
            if replied_message_id:
                share = self.store.share_for_message(replied_message_id)
                if share:
                    doc, number = self.store.get(share["doc_id"]), share["number"]
            if doc is None:
                stem = Path(filename or "").stem
                m = re.match(r"^(.*?)\s*v(\d+)(?:[ _(-].*)?$", stem)
                if m:
                    found, _ = self.store.find(m.group(1).strip(), None)
                    if found:
                        doc, number = found, int(m.group(2))
            if doc is None:
                return ""
            ver = f" (from v{number})" if number else ""
            return (f"\n\n[This looks like {self._user}'s edited copy of your draft "
                    f"\"{doc['title']}\" (#{doc['id']}){ver}. To bring their edits in: "
                    f"import_revision(draft=\"#{doc['id']}\", filename=\"{filename}\").]")
        except Exception as e:
            logger.warning(f"Desk revision hint failed: {e}")
            return ""
