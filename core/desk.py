"""
Writing desk store — drafts, versions, notes and the library of finished work.

Lives in the persona's own SQLite DB (private to that persona), so it works
the same on the PC and on the box and travels with every snapshot. See
designs/writing_desk.md for the reasoning.

Vocabulary:
- draft     a document on the desk (desk_documents row)
- version   a stored copy of a draft's text: autosave (undo history, pruned),
            named (taken on purpose), shared (taken when sent to the human),
            human_edit (the human's edited copy); only autosaves are pruned
- authors   'self' (the companion) or 'human'
- note      a note-to-self or the human's feedback, optionally tied to a version
- library   finished drafts (finished_at set), with a summary written by the
            companion and optional publication details
"""

from __future__ import annotations

import difflib
import html
import re
import sqlite3
import zlib
from datetime import datetime, timedelta, timezone

AUTOSAVE_INTERVAL = timedelta(minutes=10)
AUTOSAVE_KEEP = 20
DRAFT_STATUSES = ("drafting", "with_human", "revising", "finished", "archived")
OPEN_STATUSES = ("drafting", "with_human", "revising")
VERSION_KINDS = ("autosave", "named", "shared", "human_edit")

SCHEMA = """
CREATE TABLE IF NOT EXISTS desk_documents (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT NOT NULL,
    kind          TEXT NOT NULL DEFAULT 'piece',
    status        TEXT NOT NULL DEFAULT 'drafting',
    body          TEXT NOT NULL DEFAULT '',
    word_count    INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    copied_from   INTEGER REFERENCES desk_documents(id),
    summary       TEXT,
    tags          TEXT,
    finished_at   TEXT,
    published     INTEGER NOT NULL DEFAULT 0,
    venue         TEXT,
    url           TEXT,
    published_at  TEXT,
    summary_embedding BLOB
);

CREATE TABLE IF NOT EXISTS desk_versions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      INTEGER NOT NULL REFERENCES desk_documents(id),
    number      INTEGER NOT NULL,
    kind        TEXT NOT NULL,
    label       TEXT,
    body_z      BLOB NOT NULL,
    word_count  INTEGER NOT NULL,
    author      TEXT NOT NULL DEFAULT 'self',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_desk_versions_doc ON desk_versions(doc_id, number);

CREATE TABLE IF NOT EXISTS desk_notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      INTEGER NOT NULL REFERENCES desk_documents(id),
    version_id  INTEGER REFERENCES desk_versions(id),
    author      TEXT NOT NULL,
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_desk_notes_doc ON desk_notes(doc_id, id);

CREATE TABLE IF NOT EXISTS desk_shares (
    message_id  INTEGER PRIMARY KEY,
    chat_id     TEXT NOT NULL,
    doc_id      INTEGER NOT NULL,
    version_id  INTEGER NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS desk_chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      INTEGER NOT NULL REFERENCES desk_documents(id),
    chunk       TEXT NOT NULL,
    embedding   BLOB
);
CREATE INDEX IF NOT EXISTS idx_desk_chunks_doc ON desk_chunks(doc_id);
"""

# Columns for listings: everything but the (possibly long) body and blobs.
_LIST_COLUMNS = (
    "id, title, kind, status, word_count, created_at, updated_at, copied_from, "
    "summary, tags, finished_at, published, venue, url, published_at"
)

_WORD = re.compile(r"\w[\w'’-]*", re.UNICODE)


def utc_now() -> str:
    """UTC timestamp in SQLite's datetime('now') format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        try:
            dt = datetime.fromisoformat(ts)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None


def word_count(text: str) -> int:
    return len(_WORD.findall(text or ""))


def compress(text: str) -> bytes:
    return zlib.compress((text or "").encode("utf-8"), 9)


def decompress(blob: bytes) -> str:
    return zlib.decompress(blob).decode("utf-8") if blob else ""


class DeskStore:
    """All desk persistence. Takes an open sqlite3 connection (the persona DB's)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ── helpers ──────────────────────────────────────────────

    def _all(self, sql: str, params: tuple = ()) -> list[dict]:
        cur = self.conn.execute(sql, params)
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def _one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self._all(sql, params)
        return rows[0] if rows else None

    # ── documents ────────────────────────────────────────────

    def create(self, title: str, body: str = "", kind: str = "piece",
               copied_from: int | None = None) -> dict:
        now = utc_now()
        cur = self.conn.execute(
            "INSERT INTO desk_documents (title, kind, body, word_count, created_at, "
            "updated_at, copied_from) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (title.strip(), (kind or "piece").strip().lower(), body or "",
             word_count(body), now, now, copied_from),
        )
        self.conn.commit()
        return self.get(cur.lastrowid)

    def get(self, doc_id: int) -> dict | None:
        return self._one("SELECT * FROM desk_documents WHERE id = ?", (doc_id,))

    def list(self, statuses: tuple[str, ...] | None = OPEN_STATUSES) -> list[dict]:
        if statuses:
            marks = ",".join("?" * len(statuses))
            return self._all(
                f"SELECT {_LIST_COLUMNS} FROM desk_documents WHERE status IN ({marks}) "
                "ORDER BY updated_at DESC, id DESC", tuple(statuses))
        return self._all(
            f"SELECT {_LIST_COLUMNS} FROM desk_documents ORDER BY updated_at DESC, id DESC")

    def find(self, ref: str | int, statuses: tuple[str, ...] | None = None
             ) -> tuple[dict | None, list[dict]]:
        """Resolve an id ("12", "#12") or a title. Returns (doc, candidates).

        doc is None with candidates when the title is ambiguous, and None with
        no candidates when nothing matched.
        """
        text = str(ref or "").strip()
        if not text:
            return None, []
        digits = text.lstrip("#").strip()
        if digits.isdigit():
            doc = self.get(int(digits))
            if doc and (not statuses or doc["status"] in statuses):
                return doc, []
            if doc is None and text.startswith("#"):
                return None, []
        pool = self.list(statuses)
        needle = text.strip("\"'“”‘’ ").casefold()
        exact = [d for d in pool if d["title"].casefold() == needle]
        if len(exact) == 1:
            return self.get(exact[0]["id"]), []
        if len(exact) > 1:
            return None, exact
        partial = [d for d in pool if needle and needle in d["title"].casefold()]
        if len(partial) == 1:
            return self.get(partial[0]["id"]), []
        return None, partial

    def update_fields(self, doc_id: int, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(f"UPDATE desk_documents SET {cols} WHERE id = ?",
                          (*fields.values(), doc_id))
        self.conn.commit()

    def set_body(self, doc_id: int, body: str, force_autosave: bool = False,
                 autosave_label: str | None = None) -> bool:
        """Replace a draft's text, keeping an autosave of the previous text.

        An autosave is taken at most once per AUTOSAVE_INTERVAL per document,
        so a burst of small edits makes one undo point. Returns False if the
        text did not change.
        """
        doc = self.get(doc_id)
        if doc is None:
            raise KeyError(doc_id)
        old = doc["body"] or ""
        if old == body:
            return False
        if old.strip() and (force_autosave or self._autosave_due(doc_id)):
            self.add_version(doc_id, "autosave", label=autosave_label, body=old)
        fields = {"body": body, "word_count": word_count(body), "updated_at": utc_now()}
        self.update_fields(doc_id, **fields)
        return True

    def _autosave_due(self, doc_id: int) -> bool:
        last = self._one(
            "SELECT created_at FROM desk_versions WHERE doc_id = ? AND kind = 'autosave' "
            "ORDER BY id DESC LIMIT 1", (doc_id,))
        if not last:
            return True
        when = parse_utc(last["created_at"])
        return when is None or datetime.now(timezone.utc) - when >= AUTOSAVE_INTERVAL

    def duplicate(self, doc_id: int, new_title: str) -> dict:
        src = self.get(doc_id)
        if src is None:
            raise KeyError(doc_id)
        return self.create(new_title, src["body"], src["kind"], copied_from=doc_id)

    # ── versions ─────────────────────────────────────────────

    def add_version(self, doc_id: int, kind: str, label: str | None = None,
                    body: str | None = None, author: str = "self") -> dict:
        if kind not in VERSION_KINDS:
            raise ValueError(f"unknown version kind {kind!r}")
        if body is None:
            doc = self.get(doc_id)
            if doc is None:
                raise KeyError(doc_id)
            body = doc["body"] or ""
        row = self._one("SELECT COALESCE(MAX(number), 0) AS n FROM desk_versions "
                        "WHERE doc_id = ?", (doc_id,))
        number = (row["n"] if row else 0) + 1
        cur = self.conn.execute(
            "INSERT INTO desk_versions (doc_id, number, kind, label, body_z, word_count, "
            "author, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_id, number, kind, (label or None), compress(body), word_count(body),
             author, utc_now()),
        )
        self.conn.commit()
        if kind == "autosave":
            self._prune_autosaves(doc_id)
        return self._one(
            "SELECT id, doc_id, number, kind, label, word_count, author, created_at "
            "FROM desk_versions WHERE id = ?", (cur.lastrowid,))

    def _prune_autosaves(self, doc_id: int, keep: int = AUTOSAVE_KEEP) -> None:
        self.conn.execute(
            "DELETE FROM desk_versions WHERE doc_id = ? AND kind = 'autosave' AND id NOT IN "
            "(SELECT id FROM desk_versions WHERE doc_id = ? AND kind = 'autosave' "
            " ORDER BY id DESC LIMIT ?)", (doc_id, doc_id, keep))
        self.conn.commit()

    def versions(self, doc_id: int) -> list[dict]:
        return self._all(
            "SELECT id, doc_id, number, kind, label, word_count, author, created_at "
            "FROM desk_versions WHERE doc_id = ? ORDER BY number", (doc_id,))

    def version(self, doc_id: int, number: int) -> dict | None:
        row = self._one("SELECT * FROM desk_versions WHERE doc_id = ? AND number = ?",
                        (doc_id, number))
        if row:
            row["body"] = decompress(row.pop("body_z"))
        return row

    def version_by_id(self, version_id: int) -> dict | None:
        row = self._one("SELECT * FROM desk_versions WHERE id = ?", (version_id,))
        if row:
            row["body"] = decompress(row.pop("body_z"))
        return row

    def latest_version(self, doc_id: int, kinds: tuple[str, ...] | None = None) -> dict | None:
        if kinds:
            marks = ",".join("?" * len(kinds))
            return self._one(
                "SELECT id, doc_id, number, kind, label, word_count, author, created_at "
                f"FROM desk_versions WHERE doc_id = ? AND kind IN ({marks}) "
                "ORDER BY number DESC LIMIT 1", (doc_id, *kinds))
        return self._one(
            "SELECT id, doc_id, number, kind, label, word_count, author, created_at "
            "FROM desk_versions WHERE doc_id = ? ORDER BY number DESC LIMIT 1", (doc_id,))

    def restore(self, doc_id: int, number: int) -> dict:
        """Make an old version the current text; the current text is autosaved first."""
        ver = self.version(doc_id, number)
        if ver is None:
            raise KeyError(number)
        self.set_body(doc_id, ver["body"], force_autosave=True,
                      autosave_label=f"before restoring v{number}")
        return ver

    # ── notes ────────────────────────────────────────────────

    def add_note(self, doc_id: int, text: str, author: str = "self",
                 version_id: int | None = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO desk_notes (doc_id, version_id, author, text, created_at) "
            "VALUES (?, ?, ?, ?, ?)", (doc_id, version_id, author, text.strip(), utc_now()))
        self.conn.commit()
        return cur.lastrowid

    def notes(self, doc_id: int, limit: int = 5) -> list[dict]:
        """Newest first, with the version number the note is about (if any)."""
        return self._all(
            "SELECT n.id, n.author, n.text, n.created_at, v.number AS version "
            "FROM desk_notes n LEFT JOIN desk_versions v ON v.id = n.version_id "
            "WHERE n.doc_id = ? ORDER BY n.id DESC LIMIT ?", (doc_id, limit))

    # ── shares (Telegram message ↔ shared version) ───────────

    def record_share(self, message_id: int, chat_id: str | int, doc_id: int,
                     version_id: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO desk_shares (message_id, chat_id, doc_id, version_id, "
            "created_at) VALUES (?, ?, ?, ?, ?)",
            (int(message_id), str(chat_id), doc_id, version_id, utc_now()))
        self.conn.commit()

    def share_for_message(self, message_id: int) -> dict | None:
        return self._one(
            "SELECT s.message_id, s.doc_id, s.version_id, v.number, d.title "
            "FROM desk_shares s JOIN desk_versions v ON v.id = s.version_id "
            "JOIN desk_documents d ON d.id = s.doc_id WHERE s.message_id = ?",
            (int(message_id),))

    def last_share(self, doc_id: int) -> dict | None:
        return self.latest_version(doc_id, ("shared",))

    # ── library ──────────────────────────────────────────────

    def finish(self, doc_id: int, summary: str, tags: str = "",
               summary_embedding: bytes | None = None,
               finished_at: str | None = None) -> None:
        """Move a draft to the library. Autosaves are dropped; other versions stay."""
        self.update_fields(
            doc_id, status="finished", summary=summary.strip(),
            tags=(tags or "").strip() or None, summary_embedding=summary_embedding,
            finished_at=finished_at or utc_now(), updated_at=utc_now())
        self.conn.execute("DELETE FROM desk_versions WHERE doc_id = ? AND kind = 'autosave'",
                          (doc_id,))
        self.conn.commit()

    def mark_published(self, doc_id: int, venue: str, url: str = "",
                       published_at: str = "") -> None:
        self.update_fields(doc_id, published=1, venue=venue.strip(),
                           url=(url or "").strip() or None,
                           published_at=(published_at or "").strip() or utc_now()[:10])

    def replace_chunks(self, doc_id: int, chunks: list[tuple[str, bytes | None]]) -> None:
        self.conn.execute("DELETE FROM desk_chunks WHERE doc_id = ?", (doc_id,))
        self.conn.executemany(
            "INSERT INTO desk_chunks (doc_id, chunk, embedding) VALUES (?, ?, ?)",
            [(doc_id, text, blob) for text, blob in chunks])
        self.conn.commit()

    def library(self, limit: int | None = None) -> list[dict]:
        sql = (f"SELECT {_LIST_COLUMNS} FROM desk_documents WHERE finished_at IS NOT NULL "
               "ORDER BY finished_at DESC, id DESC")
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self._all(sql)

    def library_counts(self) -> tuple[int, int]:
        row = self._one(
            "SELECT COUNT(*) AS n, COALESCE(SUM(published), 0) AS p FROM desk_documents "
            "WHERE finished_at IS NOT NULL")
        return (row["n"], row["p"]) if row else (0, 0)

    def library_search_rows(self) -> list[dict]:
        """Finished pieces with everything search needs (body, summary vector)."""
        return self._all(
            "SELECT id, title, kind, summary, tags, finished_at, published, venue, url, "
            "published_at, body, summary_embedding FROM desk_documents "
            "WHERE finished_at IS NOT NULL")

    def chunks_for(self, doc_ids: list[int]) -> list[dict]:
        if not doc_ids:
            return []
        marks = ",".join("?" * len(doc_ids))
        return self._all(
            f"SELECT doc_id, chunk, embedding FROM desk_chunks WHERE doc_id IN ({marks})",
            tuple(doc_ids))


# ── diffs ────────────────────────────────────────────────────

def diff_text(old: str, new: str, old_label: str, new_label: str,
              context: int = 1) -> str:
    """Unified diff over lines (paragraphs, for prose)."""
    lines = difflib.unified_diff(
        (old or "").splitlines(), (new or "").splitlines(),
        fromfile=old_label, tofile=new_label, lineterm="", n=context)
    return "\n".join(lines)


def diff_stats(old: str, new: str) -> dict:
    a, b = (old or "").splitlines(), (new or "").splitlines()
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
    return {"lines_added": added, "lines_removed": removed,
            "words_before": word_count(old), "words_after": word_count(new)}


# ── reading copy (HTML) ──────────────────────────────────────
#
# A deliberately small Markdown subset, rendered from fully escaped text, so
# nothing the model wrote can become live HTML in a file the human opens.
# Single newlines inside a paragraph are kept as line breaks (poems).

_INLINE_RULES = [
    (re.compile(r"`([^`\n]+)`"), r"<code>\1</code>"),
    (re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*"), r"<strong>\1</strong>"),
    (re.compile(r"__(?=\S)(.+?)(?<=\S)__"), r"<strong>\1</strong>"),
    (re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])"), r"<em>\1</em>"),
    (re.compile(r"(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])"), r"<em>\1</em>"),
    (re.compile(r"~~(?=\S)(.+?)(?<=\S)~~"), r"<del>\1</del>"),
]
_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)")


def _inline(escaped: str) -> str:
    out = _LINK.sub(lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', escaped)
    for pattern, repl in _INLINE_RULES:
        out = pattern.sub(repl, out)
    return out


def markdown_to_html(text: str) -> str:
    blocks: list[str] = []
    para: list[str] = []
    quote: list[str] = []
    items: list[str] = []
    list_tag = ""

    def flush_para():
        if para:
            blocks.append("<p>" + "<br>\n".join(_inline(l) for l in para) + "</p>")
            para.clear()

    def flush_quote():
        if quote:
            inner = markdown_to_html("\n".join(quote))
            blocks.append(f"<blockquote>{inner}</blockquote>")
            quote.clear()

    def flush_list():
        nonlocal list_tag
        if items:
            lis = "".join(f"<li>{_inline(i)}</li>" for i in items)
            blocks.append(f"<{list_tag}>{lis}</{list_tag}>")
            items.clear()
        list_tag = ""

    def flush_all():
        flush_para(); flush_quote(); flush_list()

    for raw in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw.rstrip()
        stripped = line.strip()
        if raw.lstrip().startswith(">"):
            flush_para(); flush_list()
            quote.append(raw.lstrip()[1:].removeprefix(" "))
            continue
        flush_quote()
        if not stripped:
            flush_para(); flush_list()
            continue
        if re.fullmatch(r"(\*\s*){3,}|(-\s*){3,}|(_\s*){3,}", stripped):
            flush_all()
            blocks.append("<hr>")
            continue
        m = re.match(r"(#{1,6})\s+(.*)", stripped)
        if m:
            flush_all()
            level = len(m.group(1))
            blocks.append(f"<h{level}>{_inline(html.escape(m.group(2).rstrip('#').strip()))}</h{level}>")
            continue
        m = re.match(r"[-*+]\s+(.*)", stripped)
        if m:
            flush_para()
            if list_tag != "ul":
                flush_list(); list_tag = "ul"
            items.append(html.escape(m.group(1)))
            continue
        m = re.match(r"\d+[.)]\s+(.*)", stripped)
        if m:
            flush_para()
            if list_tag != "ol":
                flush_list(); list_tag = "ol"
            items.append(html.escape(m.group(1)))
            continue
        flush_list()
        para.append(html.escape(stripped))
    flush_all()
    return "\n".join(blocks)


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --bg:#fbf8f3; --fg:#26221d; --muted:#7a7066; --rule:#e4ddd2; --note:#f2ece2; --accent:#9a5b2e; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg:#1b1917; --fg:#e9e3da; --muted:#9d9488; --rule:#38332d; --note:#262320; --accent:#e0a271; }}
}}
html {{ background:var(--bg); }}
body {{ margin:0 auto; max-width:38em; padding:28px 18px 64px; color:var(--fg); background:var(--bg);
  font:1.12rem/1.7 Georgia, "Noto Serif", "Times New Roman", serif; overflow-wrap:break-word; }}
h1 {{ font-size:1.7rem; line-height:1.25; margin:0 0 .3em; }}
h2, h3, h4 {{ line-height:1.3; margin:1.6em 0 .5em; }}
.meta {{ color:var(--muted); font:.85rem/1.4 system-ui, sans-serif; margin-bottom:1.4em; }}
.note {{ background:var(--note); border-left:3px solid var(--accent); padding:.7em 1em; margin:0 0 2em;
  font:.95rem/1.5 system-ui, sans-serif; white-space:pre-wrap; }}
.note b {{ display:block; margin-bottom:.2em; }}
p {{ margin:0 0 1.05em; }}
blockquote {{ margin:1.2em 0; padding-left:1em; border-left:3px solid var(--rule); color:var(--muted); }}
hr {{ border:0; border-top:1px solid var(--rule); margin:2em 0; }}
code {{ font-size:.9em; background:var(--note); padding:.1em .3em; border-radius:3px; }}
a {{ color:var(--accent); }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="meta">{meta}</div>
{note}<article>
{body}
</article>
</body>
</html>
"""


def render_reading_copy(title: str, body: str, meta: str, note: str = "",
                        note_from: str = "") -> str:
    note_html = ""
    if note.strip():
        who = html.escape(f"A note from {note_from}" if note_from else "Note")
        note_html = f'<div class="note"><b>{who}</b>{html.escape(note.strip())}</div>\n'
    return _PAGE.format(title=html.escape(title), meta=html.escape(meta),
                        note=note_html, body=markdown_to_html(body))
