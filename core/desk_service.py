"""
Writing desk operations for the human side (the GUI).

Pure functions over a persona DB path, used two ways with identical code:
- the PC GUI calls them directly for local personas;
- `pulse_ctl.py desk ...` calls them on the box for remote personas, so the
  GUI reads and writes the *live* database there, never a stale backup.

Reads never create tables; a DB without a desk returns empty results.
Every result is JSON-serialisable.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from core.desk import (
    OPEN_STATUSES,
    DeskStore,
    decompress,
    diff_stats,
    diff_text,
    utc_now,
)

MAX_IMPORT_CHARS = 2_000_000
MAX_NOTE_CHARS = 8_000
DIFF_LIMIT = 60_000


class DeskError(Exception):
    """A user-facing failure (missing draft, bad input)."""


def _connect(db_path: Path, write: bool = False) -> sqlite3.Connection:
    db_path = Path(db_path)
    if write:
        conn = sqlite3.connect(str(db_path), timeout=10)
    else:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=10)
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def _has_desk(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='desk_documents'").fetchone()
    return bool(row)


def _rows(conn, sql: str, params: tuple = ()) -> list[dict]:
    cur = conn.execute(sql, params)
    cols = [c[0] for c in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _first_line(text: str, limit: int = 160) -> str:
    stripped = (text or "").strip()
    line = stripped.splitlines()[0] if stripped else ""
    return line if len(line) <= limit else line[: limit - 1] + "…"


def overview(db_path: Path) -> dict:
    """Drafts, library and archive — no bodies."""
    empty = {"drafts": [], "library": [], "archived": []}
    if not Path(db_path).is_file():
        return empty
    with closing(_connect(db_path)) as conn:
        if not _has_desk(conn):
            return empty
        docs = _rows(conn, (
            "SELECT id, title, kind, status, word_count, created_at, updated_at, summary, tags, "
            "finished_at, published, venue, url, published_at FROM desk_documents "
            "ORDER BY updated_at DESC, id DESC"))
        last_notes = {
            r["doc_id"]: r for r in _rows(conn, (
                "SELECT n.doc_id, n.author, n.text, n.created_at FROM desk_notes n "
                "JOIN (SELECT doc_id, MAX(id) AS id FROM desk_notes GROUP BY doc_id) m "
                "ON m.id = n.id"))
        }
        human_notes = {
            r["doc_id"]: r for r in _rows(conn, (
                "SELECT doc_id, COUNT(*) AS n, MAX(created_at) AS last_at FROM desk_notes "
                "WHERE author = 'human' GROUP BY doc_id"))
        }
        latest_version = {
            r["doc_id"]: r for r in _rows(conn, (
                "SELECT v.doc_id, v.kind, v.created_at FROM desk_versions v "
                "JOIN (SELECT doc_id, MAX(number) AS number FROM desk_versions GROUP BY doc_id) m "
                "ON m.doc_id = v.doc_id AND m.number = v.number"))
        }
        version_counts = {
            r["doc_id"]: r["n"] for r in _rows(conn, (
                "SELECT doc_id, COUNT(*) AS n FROM desk_versions GROUP BY doc_id"))
        }
        last_shared = {
            r["doc_id"]: r for r in _rows(conn, (
                "SELECT v.doc_id, v.number, v.created_at FROM desk_versions v "
                "JOIN (SELECT doc_id, MAX(number) AS number FROM desk_versions "
                "WHERE kind='shared' GROUP BY doc_id) m ON m.doc_id = v.doc_id AND m.number = v.number"))
        }
    out = {"drafts": [], "library": [], "archived": []}
    for d in docs:
        note = last_notes.get(d["id"])
        d["last_note"] = ({"author": note["author"], "text": _first_line(note["text"]),
                           "created_at": note["created_at"]} if note else None)
        # "Has he been back to it since my note?" — no resolve step, just the
        # draft's last change vs the human's latest note (same UTC format).
        # The human's own GUI edit also bumps updated_at; that isn't "him".
        hn = human_notes.get(d["id"])
        latest = latest_version.get(d["id"])
        last_change_was_human = bool(
            latest and latest["kind"] == "human_edit" and latest["created_at"] >= (d["updated_at"] or ""))
        d["human_notes"] = ({
            "count": hn["n"],
            "last_at": hn["last_at"],
            "revised_since": bool(d["updated_at"] and d["updated_at"] > hn["last_at"]
                                  and not last_change_was_human),
        } if hn else None)
        d["version_count"] = version_counts.get(d["id"], 0)
        shared = last_shared.get(d["id"])
        d["last_shared"] = ({"number": shared["number"], "created_at": shared["created_at"]}
                            if shared else None)
        d["published"] = bool(d["published"])
        if d["finished_at"]:
            out["library"].append(d)
        elif d["status"] == "archived":
            out["archived"].append(d)
        elif d["status"] in OPEN_STATUSES:
            out["drafts"].append(d)
    out["library"].sort(key=lambda d: d["finished_at"] or "", reverse=True)
    return out


def detail(db_path: Path, doc_id: int) -> dict:
    """One draft with its text, version list and notes."""
    if not Path(db_path).is_file():
        raise DeskError("This persona has no database yet.")
    with closing(_connect(db_path)) as conn:
        if not _has_desk(conn):
            raise DeskError("This persona has no writing desk yet.")
        docs = _rows(conn, (
            "SELECT id, title, kind, status, body, word_count, created_at, updated_at, "
            "copied_from, summary, tags, finished_at, published, venue, url, published_at "
            "FROM desk_documents WHERE id = ?"), (int(doc_id),))
        if not docs:
            raise DeskError(f"Draft #{doc_id} isn't on the desk.")
        doc = docs[0]
        doc["published"] = bool(doc["published"])
        versions = _rows(conn, (
            "SELECT id, number, kind, label, word_count, author, created_at FROM desk_versions "
            "WHERE doc_id = ? ORDER BY number DESC"), (int(doc_id),))
        notes = _rows(conn, (
            "SELECT n.id, n.author, n.text, n.created_at, v.number AS version "
            "FROM desk_notes n LEFT JOIN desk_versions v ON v.id = n.version_id "
            "WHERE n.doc_id = ? ORDER BY n.id DESC LIMIT 50"), (int(doc_id),))
    return {"doc": doc, "versions": versions, "notes": notes}


def version_text(db_path: Path, doc_id: int, number: int) -> dict:
    with closing(_connect(db_path)) as conn:
        if not _has_desk(conn):
            raise DeskError("This persona has no writing desk yet.")
        rows = _rows(conn, "SELECT number, kind, label, body_z, word_count, created_at "
                           "FROM desk_versions WHERE doc_id = ? AND number = ?",
                     (int(doc_id), int(number)))
    if not rows:
        raise DeskError(f"Draft #{doc_id} has no v{number}.")
    row = rows[0]
    row["body"] = decompress(row.pop("body_z"))
    return row


def diff(db_path: Path, doc_id: int, a: int, b: int | None = None) -> dict:
    """What changed from version a to version b (or to the current text)."""
    old = version_text(db_path, doc_id, a)
    if b is None:
        new_body = detail(db_path, doc_id)["doc"]["body"] or ""
        new_label = "current text"
    else:
        new = version_text(db_path, doc_id, b)
        new_body, new_label = new["body"], f"v{b}"
    text = diff_text(old["body"], new_body, f"v{a}", new_label, context=2)
    truncated = len(text) > DIFF_LIMIT
    return {
        "from": f"v{a}", "to": new_label,
        "same": old["body"] == new_body,
        "stats": diff_stats(old["body"], new_body),
        "diff": text[:DIFF_LIMIT],
        "truncated": truncated,
    }


def add_note(db_path: Path, doc_id: int, text: str) -> dict:
    """A note from the human, tied to the version they last received (if any)."""
    text = (text or "").replace("\r\n", "\n").strip()
    if not text:
        raise DeskError("The note is empty.")
    if len(text) > MAX_NOTE_CHARS:
        raise DeskError("That note is too long.")
    with closing(_connect(db_path, write=True)) as conn:
        store = DeskStore(conn)
        doc = store.get(int(doc_id))
        if not doc:
            raise DeskError(f"Draft #{doc_id} isn't on the desk.")
        last = store.last_share(doc["id"])
        note_id = store.add_note(doc["id"], text, "human", last["id"] if last else None)
    return {"note_id": note_id, "version": last["number"] if last else None}


def delete_note(db_path: Path, doc_id: int, note_id: int) -> dict:
    """Delete one of the human's own notes. Returns the row so it can be restored.

    The companion's notes-to-self are his working memory and can't be
    deleted from here.
    """
    with closing(_connect(db_path, write=True)) as conn:
        if not _has_desk(conn):
            raise DeskError("This persona has no writing desk yet.")
        rows = _rows(conn, "SELECT id, doc_id, version_id, author, text, created_at FROM desk_notes "
                           "WHERE id = ? AND doc_id = ?", (int(note_id), int(doc_id)))
        if not rows:
            raise DeskError("That note isn't there anymore.")
        note = rows[0]
        if note["author"] != "human":
            raise DeskError("Only your own notes can be deleted.")
        with conn:
            conn.execute("DELETE FROM desk_notes WHERE id = ?", (note["id"],))
    return {"deleted": note}


def restore_note(db_path: Path, doc_id: int, note: dict) -> dict:
    """Undo delete_note: put the row back with its id, version and date."""
    if not isinstance(note, dict) or note.get("author") != "human":
        raise DeskError("Nothing to restore.")
    text = str(note.get("text") or "").strip()
    if not text or len(text) > MAX_NOTE_CHARS:
        raise DeskError("Nothing to restore.")
    with closing(_connect(db_path, write=True)) as conn:
        if not _has_desk(conn):
            raise DeskError("This persona has no writing desk yet.")
        if not conn.execute("SELECT 1 FROM desk_documents WHERE id = ?", (int(doc_id),)).fetchone():
            raise DeskError(f"Draft #{doc_id} isn't on the desk.")
        version_id = note.get("version_id")
        if version_id is not None and not conn.execute(
                "SELECT 1 FROM desk_versions WHERE id = ? AND doc_id = ?",
                (int(version_id), int(doc_id))).fetchone():
            version_id = None  # that version was pruned meanwhile
        note_id = int(note["id"]) if note.get("id") is not None else None
        if note_id is not None and conn.execute(
                "SELECT 1 FROM desk_notes WHERE id = ?", (note_id,)).fetchone():
            note_id = None  # never overwrite another note
        with conn:
            cur = conn.execute(
                "INSERT INTO desk_notes (id, doc_id, version_id, author, text, created_at) "
                "VALUES (?, ?, ?, 'human', ?, ?)",
                (note_id, int(doc_id), version_id, text,
                 str(note.get("created_at") or "") or utc_now()))
    return {"note_id": cur.lastrowid}


def import_edit(db_path: Path, doc_id: int, text: str, base_updated_at: str = "",
                label: str = "edited in the GUI") -> dict:
    """Make the human's edited text the current text, kept as a human_edit version.

    The companion's text it replaces is autosaved first, so nothing is lost.
    `conflict` says the draft changed after the human started editing — the
    import still happens (his newer text is in the history), the caller just
    tells the human.
    """
    text = (text or "").replace("\r\n", "\n")
    if not text.strip():
        raise DeskError("The edited file is empty — nothing was brought in.")
    if len(text) > MAX_IMPORT_CHARS:
        raise DeskError("The edited file is too large.")
    with closing(_connect(db_path, write=True)) as conn:
        store = DeskStore(conn)
        doc = store.get(int(doc_id))
        if not doc:
            raise DeskError(f"Draft #{doc_id} isn't on the desk.")
        old = doc["body"] or ""
        conflict = bool(base_updated_at) and doc["updated_at"] != base_updated_at
        if text.strip() == old.strip():
            return {"changed": False, "conflict": conflict, "stats": diff_stats(old, text)}
        store.set_body(doc["id"], text, force_autosave=True,
                       autosave_label="before the human's edit")
        version = store.add_version(doc["id"], "human_edit", label=label, body=text,
                                    author="human")
        if doc["status"] in ("with_human", "drafting"):
            store.update_fields(doc["id"], status="revising")
        fresh = store.get(doc["id"])
    return {
        "changed": True,
        "conflict": conflict,
        "version": version["number"],
        "stats": diff_stats(old, text),
        "updated_at": fresh["updated_at"],
        # Finished pieces keep their old search chunks until the companion
        # edits again; keyword search reads the live text regardless.
    }
