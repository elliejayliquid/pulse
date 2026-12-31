"""The conversation as the human sees it.

The messages table is the model's working context: it holds summaries, and each
new session starts with copies of the last few messages. chat_events is the
display history instead: append-only, every visible message once, in order, with
what plain text can't carry (pictures, voice, sources, tools, which channel).
The id is the position in the conversation, for scrolling back and catching up.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

HOME = "home"  # the companion's one main conversation
_FILLER = "Got it, I remember. Let's continue."
_STAMP = re.compile(r"^\[[A-Z][a-z]{2} \d{2}, \d{2}:\d{2} [AP]M\] ")
_IMAGE_NOTE = " [sent an image]"
_ORIGINS = (("[Heartbeat] ", "heartbeat"), ("[Scheduled reminder] ", "reminder"), ("[Dev tick]\n", "dev_tick"))

_TABLE = """
CREATE TABLE IF NOT EXISTS chat_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL DEFAULT 'home',
    author          TEXT NOT NULL,              -- 'user', 'companion' or 'system'
    author_id       TEXT,                       -- which companion, for shared rooms
    origin          TEXT NOT NULL,              -- telegram, app, heartbeat, reminder, dev_tick, history
    parts           TEXT NOT NULL,              -- JSON list of {"type": ...}
    created_at      TEXT NOT NULL,              -- UTC, ISO 8601
    message_id      INTEGER,                    -- messages.id, when copied from there
    client_id       TEXT UNIQUE                 -- the app's own id, so a resent message counts once
)"""
_INDEX = "CREATE INDEX IF NOT EXISTS idx_chat_events_conversation ON chat_events(conversation_id, id)"


class ChatLog:
    def __init__(self, db, companion_id: str | None = None):
        self.conn = db.conn
        self.companion_id = companion_id
        self.on_add = None  # called with each new event, on the thread that added it
        self.conn.execute(_TABLE)
        self.conn.execute(_INDEX)
        self.conn.commit()

    def add(self, author: str, origin: str, parts: list[dict], conversation_id: str = HOME,
            client_id: str | None = None) -> int | None:
        """Append one event. Never raises: the log must not break a conversation."""
        parts = [p for p in parts if p]
        if not parts:
            return None
        try:
            cur = self.conn.execute(
                "INSERT INTO chat_events (conversation_id, author, author_id, origin, parts, created_at, "
                "client_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conversation_id, author, self.companion_id if author == "companion" else None, origin,
                 json.dumps(parts, ensure_ascii=False), datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 client_id),
            )
            self.conn.commit()
        except (sqlite3.Error, TypeError, ValueError) as e:
            logger.error(f"Couldn't add to the chat log: {e}")
            return None
        if self.on_add:
            try:
                self.on_add(self.get(cur.lastrowid))
            except Exception as e:
                logger.warning(f"Chat log listener failed: {e}")
        return cur.lastrowid

    def get(self, event_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM chat_events WHERE id = ?", (event_id,)).fetchone()
        return self._event(row) if row else None

    def by_client_id(self, client_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM chat_events WHERE client_id = ?", (client_id,)).fetchone()
        return self._event(row) if row else None

    def last_from_user(self, conversation_id: str = HOME) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM chat_events WHERE conversation_id = ? AND author = 'user' ORDER BY id DESC LIMIT 1",
            (conversation_id,)).fetchone()
        return self._event(row) if row else None

    def page(self, before: int | None = None, limit: int = 50, conversation_id: str = HOME) -> list[dict]:
        """The newest events, or those just before an id. Oldest first."""
        rows = self.conn.execute(
            "SELECT * FROM chat_events WHERE conversation_id = ? AND (? IS NULL OR id < ?) "
            "ORDER BY id DESC LIMIT ?", (conversation_id, before, before, limit)).fetchall()
        return [self._event(r) for r in reversed(rows)]

    def since(self, after: int, limit: int = 200, conversation_id: str = HOME) -> list[dict]:
        """Events after an id, oldest first: what a reconnecting app missed."""
        return [self._event(r) for r in self.conn.execute(
            "SELECT * FROM chat_events WHERE conversation_id = ? AND id > ? ORDER BY id LIMIT ?",
            (conversation_id, after, limit))]

    @staticmethod
    def _event(row) -> dict:
        event = dict(row)
        event["parts"] = json.loads(event["parts"])
        return event

    # ── Older conversations ──────────────────────────────────

    def backfill(self) -> int:
        """Copy existing messages in, once. Does nothing if the log has events."""
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            if self.conn.execute("SELECT 1 FROM chat_events LIMIT 1").fetchone():
                self.conn.rollback()
                return 0
            events = self._old_events()
            self.conn.executemany(
                "INSERT INTO chat_events (author, author_id, origin, parts, created_at, message_id) "
                "VALUES (?, ?, ?, ?, ?, ?)", events)
            self.conn.commit()
        except sqlite3.Error as e:
            if self.conn.in_transaction:
                self.conn.rollback()
            logger.error(f"Couldn't copy older messages into the chat log: {e}")
            return 0
        if events:
            logger.info(f"Chat log: copied {len(events)} older messages.")
        return len(events)

    def _old_events(self) -> list[tuple]:
        sessions: dict[str, list] = {}
        for row in self.conn.execute("SELECT * FROM messages ORDER BY id"):
            sessions.setdefault(row["session_id"], []).append(row)
        events, previous = [], []
        for rows in sessions.values():
            texts = [(r["role"], r["content"]) for r in rows]
            start = 0
            if rows[0]["is_summary"]:
                start = 2 if texts[1:2] == [("assistant", _FILLER)] else 1
            body = texts[start:]
            # A new session opens with copies of the previous one's last messages
            copies = next((n for n in range(min(len(previous), len(body)), 0, -1)
                           if previous[-n:] == body[:n]), 0)
            for row in rows[start + copies:]:
                if row["role"] in ("user", "assistant") and not row["is_summary"] and row["content"]:
                    events.append(self._from_message(row))
            previous = body
        return events

    def _from_message(self, row) -> tuple:
        text, origin = row["content"], "telegram" if row["channel_message_id"] else "history"
        parts = []
        if row["role"] == "user":
            text = _STAMP.sub("", text)
            if text.endswith(_IMAGE_NOTE):
                text = text[:-len(_IMAGE_NOTE)]
                parts.append({"type": "image"})
        else:
            for marker, name in _ORIGINS:
                # Spoken text and paintings may come first, on their own lines
                if text.startswith(marker) or "\n" + marker in text:
                    text, origin = text.replace(marker, "", 1), name
                    break
        parts.append({"type": "text", "text": text})
        when = str(row["timestamp"]).replace(" ", "T")
        if len(when) == 19:
            when += "+00:00"  # SQLite's datetime('now') is UTC
        user = row["role"] == "user"
        return ("user" if user else "companion", None if user else self.companion_id, origin,
                json.dumps(parts, ensure_ascii=False), when, row["id"])
