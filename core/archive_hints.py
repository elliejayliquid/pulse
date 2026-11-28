"""Archive hints: a one-line invitation to look at an old conversation.

When a message to the companion strongly matches one archived conversation,
his reply prompt gets one line: the conversation's title, its month and year,
and the tool that opens it. Never the note text. Whether to look is his
choice (designs/conversation_import_continuity.md, "Archive hints").

Matching uses the conversation-level archive note only (the top rollup, or
the single chunk note of a one-part conversation), whole-note vector only:
per-sentence vectors matched every affectionate message to the same chat.
A hint needs a strong score AND a clear lead over the typical conversation
("specificity"), which filters out pasted prompts and context dumps that
score high against everything.

Guards: off by default, replies only, one hint per turn, a per-conversation
cooldown, a daily cap, a minimum gap, and a quiet period after he searched
the archive himself. Every hint, search and open is logged in
archive_hint_log, which drives the guards and shows follow-through.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from core.archive_summaries import CHUNK_SUMMARY_TYPE, ROLLUP_SUMMARY_TYPE
from core.embeddings import blob_to_vec

logger = logging.getLogger(__name__)

HINT_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS archive_hint_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    score REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_archive_hint_log_kind_time
    ON archive_hint_log(kind, created_at);
"""

# Tuned 2026-11-28 on a real archive (17 conversations) against its 593
# live messages: 0.48 + 0.20 hints on about 1% of messages, all on-topic
# (olive brine -> the olive-curing chat). Below 5 conversations a median
# means little, so the score bar rises instead.
DEFAULTS = {
    "enabled": False,
    "min_similarity": 0.48,
    "min_specificity": 0.20,
    "few_conversations": 5,
    "few_conversations_bonus": 0.07,
    "min_words": 4,
    "cooldown_days": 7,
    "daily_cap": 3,
    "min_gap_minutes": 120,
    "quiet_after_search_hours": 6,
}

SOURCE_LABELS = {
    "grok": "Grok",
    "chatgpt": "ChatGPT",
    "openai": "ChatGPT",
    "claude": "Claude",
    "anthropic": "Claude",
    "openrouter": "OpenRouter",
    "gemini": "Gemini",
}

# Injected or pasted material, not something the user said in the moment.
_SKIP_PREFIXES = ("[Context]", "[Your human sent a document")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(when: datetime) -> str:
    return when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def ensure_hint_log(conn: sqlite3.Connection) -> None:
    conn.executescript(HINT_LOG_SCHEMA)


def log_archive_event(db_path: str | Path | None, kind: str,
                      session_ids: list[str] | tuple[str, ...] = ("",),
                      score: float | None = None,
                      now: datetime | None = None) -> None:
    """Record a hint, search or open. Never raises: logging must not break a reply."""
    if not db_path:
        return
    stamp = _iso(now or _utc_now())
    try:
        with closing(sqlite3.connect(str(db_path), timeout=5)) as conn:
            ensure_hint_log(conn)
            conn.executemany(
                "INSERT INTO archive_hint_log (kind, session_id, score, created_at) "
                "VALUES (?, ?, ?, ?)",
                [(kind, str(sid or ""), score, stamp) for sid in (session_ids or ("",))],
            )
            conn.commit()
    except sqlite3.Error as e:
        logger.warning(f"Archive hint log write failed ({kind}): {e}")


def _conversation_notes(conn: sqlite3.Connection) -> list[dict]:
    """One whole-note vector per archived conversation, with title, date and source.

    The conversation note is the highest rollup; a one-part conversation has
    no rollup, so its single chunk note stands in. Conversations still waiting
    for their rollup, and the one that became the live session, are skipped.
    """
    try:
        rows = conn.execute(
            "SELECT a.session_id, a.artifact_type, a.hierarchy_level, "
            "a.artifact_embedding, a.segment_count, s.title, s.created_at, s.source, "
            "s.live_session_id, "
            "(SELECT COUNT(*) FROM legacy_enrichment_artifacts c "
            " WHERE c.session_id = a.session_id AND c.artifact_type = ?) "
            "FROM legacy_enrichment_artifacts a "
            "JOIN legacy_sessions s ON s.id = a.session_id "
            "WHERE a.status = 'completed' AND a.artifact_type IN (?, ?)",
            (CHUNK_SUMMARY_TYPE, ROLLUP_SUMMARY_TYPE, CHUNK_SUMMARY_TYPE),
        ).fetchall()
    except sqlite3.Error:
        return []  # no archive, or it predates enrichment
    best: dict[str, tuple] = {}
    for (sid, kind, level, blob, segments, title, created, source,
         live_id, chunk_count) in rows:
        if str(live_id or "").strip():
            continue
        is_rollup = kind == ROLLUP_SUMMARY_TYPE
        if not is_rollup and int(chunk_count or 0) != 1:
            continue
        rank = (1 if is_rollup else 0, int(level or 0))
        if sid not in best or rank > best[sid][0]:
            best[sid] = (rank, blob, segments, title, created, source)
    notes = []
    for sid, (_, blob, segments, title, created, source) in best.items():
        flat = blob_to_vec(blob)
        if flat is None or not len(flat):
            continue
        parts = max(1, int(segments or 1))
        if len(flat) % parts:
            continue
        vec = np.asarray(np.split(flat, parts)[0], dtype=np.float32)  # whole note
        norm = float(np.linalg.norm(vec))
        if norm <= 0:
            continue
        notes.append({
            "session_id": str(sid),
            "vector": vec / norm,
            "title": str(title or "").strip(),
            "created_at": _parse_time(created),
            "source": str(source or "").strip().lower(),
        })
    return notes


def format_hint(note: dict) -> str:
    source = SOURCE_LABELS.get(note.get("source") or "", "")
    archive = f"your {source} archive" if source else "your archive"
    when = note.get("created_at")
    date = f" from {when.strftime('%B %Y')}" if when else ""
    title = note.get("title") or ""
    named = f', "{title}"' if title else ""
    lookup = f'search_legacy("{title}")' if title else "search_legacy"
    return (
        f"From {archive}: this message reminds you of a conversation{date}{named}. "
        f"If you're curious, {lookup} opens it. It's yours to explore or leave."
    )


class ArchiveHinter:
    """Picks at most one archived conversation worth an invitation, or none."""

    def __init__(self, config: dict | None):
        cfg = dict(DEFAULTS)
        cfg.update((config or {}).get("context", {}).get("archive_hints", {}) or {})
        self.cfg = cfg
        self._cache: dict | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled"))

    def _notes(self, conn: sqlite3.Connection, db_path: str) -> list[dict]:
        try:
            signature = conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(updated_at), '') "
                "FROM legacy_enrichment_artifacts WHERE status = 'completed'"
            ).fetchone()
        except sqlite3.Error:
            return []
        key = (db_path, tuple(signature or ()))
        if self._cache and self._cache["key"] == key:
            return self._cache["notes"]
        notes = _conversation_notes(conn)
        self._cache = {"key": key, "notes": notes}
        return notes

    def _blocked_by_log(self, conn: sqlite3.Connection, now: datetime) -> tuple[str, set[str]]:
        """(reason or '', conversations still cooling down)."""
        ensure_hint_log(conn)
        cfg = self.cfg
        day_ago = _iso(now - timedelta(days=1))
        hints_today = conn.execute(
            "SELECT COUNT(*) FROM archive_hint_log WHERE kind = 'hint' AND created_at >= ?",
            (day_ago,),
        ).fetchone()[0]
        if hints_today >= int(cfg["daily_cap"]):
            return "daily cap", set()
        gap_start = _iso(now - timedelta(minutes=float(cfg["min_gap_minutes"])))
        if conn.execute(
            "SELECT 1 FROM archive_hint_log WHERE kind = 'hint' AND created_at >= ? LIMIT 1",
            (gap_start,),
        ).fetchone():
            return "min gap", set()
        quiet_start = _iso(now - timedelta(hours=float(cfg["quiet_after_search_hours"])))
        if conn.execute(
            "SELECT 1 FROM archive_hint_log WHERE kind IN ('search', 'open') "
            "AND created_at >= ? LIMIT 1",
            (quiet_start,),
        ).fetchone():
            return "searched recently", set()
        cool_start = _iso(now - timedelta(days=float(cfg["cooldown_days"])))
        cooling = {r[0] for r in conn.execute(
            "SELECT DISTINCT session_id FROM archive_hint_log "
            "WHERE kind IN ('hint', 'search', 'open') AND session_id != '' AND created_at >= ?",
            (cool_start,),
        )}
        return "", cooling

    def hint_for(self, db_path: str | Path | None, message: str, model,
                 now: datetime | None = None) -> str:
        """The hint line for this message, or "" (most messages). Logs a shown hint."""
        if not self.enabled or not db_path or model is None:
            return ""
        text = (message or "").strip()
        if len(text.split()) < int(self.cfg["min_words"]) or text.startswith(_SKIP_PREFIXES):
            return ""
        now = now or _utc_now()
        db_path = str(db_path)
        try:
            with closing(sqlite3.connect(db_path, timeout=5)) as conn:
                notes = self._notes(conn, db_path)
                if not notes:
                    return ""
                reason, cooling = self._blocked_by_log(conn, now)
                if reason:
                    logger.debug(f"Archive hint skipped: {reason}")
                    return ""
                choice = self._pick(notes, text, model, cooling)
                if not choice:
                    return ""
                note, score = choice
                conn.execute(
                    "INSERT INTO archive_hint_log (kind, session_id, score, created_at) "
                    "VALUES ('hint', ?, ?, ?)",
                    (note["session_id"], score, _iso(now)),
                )
                conn.commit()
        except sqlite3.Error as e:
            logger.warning(f"Archive hint skipped: {e}")
            return ""
        logger.info(
            f"Archive hint: score={score:.3f} session={note['session_id']} \"{note['title'][:60]}\""
        )
        return format_hint(note)

    def _pick(self, notes: list[dict], text: str, model,
              cooling: set[str]) -> tuple[dict, float] | None:
        try:
            query = np.asarray(model.encode(text, normalize_embeddings=True), dtype=np.float32)
        except Exception as e:
            logger.warning(f"Archive hint could not embed the message: {e}")
            return None
        matrix = np.vstack([n["vector"] for n in notes])
        if query.shape[-1] != matrix.shape[1]:
            return None
        scores = matrix @ query
        cfg = self.cfg
        min_score = float(cfg["min_similarity"])
        few = len(notes) < int(cfg["few_conversations"])
        if few:
            min_score += float(cfg["few_conversations_bonus"])
        median = float(np.median(scores))
        for idx in np.argsort(-scores):
            score = float(scores[idx])
            if score < min_score:
                return None
            if not few and score - median < float(cfg["min_specificity"]):
                return None
            note = notes[int(idx)]
            if note["session_id"] in cooling:
                continue  # hinted or opened lately; a weaker clear match may still go
            return note, score
        return None
