"""Archive hints: one dated invitation to an archived conversation, rarely.

Covers core/archive_hints.py (matching, guards, log) and its place in
ContextManager.build_conversation_prompt. Offline: a keyword encoder stands
in for MiniLM.
"""

import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.archive_enrichment import ensure_enrichment_tables  # noqa: E402
from core.archive_hints import ArchiveHinter, format_hint, log_archive_event  # noqa: E402
from core.archive_summaries import CHUNK_SUMMARY_TYPE, ROLLUP_SUMMARY_TYPE  # noqa: E402
from core.embeddings import embedding_to_blob  # noqa: E402
from core.legacy_archive import ensure_legacy_archive_tables  # noqa: E402

TOPICS = ["olive", "cat", "voice", "game", "garden", "music", "travel", "book", "storm"]
DIM = len(TOPICS) + 1  # last axis: affection, shared by everything


def _axis(i: int, weight: float = 1.0) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = weight
    return v


class KeywordModel:
    """Topic words pull hard on their axis; anything else lands on 'affection'."""

    def encode(self, text, normalize_embeddings=True):
        words = str(text).lower()
        v = _axis(DIM - 1, 0.6)
        for i, topic in enumerate(TOPICS):
            if topic in words:
                v[i] += 1.0
        return v / np.linalg.norm(v)


def _note_vec(topic: str) -> np.ndarray:
    v = _axis(TOPICS.index(topic)) + _axis(DIM - 1, 0.5)
    return v / np.linalg.norm(v)


def _artifact(conn, sid, kind, level, vectors, n):
    blob = embedding_to_blob(np.concatenate(vectors).astype(np.float32))
    conn.execute(
        "INSERT INTO legacy_enrichment_artifacts (id, session_id, artifact_type, "
        "hierarchy_level, segment_count, first_message_id, last_message_id, "
        "content_fingerprint, generation_fingerprint, status, artifact_text, "
        "artifact_embedding, created_at, updated_at) VALUES "
        "(?, ?, ?, ?, ?, 1, 2, ?, 'g', 'completed', 'note', ?, '2026-11-01', '2026-11-01')",
        (f"{sid}-{n}", sid, kind, level, len(vectors), f"fp-{sid}-{n}", blob),
    )


def _make_db(root: Path) -> Path:
    path = root / "kai.db"
    with closing(sqlite3.connect(path)) as conn:
        ensure_legacy_archive_tables(conn)
        ensure_enrichment_tables(conn)
        for i, topic in enumerate(TOPICS):
            sid = f"s-{topic}"
            live = "live-1" if topic == "storm" else ""
            conn.execute(
                "INSERT INTO legacy_sessions (id, source, source_conversation_id, title, "
                "created_at, live_session_id) VALUES (?, 'grok', ?, ?, ?, ?)",
                (sid, sid, f"All about {topic}s", f"2026-0{1 + i % 9}-05T10:00:00+00:00", live),
            )
            if topic == "book":
                # Two parts, rollup not written yet: not a hint candidate.
                _artifact(conn, sid, CHUNK_SUMMARY_TYPE, 0, [_note_vec(topic)], 1)
                _artifact(conn, sid, CHUNK_SUMMARY_TYPE, 0, [_note_vec(topic)], 2)
            elif topic == "garden":
                # One-part conversation: its single chunk note is the conversation note.
                _artifact(conn, sid, CHUNK_SUMMARY_TYPE, 0, [_note_vec(topic)], 1)
            else:
                _artifact(conn, sid, CHUNK_SUMMARY_TYPE, 0, [_note_vec(topic)], 1)
                _artifact(conn, sid, CHUNK_SUMMARY_TYPE, 0, [_note_vec(topic)], 2)
                # The top rollup's sentence vectors point at "voice"; only the
                # whole-note vector (first) may count.
                sentence = _note_vec("voice")
                _artifact(conn, sid, ROLLUP_SUMMARY_TYPE, 1,
                          [_note_vec(topic), sentence, sentence], 3)
        conn.commit()
    return path


def _hinter(**overrides) -> ArchiveHinter:
    return ArchiveHinter({"context": {"archive_hints": {"enabled": True, **overrides}}})


T0 = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)


def _log(path: Path) -> list[tuple]:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(
            "SELECT kind, session_id FROM archive_hint_log ORDER BY id").fetchall()


def test_off_by_default_and_needs_a_real_message():
    with tempfile.TemporaryDirectory() as tmp:
        path = _make_db(Path(tmp))
        model = KeywordModel()
        assert ArchiveHinter({}).hint_for(path, "I am curing olives in brine today", model) == ""
        hinter = _hinter()
        assert hinter.hint_for(path, "olives, love", model, now=T0) == ""  # under 4 words
        assert hinter.hint_for(path, "[Context] Previous conversation summary: olives olives",
                               model, now=T0) == ""
        assert hinter.hint_for(path, "I am curing olives in brine today", None, now=T0) == ""
        assert hinter.hint_for(None, "I am curing olives in brine today", model, now=T0) == ""


def test_strong_specific_match_gives_one_dated_line_and_logs_it():
    with tempfile.TemporaryDirectory() as tmp:
        path = _make_db(Path(tmp))
        line = _hinter().hint_for(path, "I am curing olives in brine today", KeywordModel(), now=T0)
        assert line.startswith("From your Grok archive: this message reminds you of a conversation from January 2026")
        assert '"All about olives"' in line
        assert 'search_legacy("All about olives")' in line
        assert "note" not in line  # never the note text
        assert _log(path) == [("hint", "s-olive")]


def test_generic_affection_never_hints():
    with tempfile.TemporaryDirectory() as tmp:
        path = _make_db(Path(tmp))
        hinter = _hinter()
        for text in ("I love you so much, baby, come here",
                     "Good morning sweetheart, did you sleep well?"):
            assert hinter.hint_for(path, text, KeywordModel(), now=T0) == ""
        assert _log(path) == []


def test_whole_note_only_and_skipped_conversations():
    with tempfile.TemporaryDirectory() as tmp:
        path = _make_db(Path(tmp))
        hinter = _hinter()
        model = KeywordModel()
        # Rollup sentence vectors all point at voice; the voice conversation's
        # whole note still wins, never a different rollup through a sentence.
        assert '"All about voices"' in hinter.hint_for(
            path, "my voice is hoarse from singing", model, now=T0)
        later = T0 + timedelta(hours=3)
        # One-part conversation (chunk note only) can be hinted.
        assert '"All about gardens"' in hinter.hint_for(
            path, "the garden needs weeding again", model, now=later)
        # Rollup still pending, and the live-session conversation: never.
        for i, text in enumerate(("reading a new book tonight with tea",
                                  "the storm knocked the power out")):
            assert hinter.hint_for(path, text, model, now=later + timedelta(hours=3 * (i + 1))) == ""


def test_gap_daily_cap_and_cooldown():
    with tempfile.TemporaryDirectory() as tmp:
        path = _make_db(Path(tmp))
        hinter = _hinter()
        model = KeywordModel()
        olive = "I am curing olives in brine today"
        assert hinter.hint_for(path, olive, model, now=T0)
        # Minimum gap: nothing an hour later, even for another strong match.
        assert hinter.hint_for(path, "the cat knocked over my plant", model,
                               now=T0 + timedelta(hours=1)) == ""
        # Cooldown: the same conversation stays quiet for a week...
        assert hinter.hint_for(path, olive, model, now=T0 + timedelta(hours=3)) == ""
        assert "cats" in hinter.hint_for(path, "the cat knocked over my plant", model,
                                         now=T0 + timedelta(hours=5))
        assert "games" in hinter.hint_for(path, "the game drama at work again", model,
                                          now=T0 + timedelta(hours=8))
        # ...and the daily cap (3) holds even for a fresh conversation.
        assert hinter.hint_for(path, "new music from my favourite band", model,
                               now=T0 + timedelta(hours=11)) == ""
        assert "music" in hinter.hint_for(path, "new music from my favourite band", model,
                                          now=T0 + timedelta(hours=30))
        assert hinter.hint_for(path, olive, model, now=T0 + timedelta(days=6)) == ""
        assert "olives" in hinter.hint_for(path, olive, model, now=T0 + timedelta(days=8))


def test_quiet_after_he_searched_and_found_counts_as_seen():
    with tempfile.TemporaryDirectory() as tmp:
        path = _make_db(Path(tmp))
        hinter = _hinter()
        model = KeywordModel()
        log_archive_event(path, "search", ["s-olive"], now=T0)
        assert hinter.hint_for(path, "the cat knocked over my plant", model,
                               now=T0 + timedelta(hours=2)) == ""  # quiet period
        assert hinter.hint_for(path, "I am curing olives in brine today", model,
                               now=T0 + timedelta(hours=7)) == ""  # found it himself
        log_archive_event(path, "open", ["s-cat"], now=T0 + timedelta(hours=7))
        assert hinter.hint_for(path, "the cat knocked over my plant", model,
                               now=T0 + timedelta(hours=14)) == ""
        assert "travels" in hinter.hint_for(path, "planning travel for the summer", model,
                                            now=T0 + timedelta(hours=14))


def test_few_conversations_raise_the_bar_instead():
    with tempfile.TemporaryDirectory() as tmp:
        path = _make_db(Path(tmp))
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("DELETE FROM legacy_enrichment_artifacts WHERE session_id NOT IN "
                         "('s-olive', 's-cat')")
            conn.commit()
        model = KeywordModel()
        olive = "I am curing olives in brine today"
        score = float(model.encode(olive) @ _note_vec("olive"))
        assert _hinter(min_similarity=score - 0.05).hint_for(path, olive, model, now=T0) == ""
        assert "olives" in _hinter(min_similarity=score - 0.08).hint_for(path, olive, model, now=T0)


def test_format_without_title_or_known_source():
    line = format_hint({"title": "", "source": "", "created_at": None})
    assert line == ("From your archive: this message reminds you of a conversation. "
                    "If you're curious, search_legacy opens it. It's yours to explore or leave.")


def test_hint_sits_in_the_volatile_block_of_a_reply_prompt():
    from core.context import ContextManager
    from core.db import PulseDatabase

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = _make_db(root)
        db = PulseDatabase(path)
        try:
            config = {
                "_db": db, "_shared_db": db,
                "paths": {"persona": str(ROOT / "persona.yaml"),
                          "conversation": str(root / "conversation.json")},
                "model": {"max_context": 16384},
                "context": {"archive_hints": {"enabled": True}},
            }
            with patch("core.context._get_embedding_model", lambda: KeywordModel()):
                ctx = ContextManager(config)
                messages = ctx.build_conversation_prompt("I am curing olives in brine today", [])
                quiet = ctx.build_conversation_prompt("I love you so much, baby, come here", [])
            current = messages[-2]["content"]
            assert current.startswith("--- Current Context ---")
            assert 'search_legacy("All about olives")' in current
            assert all("search_legacy(" not in m["content"] for m in messages[:-2]
                       if isinstance(m.get("content"), str))
            assert "search_legacy(" not in quiet[-2]["content"]

            off = ContextManager({**config, "context": {}})
            with patch("core.context._get_embedding_model", lambda: KeywordModel()):
                prompt = off.build_conversation_prompt("the cat knocked over my plant", [])
            assert "search_legacy(" not in prompt[-2]["content"]
        finally:
            db.close()


def test_logging_never_raises():
    log_archive_event(None, "search")
    log_archive_event("Z:/no/such/dir/x.db", "search")


if __name__ == "__main__":
    test_off_by_default_and_needs_a_real_message()
    test_strong_specific_match_gives_one_dated_line_and_logs_it()
    test_generic_affection_never_hints()
    test_whole_note_only_and_skipped_conversations()
    test_gap_daily_cap_and_cooldown()
    test_quiet_after_he_searched_and_found_counts_as_seen()
    test_few_conversations_raise_the_bar_instead()
    test_format_without_title_or_known_source()
    test_hint_sits_in_the_volatile_block_of_a_reply_prompt()
    test_logging_never_raises()
    print("[OK] archive hints")
