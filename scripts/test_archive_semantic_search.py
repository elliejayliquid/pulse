"""Focused checks for semantic archive search over Tier 1 enrichment artifacts.

Uses a deterministic topic encoder instead of MiniLM so the checks run fast
and offline; the real-model behaviour is dogfooded on the Mossling test
persona (see designs/conversation_import_continuity.md, Phase 5).
"""

import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.append(os.getcwd())

from core.archive_enrichment import plan_archive_enrichment, run_one_tier1_enrichment_chunk
from core.db import PulseDatabase
from core.legacy_archive import ensure_legacy_archive_tables
from skills.memory import MemorySkill, _parse_archive_time

_TOPICS = {
    "garden": {"moss", "fern", "ferns", "garden", "soil", "seedling", "seedlings",
               "green", "growing", "sprout", "sprouts"},
    "stars": {"star", "stars", "comet", "telescope", "orbit", "constellation"},
    "bread": {"sourdough", "flour", "oven", "loaf", "bake", "baking"},
}
_DIMS = list(_TOPICS) + ["other"]
FILLER = " ".join(["lorem"] * 24)


class TopicModel:
    """Tiny bag-of-topics stand-in for SentenceTransformer.encode."""

    def __init__(self):
        self.calls = 0

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(len(_DIMS), dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            for i, (_, vocab) in enumerate(_TOPICS.items()):
                if word in vocab:
                    vec[i] += 1.0
                    break
            else:
                vec[-1] += 0.05
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def encode(self, texts, normalize_embeddings=True):
        self.calls += 1
        if isinstance(texts, str):
            return self._one(texts)
        return np.vstack([self._one(t) for t in texts])


def _add_session(conn, session_id: str, title: str, messages: list[tuple[str, str]],
                 day: str = "2025-05-01") -> list[int]:
    conn.execute(
        "INSERT INTO legacy_sessions(id, source, source_conversation_id, title, "
        "created_at, message_count) VALUES (?, 'test', ?, ?, ?, ?)",
        (session_id, session_id, title, f"{day}T10:00:00", len(messages)),
    )
    ids = []
    for position, (role, content) in enumerate(messages):
        ids.append(conn.execute(
            "INSERT INTO legacy_messages(session_id, position, role, content, timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, position, role, content, f"{day} 10:{position:02d}"),
        ).lastrowid)
    return ids


def _enrich(db_path: Path, model: TopicModel) -> int:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        job = plan_archive_enrichment(conn, schedule_mode="idle", chunk_token_budget=128)
        conn.commit()
        done = 0
        while True:
            step = run_one_tier1_enrichment_chunk(conn, job["id"], encoder=model._one)
            if not step["claimed"]:
                break
            assert step["completed"], step
            done += 1
        return done


def _skill(db: PulseDatabase, root: Path) -> MemorySkill:
    return MemorySkill({
        "_db": db,
        "_shared_db": db,
        "_persona_name": "mossling",
        "_user_name": "lena",
        "paths": {"memories": str(root / "memories")},
    })


def _seed(db: PulseDatabase) -> dict[str, list[int]]:
    ensure_legacy_archive_tables(db.conn)
    ids = {
        "garden": _add_session(db.conn, "s-garden", "Windowsill plans", [
            ("user", f"Could we talk about my week {FILLER}"),
            ("assistant", f"The moss and the fern seedlings need damp soil {FILLER}"),
        ]),
        "stars": _add_session(db.conn, "s-stars", "Night out", [
            ("user", f"I saw a comet through the telescope {FILLER}"),
            ("assistant", f"A comet in orbit near that constellation {FILLER}"),
        ]),
        "bread": _add_session(db.conn, "s-bread", "Kitchen day", [
            ("user", f"My sourdough loaf collapsed in the oven {FILLER}"),
            ("assistant", f"More flour and a longer bake should help {FILLER}"),
        ]),
    }
    db.conn.commit()
    return ids


def test_meaning_match_without_shared_keywords_and_best_message_anchor() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "mossling.db"
        db = PulseDatabase(db_path)
        try:
            ids = _seed(db)
            model = TopicModel()
            assert _enrich(db_path, model) == 3
            memory = _skill(db, root)
            with patch("skills.memory._get_embedding_model", return_value=model):
                result = memory.execute(
                    "search_legacy", {"query": "little green growing things", "limit": 5}
                )
            assert "Related passages (matched by meaning):" in result, result
            assert "Exact or partial message matches:" not in result, result
            assert '"Windowsill plans"' in result
            assert '"Night out"' not in result and '"Kitchen day"' not in result
            # The assistant turn carries the meaning, not the user's opener.
            assert f"get_legacy_context(message_id={ids['garden'][1]})" in result, result
            assert "MOSSLING: The moss and the fern" in result
            assert "1 related passage(s)" in result
        finally:
            db.close()


def test_exact_hit_suppresses_duplicate_passage() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "mossling.db"
        db = PulseDatabase(db_path)
        try:
            ids = _seed(db)
            model = TopicModel()
            _enrich(db_path, model)
            memory = _skill(db, root)
            with patch("skills.memory._get_embedding_model", return_value=model):
                result = memory.execute("search_legacy", {"query": "sourdough", "limit": 5})
            assert f"Archive ID:{ids['bread'][0]}" in result, result
            # The bread passage would point at the same chunk as the exact hit.
            assert "Related passages" not in result, result
        finally:
            db.close()


def test_without_embedding_model_search_stays_lexical() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "mossling.db"
        db = PulseDatabase(db_path)
        try:
            _seed(db)
            _enrich(db_path, TopicModel())
            memory = _skill(db, root)
            with patch("skills.memory._get_embedding_model", return_value=None):
                miss = memory.execute("search_legacy", {"query": "little green growing things"})
                hit = memory.execute("search_legacy", {"query": "telescope"})
            assert miss.startswith("No archived messages"), miss
            assert "Exact or partial message matches:" in hit
            assert "Related passages" not in hit
        finally:
            db.close()


def test_unenriched_archive_is_unchanged() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db = PulseDatabase(root / "mossling.db")
        try:
            _seed(db)
            memory = _skill(db, root)
            with patch("skills.memory._get_embedding_model", return_value=TopicModel()):
                result = memory.execute("search_legacy", {"query": "telescope"})
            assert "Exact or partial message matches:" in result
            assert "Related passages" not in result
        finally:
            db.close()


def test_per_session_cap_and_cache_refresh_after_new_artifacts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "mossling.db"
        db = PulseDatabase(db_path)
        try:
            ensure_legacy_archive_tables(db.conn)
            turns = []
            for word in ("moss", "fern", "seedling", "sprout"):
                turns += [("user", f"Tell me about the {word} {FILLER}"),
                          ("assistant", f"The {word} likes damp soil {FILLER}")]
            _add_session(db.conn, "s-long", "Long garden chat", turns)
            db.conn.commit()
            model = TopicModel()
            assert _enrich(db_path, model) == 4
            memory = _skill(db, root)
            with patch("skills.memory._get_embedding_model", return_value=model):
                first = memory.execute("search_legacy", {"query": "green growing", "limit": 10})
                assert first.count('"Long garden chat"') == 2, first
                cached_key = memory._legacy_passage_cache["key"]

                _add_session(db.conn, "s-new", "Balcony pots", [
                    ("user", f"New green sprouts today {FILLER}"),
                    ("assistant", f"Keep the soil damp for them {FILLER}"),
                ])
                db.conn.commit()
                _enrich(db_path, model)
                second = memory.execute("search_legacy", {"query": "green growing", "limit": 10})
            assert memory._legacy_passage_cache["key"] != cached_key
            assert '"Balcony pots"' in second, second
        finally:
            db.close()


def test_overlapping_and_stale_artifacts_are_not_shown() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "mossling.db"
        db = PulseDatabase(db_path)
        try:
            ids = _seed(db)
            model = TopicModel()
            _enrich(db_path, model)
            vec = model._one("moss fern soil").tobytes()
            # An older plan's artifact covering only the assistant turn, and
            # one whose source messages no longer exist.
            db.conn.executemany(
                "INSERT INTO legacy_enrichment_artifacts(id, session_id, chunk_id, "
                "artifact_type, first_message_id, last_message_id, content_fingerprint, "
                "generation_fingerprint, provider, model, status, artifact_embedding, "
                "created_at, updated_at) VALUES (?, ?, '', 'raw_chunk_embedding', ?, ?, ?, "
                "'old', 'local', 'all-MiniLM-L6-v2', 'completed', ?, '2026-01-01', '2026-01-01')",
                [
                    ("artifact_old", "s-garden", ids["garden"][1], ids["garden"][1], "fp-old", vec),
                    ("artifact_gone", "s-garden", 99998, 99999, "fp-gone", vec),
                ],
            )
            db.conn.commit()
            memory = _skill(db, root)
            with patch("skills.memory._get_embedding_model", return_value=model):
                result = memory.execute("search_legacy", {"query": "green growing", "limit": 10})
            assert result.count('"Windowsill plans"') == 1, result
        finally:
            db.close()


def test_layer_quotas_respect_limit() -> None:
    memory = MemorySkill({"paths": {"memories": tempfile.mkdtemp()}})
    raw = [{"id": i, "session_id": "s", "role": "user", "content": f"raw {i}",
            "timestamp": "t", "session_title": "T"} for i in range(5)]
    anchor = {"id": 50, "role": "assistant", "content": "passage", "timestamp": "t",
              "session_title": "P"}
    passages = [(0.5, {"messages": [anchor], "anchor": anchor}) for _ in range(5)]
    rag = [(0.5, {"session_id": "x", "title": "R", "created_at": "2025-01-01",
                  "message_count": 3, "chunk_index": 0, "summary_text": "sum",
                  "first_msg_id": 70, "last_msg_id": 71}) for _ in range(5)]
    for limit in (1, 2, 3, 6, 10):
        out = memory._format_legacy_search("q", raw, rag, limit, passage_rows=passages)
        shown = (out.count("[Archive ID:") + out.count("🔎 [") + out.count("📌 ["))
        assert shown == limit, (limit, shown, out)
    out = memory._format_legacy_search("q", raw, rag, 6, passage_rows=passages)
    assert out.count("[Archive ID:") == 3 and out.count("🔎 [") == 2 and out.count("📌 [") == 1
    only_passages = memory._format_legacy_search("q", [], [], 3, passage_rows=passages)
    assert only_passages.count("🔎 [") == 3


def test_recency_breaks_near_ties_but_strong_old_memories_win() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "mossling.db"
        db = PulseDatabase(db_path)
        try:
            ensure_legacy_archive_tables(db.conn)
            same = [("user", f"Our moss and fern seedlings {FILLER}"),
                    ("assistant", f"They love damp soil {FILLER}")]
            _add_session(db.conn, "s-old-tie", "Old tie", same, day="2024-03-01")
            _add_session(db.conn, "s-new-tie", "New tie", same, day="2025-03-01")
            # The oldest chat is a pure garden memory; the newest only partly.
            _add_session(db.conn, "s-first", "First garden", [
                ("user", f"moss fern soil seedling sprout {FILLER}"),
                ("assistant", f"green moss fern soil {FILLER}"),
            ], day="2023-01-01")
            _add_session(db.conn, "s-mixed", "Mixed night", [
                ("user", f"moss under the stars {FILLER}"),
                ("assistant", f"fern by the telescope {FILLER}"),
            ], day="2025-06-01")
            db.conn.commit()
            model = TopicModel()
            _enrich(db_path, model)
            memory = _skill(db, root)
            with patch("skills.memory._get_embedding_model", return_value=model):
                result = memory.execute("search_legacy", {"query": "green growing", "limit": 10})
            # Identical meaning: the newer conversation comes first.
            assert result.index('"New tie"') < result.index('"Old tie"'), result
            # A clearly stronger old memory still outranks a weaker recent one.
            assert result.index('"First garden"') < result.index('"Mixed night"'), result
            # Displayed relevance stays pure meaning, without the bonus.
            tie_scores = re.findall(r'"(?:New|Old) tie" \(relevance: (\d+)%', result)
            assert len(tie_scores) == 2 and tie_scores[0] == tie_scores[1], result
        finally:
            db.close()


def test_parse_archive_time_formats() -> None:
    assert _parse_archive_time("2025-05-01 10:02").isoformat() == "2025-05-01T10:02:00"
    assert _parse_archive_time("2025-05-01T10:00:00Z").isoformat() == "2025-05-01T10:00:00"
    assert _parse_archive_time("2025-05-01T12:00:00+02:00").isoformat() == "2025-05-01T10:00:00"
    assert _parse_archive_time("1746093600").isoformat() == "2025-05-01T10:00:00"
    assert _parse_archive_time("1746093600000").isoformat() == "2025-05-01T10:00:00"
    assert _parse_archive_time("") is None
    assert _parse_archive_time("yesterday-ish") is None


if __name__ == "__main__":
    test_meaning_match_without_shared_keywords_and_best_message_anchor()
    test_exact_hit_suppresses_duplicate_passage()
    test_without_embedding_model_search_stays_lexical()
    test_unenriched_archive_is_unchanged()
    test_per_session_cap_and_cache_refresh_after_new_artifacts()
    test_overlapping_and_stale_artifacts_are_not_shown()
    test_layer_quotas_respect_limit()
    test_recency_breaks_near_ties_but_strong_old_memories_win()
    test_parse_archive_time_formats()
    print("[OK] archive semantic search")
