"""Focused checks for Tier 2 archive summaries (core/archive_summaries.py).

A fake summarizer and a tiny topic encoder stand in for the LLM and MiniLM,
so these run fast and offline. Real-model dogfood happens on a scratch copy
of the Mossling test persona (designs/conversation_import_continuity.md).
"""

import asyncio
import os
import re
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.append(os.getcwd())

from core.archive_enrichment import pause_enrichment_job, resume_enrichment_job
from core.archive_summaries import (
    CHUNK_SUMMARY_TYPE,
    ROLLUP_SUMMARY_TYPE,
    SummarizerUnavailable,
    Tier2Settings,
    _rollups_needed,
    clean_note,
    run_one_tier2_step,
    tier2_gate,
    tier2_settings,
)
from core.db import PulseDatabase
from core.legacy_archive import ensure_legacy_archive_tables
from skills.memory import MemorySkill

LOCAL = Tier2Settings(mode="local", provider="local", endpoint="http://127.0.0.1:9/v1",
                      model="tiny-local", chunk_tokens=1000)
VOCAB = {"garden": 0, "moss": 0, "fern": 0, "comet": 1, "telescope": 1, "bread": 2, "oven": 2}


def encode(text: str) -> np.ndarray:
    vec = np.zeros(4, dtype=np.float32)
    for word in re.findall(r"[a-z]+", text.lower()):
        vec[VOCAB.get(word, 3)] += 1.0 if word in VOCAB else 0.05
    return vec / (np.linalg.norm(vec) or 1.0)


class FakeModel:
    def encode(self, texts, normalize_embeddings=True):
        if isinstance(texts, str):
            return encode(texts)
        return np.vstack([encode(t) for t in texts])


class FakeSummarizer:
    """Echoes the topic words it sees so notes stay searchable."""

    def __init__(self, fail_with: Exception | None = None, tokens: int = 100):
        self.calls: list[list[dict]] = []
        self.fail_with = fail_with
        self.tokens = tokens

    def __call__(self, messages: list[dict], max_tokens: int) -> tuple[str, int]:
        self.calls.append(messages)
        if self.fail_with:
            raise self.fail_with
        body = messages[-1]["content"].lower()
        topics = sorted({w for w in re.findall(r"[a-z]+", body) if w in VOCAB})
        return (f"<think>plan</think>We talked about {', '.join(topics) or 'the day'}. "
                "Lena shared her plans and I answered.\nTone: warm"), self.tokens


def _seed(db_path: Path, sessions: dict[str, tuple[str, int]]) -> None:
    """sessions: id -> (topic word, exchange count). ~600 tokens per exchange."""
    with closing(sqlite3.connect(db_path)) as conn:
        ensure_legacy_archive_tables(conn)
        for n, (session_id, (topic, exchanges)) in enumerate(sessions.items()):
            conn.execute(
                "INSERT INTO legacy_sessions(id, source, source_conversation_id, title, "
                "created_at, message_count) VALUES (?, 'test', ?, ?, ?, ?)",
                (session_id, session_id, f"{topic.title()} chat", f"2025-0{n + 1}-01T10:00:00",
                 exchanges * 2),
            )
            for i in range(exchanges):
                filler = " lorem" * 190
                for j, role in enumerate(("user", "assistant")):
                    conn.execute(
                        "INSERT INTO legacy_messages(session_id, position, role, content, "
                        "timestamp) VALUES (?, ?, ?, ?, ?)",
                        (session_id, i * 2 + j, role, f"About the {topic} {i}{filler}",
                         f"2025-0{n + 1}-01 10:{i:02d}"),
                    )
        conn.commit()


def _run_all(db_path: Path, settings: Tier2Settings, summarizer, limit: int = 200) -> list[dict]:
    steps = []
    for _ in range(limit):
        step = run_one_tier2_step(db_path, settings, ai_name="Mossling", user_name="Lena",
                                  summarizer=summarizer, encoder=encode)
        steps.append(step)
        if not step.get("worked"):
            break
    return steps


def _artifacts(db_path: Path) -> list[tuple]:
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(
            "SELECT artifact_type, hierarchy_level, session_id, first_message_id, "
            "last_message_id, artifact_text, model FROM legacy_enrichment_artifacts "
            "WHERE artifact_type IN (?, ?) ORDER BY session_id, hierarchy_level, first_message_id",
            (CHUNK_SUMMARY_TYPE, ROLLUP_SUMMARY_TYPE),
        ).fetchall()


def test_settings_and_gates() -> None:
    assert tier2_gate(tier2_settings({})) == "Tier 2 summaries are off."
    import yaml
    unquoted = yaml.safe_load("enrichment:\n  tier2:\n    mode: off\n")
    assert tier2_settings(unquoted).mode == "off"
    local = tier2_settings({"enrichment": {"tier2": {"mode": "local"}},
                            "provider": {"type": "local"}, "server": {"port": 8099}})
    assert local.endpoint == "http://127.0.0.1:8099/v1" and tier2_gate(local) == ""
    no_server = tier2_settings({"enrichment": {"tier2": {"mode": "local"}},
                                "provider": {"type": "openrouter"}})
    assert "endpoint" in tier2_gate(no_server)
    api = {"mode": "api", "provider": "openrouter", "model": "cheap/model"}
    assert "consent" in tier2_gate(tier2_settings({"enrichment": {"tier2": api}}))
    wrong = dict(api, consent="openai", token_cap=1000)
    assert "consent" in tier2_gate(tier2_settings({"enrichment": {"tier2": wrong}}))
    uncapped = dict(api, consent="openrouter")
    assert "token" in tier2_gate(tier2_settings({"enrichment": {"tier2": uncapped}}))
    ok = tier2_settings({"enrichment": {"tier2": dict(uncapped, token_cap=5000)}})
    assert ok.endpoint == "https://openrouter.ai/api/v1" and tier2_gate(ok) == ""
    assert _rollups_needed(1) == 0 and _rollups_needed(2) == 1
    assert _rollups_needed(9) == 2 and _rollups_needed(10) == 3
    assert clean_note("<think>x</think>Here is the note:\nWe met.") == "We met."


def test_full_run_writes_signed_notes_and_rollups() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 10), "s-comet": ("comet", 1)})
        fake = FakeSummarizer()
        steps = _run_all(db_path, LOCAL, fake)
        assert steps[-1]["reason"] == "complete", steps[-1]
        job = steps[-1]["job"]
        assert job["status"] == "completed" and job["progress_percent"] == 100.0
        assert job["completed_chunks"] == 11 and job["total_rollups"] == 3
        assert job["tokens_used"] == 100 * 14
        rows = _artifacts(db_path)
        chunk_notes = [r for r in rows if r[0] == CHUNK_SUMMARY_TYPE]
        rollups = [r for r in rows if r[0] == ROLLUP_SUMMARY_TYPE]
        assert len(chunk_notes) == 11 and len(rollups) == 3
        assert sorted(r[1] for r in rollups) == [1, 1, 2]
        top = [r for r in rollups if r[1] == 2][0]
        garden_spans = [r for r in chunk_notes if r[2] == "s-garden"]
        # The top rollup covers the whole conversation's source span.
        assert top[3] == min(r[3] for r in garden_spans)
        assert top[4] == max(r[4] for r in garden_spans)
        assert all("<think>" not in r[5] and r[6] == "tiny-local" for r in rows)
        system = fake.calls[0][0]["content"]
        assert '"we" for both' in system and "Mossling" in system and "Lena" in system
        assert "part 1 of 10" in fake.calls[0][1]["content"]
        assert "Lena: About the garden 0" in fake.calls[0][1]["content"]
        assert len(fake.calls) == 14
        # Done means done: no more model calls.
        again = run_one_tier2_step(db_path, LOCAL, ai_name="Mossling", user_name="Lena",
                                   summarizer=fake, encoder=encode)
        assert again["reason"] == "job_completed" and len(fake.calls) == 14


def test_unreachable_summarizer_waits_without_spending_attempts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2)})
        down = FakeSummarizer(fail_with=SummarizerUnavailable("connection refused"))
        for _ in range(4):
            step = run_one_tier2_step(db_path, LOCAL, ai_name="Mossling", user_name="Lena",
                                      summarizer=down, encoder=encode)
            assert step["reason"] == "summarizer_unavailable"
        with closing(sqlite3.connect(db_path)) as conn:
            statuses = conn.execute(
                "SELECT status, attempts FROM legacy_enrichment_job_chunks").fetchall()
            job = conn.execute(
                "SELECT status, last_error FROM legacy_enrichment_jobs WHERE tier = 2").fetchone()
        assert all(s == "pending" and a == 0 for s, a in statuses), statuses
        assert job[0] == "queued" and job[1].startswith("Waiting for the summarizer")
        assert _artifacts(db_path) == []
        steps = _run_all(db_path, LOCAL, FakeSummarizer())
        assert steps[-1]["job"]["status"] == "completed"


def test_bad_output_retries_then_completes_with_errors() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 1)})
        broken = FakeSummarizer(fail_with=ValueError("bad gateway text"))
        steps = _run_all(db_path, LOCAL, broken)
        assert [s["reason"] for s in steps[:3]] == ["chunk_failed"] * 3
        assert steps[2]["final"] is True
        final = steps[-1]["job"]
        assert final["status"] == "completed" and final["failed_chunks"] == 1
        assert "could not be summarized" in final["last_error"]


def test_token_cap_pauses_and_raising_it_resumes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 3)})
        api = Tier2Settings(mode="api", provider="openrouter", endpoint="https://x/v1",
                            model="cheap", consent="openrouter", token_cap=250,
                            chunk_tokens=1000)
        fake = FakeSummarizer(tokens=150)
        steps = _run_all(db_path, api, fake)
        assert steps[-1]["reason"] == "token_cap", steps[-1]
        assert len(fake.calls) == 2  # 150 + 150 >= 250: the third call never happens
        assert "Token cap reached" in steps[-1]["job"]["last_error"]
        assert steps[-1]["job"]["status"] == "paused"
        raised = Tier2Settings(**{**api.__dict__, "token_cap": 10_000})
        steps = _run_all(db_path, raised, fake)
        assert steps[-1]["job"]["status"] == "completed", steps[-1]


def test_consent_gate_blocks_any_call() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 1)})
        fake = FakeSummarizer()
        unconsented = Tier2Settings(mode="api", provider="openrouter", endpoint="https://x/v1",
                                    model="cheap", token_cap=1000)
        step = run_one_tier2_step(db_path, unconsented, ai_name="M", user_name="L",
                                  summarizer=fake, encoder=encode)
        assert step["reason"] == "gated" and not fake.calls


def test_user_pause_holds_and_resume_continues() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 3)})
        fake = FakeSummarizer()
        first = run_one_tier2_step(db_path, LOCAL, ai_name="M", user_name="L",
                                   summarizer=fake, encoder=encode)
        with closing(sqlite3.connect(db_path)) as conn:
            pause_enrichment_job(conn, first["job"]["id"])
            conn.commit()
        held = run_one_tier2_step(db_path, LOCAL, ai_name="M", user_name="L",
                                  summarizer=fake, encoder=encode)
        assert held["reason"] == "job_paused" and len(fake.calls) == 1
        with closing(sqlite3.connect(db_path)) as conn:
            resume_enrichment_job(conn, first["job"]["id"])
            conn.commit()
        steps = _run_all(db_path, LOCAL, fake)
        assert steps[-1]["job"]["status"] == "completed"


def test_new_conversation_replans_and_reuses_existing_notes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2)})
        fake = FakeSummarizer()
        _run_all(db_path, LOCAL, fake)
        calls_before = len(fake.calls)  # 2 chunks + 1 rollup
        _seed(db_path, {"s-bread": ("bread", 1)})
        steps = _run_all(db_path, LOCAL, fake)
        assert steps[-1]["job"]["status"] == "completed"
        reasons = [s["reason"] for s in steps if s.get("worked")]
        assert reasons.count("reused") == 2 and reasons.count("chunk") == 1, reasons
        assert len(fake.calls) == calls_before + 1  # only the new chat; rollup reused


def test_search_shows_signed_notes_with_drilldown() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2), "s-comet": ("comet", 1)})
        _run_all(db_path, LOCAL, FakeSummarizer())
        db = PulseDatabase(db_path)
        try:
            memory = MemorySkill({"_db": db, "_shared_db": db, "_persona_name": "mossling",
                                  "_user_name": "lena",
                                  "paths": {"memories": str(root / "memories")}})
            with patch("skills.memory._get_embedding_model", return_value=FakeModel()):
                result = memory.execute("search_legacy",
                                        {"query": "moss and fern growing", "limit": 6})
            assert "Related conversation summaries:" in result, result
            assert '"Garden chat"' in result and '"Comet chat"' not in result
            assert "(archive note by tiny-local)" in result
            ids = [int(i) for i in re.findall(r"get_legacy_context\(message_id=(\d+)\)", result)]
            with closing(sqlite3.connect(db_path)) as conn:
                garden_ids = {r[0] for r in conn.execute(
                    "SELECT id FROM legacy_messages WHERE session_id = 's-garden'")}
            assert ids and set(ids) <= garden_ids
        finally:
            db.close()


def test_engine_runs_summaries_only_when_opted_in() -> None:
    from core.engine import PulseEngine

    engine = PulseEngine.__new__(PulseEngine)
    engine.db = SimpleNamespace(db_path=Path("p.db"))
    engine.context = SimpleNamespace(ai_name="Mossling", user_name="Lena")
    engine._enrichment_idle_seconds = 60
    engine._last_activity = 0
    engine._tier2_status = None
    engine.config = {}
    with patch("core.engine.run_one_tier2_step") as step:
        asyncio.run(engine._run_idle_summaries(600))
        step.assert_not_called()
    engine.config = {"enrichment": {"tier2": {"mode": "local", "endpoint": "http://h/v1",
                                              "seconds_per_tick": 0}}}
    job = {"id": "j", "status": "queued", "completed_chunks": 1, "total_chunks": 4}
    with patch("core.engine.run_one_tier2_step",
               return_value={"worked": True, "reason": "chunk", "job": job}) as step:
        asyncio.run(engine._run_idle_summaries(600))
        assert step.call_count == 1  # zero time budget: one call per tick
    assert engine._tier2_status["completed_chunks"] == 1


def test_new_model_generation_replaces_old_notes_when_done() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2)})
        _run_all(db_path, LOCAL, FakeSummarizer())
        bigger = Tier2Settings(**{**LOCAL.__dict__, "model": "bigger-local"})
        steps = _run_all(db_path, bigger, FakeSummarizer())
        assert steps[-1]["job"]["status"] == "completed"
        models = {row[6] for row in _artifacts(db_path)}
        assert models == {"bigger-local"}, models


def test_notes_get_sentence_vectors_so_single_facts_match() -> None:
    from core.archive_summaries import note_segments
    note = ("We planned the garden beds. Later we talked about a comet we saw. Ok.\n"
            "Tone: calm")
    parts = note_segments(note)
    assert parts[0] == note and len(parts) == 3
    assert parts[2] == "Later we talked about a comet we saw. Ok."
    assert all("Tone" not in part for part in parts[1:])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "mossling.db"
        _seed(db_path, {"s-mixed": ("garden", 1)})

        def mixed(messages, max_tokens):
            return ("We planned garden beds with moss and fern and lots of soil and "
                    "lorem lorem lorem lorem. One night we watched a comet.\nTone: calm"), 50

        _run_all(db_path, LOCAL, mixed)
        with closing(sqlite3.connect(db_path)) as conn:
            counts = conn.execute("SELECT segment_count, length(artifact_embedding) "
                                  "FROM legacy_enrichment_artifacts").fetchall()
        assert counts == [(3, 3 * 4 * 4)], counts
        db = PulseDatabase(db_path)
        try:
            memory = MemorySkill({"_db": db, "_shared_db": db, "_persona_name": "m",
                                  "_user_name": "l",
                                  "paths": {"memories": str(root / "memories")}})
            with patch("skills.memory._get_embedding_model", return_value=FakeModel()):
                result = memory.execute("search_legacy", {"query": "comet telescope"})
            # The whole note is mostly garden; its comet sentence still matches.
            score = int(re.search(r"relevance: (\d+)%", result).group(1))
            assert '"Garden chat"' in result and score >= 90, result
            assert "…One night we watched a comet." in result, result
        finally:
            db.close()


if __name__ == "__main__":
    test_settings_and_gates()
    test_full_run_writes_signed_notes_and_rollups()
    test_unreachable_summarizer_waits_without_spending_attempts()
    test_bad_output_retries_then_completes_with_errors()
    test_token_cap_pauses_and_raising_it_resumes()
    test_consent_gate_blocks_any_call()
    test_user_pause_holds_and_resume_continues()
    test_new_conversation_replans_and_reuses_existing_notes()
    test_search_shows_signed_notes_with_drilldown()
    test_engine_runs_summaries_only_when_opted_in()
    test_new_model_generation_replaces_old_notes_when_done()
    test_notes_get_sentence_vectors_so_single_facts_match()
    print("[OK] archive summaries")
