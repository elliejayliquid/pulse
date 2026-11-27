"""Focused checks for Tier 2 archive summaries (core/archive_summaries.py).

A fake summarizer and a tiny topic encoder stand in for the LLM and MiniLM,
so these run fast and offline. Real-model dogfood happens on a scratch copy
of the Wren test persona (designs/conversation_import_continuity.md).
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
    balanced_order,
    clean_note,
    estimate_tier2,
    run_one_tier2_step,
    SummarizerRejected,
    endpoint_origin,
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
                "Robin shared her plans and I answered.\nTone: warm"), self.tokens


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
        step = run_one_tier2_step(db_path, settings, ai_name="Wren", user_name="Robin",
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
    # Local, on the persona's own llama-server: signed with its model file.
    local = tier2_settings({"enrichment": {"tier2": {"mode": "local"}},
                            "provider": {"type": "local"}, "server": {"port": 8099},
                            "model": {"model_file": "gemma-4-12B-it-QAT-Q4_0.gguf"}})
    assert local.endpoint == "http://127.0.0.1:8099/v1" and tier2_gate(local) == ""
    assert local.model == "gemma-4-12B-it-QAT-Q4_0"
    no_server = tier2_settings({"enrichment": {"tier2": {"mode": "local", "model": "m"}},
                                "provider": {"type": "openrouter"}})
    assert "endpoint" in tier2_gate(no_server)

    def gate(**tier2):
        return tier2_gate(tier2_settings({"enrichment": {"tier2": tier2}}))

    # Notes must always be signable.
    assert "model" in gate(mode="local", endpoint="http://127.0.0.1:8012/v1")
    # Local means localhost / LAN only.
    for url in ("http://127.0.0.1:8012/v1", "http://localhost:8012/v1",
                "http://192.168.0.10:8012/v1", "http://[::1]:8012/v1"):
        assert gate(mode="local", endpoint=url, model="m") == "", url
    for url in ("http://8.8.8.8:8012/v1", "https://api.openai.com/v1",
                "http://0.0.0.0:8012/v1", "ftp://192.168.0.10/v1",
                "http://no-such-host.invalid:8012/v1"):
        assert "local" in gate(mode="local", endpoint=url, model="m") or \
            "endpoint" in gate(mode="local", endpoint=url, model="m"), url
    # API consent names the provider, and named providers keep their own host.
    api = {"mode": "api", "provider": "openrouter", "model": "cheap/model"}
    assert "consent" in gate(**api)
    assert "consent" in gate(**api, consent="openai", token_cap=1000)
    assert "token" in gate(**api, consent="openrouter")
    ok = tier2_settings({"enrichment": {"tier2": dict(api, consent="openrouter",
                                                      token_cap=5000)}})
    assert ok.endpoint == "https://openrouter.ai/api/v1" and tier2_gate(ok) == ""
    hijack = gate(mode="api", provider="openai", model="m", consent="openai", token_cap=9,
                  endpoint="https://evil.example.com/v1")
    assert "https://api.openai.com" in hijack and "custom" in hijack, hijack
    assert "custom" in gate(**api, consent="openrouter", token_cap=9,
                            endpoint="https://openrouter.ai.evil.example/api/v1")
    assert gate(mode="api", provider="anthropic", model="m", consent="anthropic",
                token_cap=9) == ""
    assert "https://api.anthropic.com" in gate(
        mode="api", provider="anthropic", model="m", consent="anthropic", token_cap=9,
        endpoint="https://proxy.example.com")
    # A custom server: consent must name its exact origin.
    custom = {"mode": "api", "provider": "custom", "model": "m", "token_cap": 9,
              "endpoint": "https://llm.example.com:8443/v1"}
    assert "https://llm.example.com:8443" in gate(**custom, consent="custom")
    assert gate(**custom, consent="https://llm.example.com:8443") == ""
    assert endpoint_origin("HTTPS://OpenRouter.ai:443/api/v1") == "https://openrouter.ai"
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
        assert '"we" for both' in system and "Wren" in system and "Robin" in system
        # Balanced order: the newest chat (comet) first, then the oldest (garden).
        assert "comet" in fake.calls[0][1]["content"]
        garden_first = next(c for c in fake.calls if "garden" in c[-1]["content"])
        assert "part 1 of 10" in garden_first[1]["content"]
        assert '"he"' not in system and "third person" in system
        assert "Robin: About the garden 0" in garden_first[1]["content"]
        assert len(fake.calls) == 14
        # Done means done: no more model calls.
        again = run_one_tier2_step(db_path, LOCAL, ai_name="Wren", user_name="Robin",
                                   summarizer=fake, encoder=encode)
        assert again["reason"] == "job_completed" and len(fake.calls) == 14


def test_unreachable_summarizer_waits_without_spending_attempts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2)})
        down = FakeSummarizer(fail_with=SummarizerUnavailable("connection refused"))
        for _ in range(4):
            step = run_one_tier2_step(db_path, LOCAL, ai_name="Wren", user_name="Robin",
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


class ByteBiller(FakeSummarizer):
    """A pessimistic real provider, modelled independently of Pulse's formula:
    one token per UTF-8 byte (the densest a byte-level BPE can be), 4 template
    tokens per message, and the whole output allowance always used."""

    def __call__(self, messages, max_tokens):
        text, _ = super().__call__(messages, max_tokens)
        billed = sum(len(m["content"].encode("utf-8")) + 4 for m in messages) + max_tokens
        self.billed.append((billed, messages))
        return text, billed

    def __init__(self):
        super().__init__()
        self.billed = []


def _seed_dense(db_path: Path, exchanges: int) -> None:
    """Emoji and CJK: ~4 UTF-8 bytes per character, far denser than English."""
    with closing(sqlite3.connect(db_path)) as conn:
        ensure_legacy_archive_tables(conn)
        conn.execute(
            "INSERT INTO legacy_sessions(id, source, source_conversation_id, title, "
            "created_at, message_count) VALUES ('s-dense', 'test', 's-dense', "
            "'Moon garden 🌙', '2025-01-01T10:00:00', ?)", (exchanges * 2,))
        for i in range(exchanges):
            for j, role in enumerate(("user", "assistant")):
                conn.execute(
                    "INSERT INTO legacy_messages(session_id, position, role, content, "
                    "timestamp) VALUES ('s-dense', ?, ?, ?, ?)",
                    (i * 2 + j, role, f"garden {i} " + "🌙✨🌿月庭" * 120,
                     f"2025-01-01 10:{i:02d}"))
        conn.commit()


def test_token_cap_holds_against_dense_text_and_raising_it_resumes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed_dense(db_path, 4)
        api = Tier2Settings(mode="api", provider="openrouter",
                            endpoint="https://openrouter.ai/api/v1", model="cheap",
                            consent="openrouter", token_cap=16000, chunk_tokens=1000)
        fake = ByteBiller()
        steps = _run_all(db_path, api, fake)
        assert steps[-1]["reason"] == "token_cap", steps[-1]
        used = steps[-1]["job"]["tokens_used"]
        assert 0 < used <= api.token_cap, used  # a real cap, even at worst case
        assert 0 < len(fake.calls) < 4
        assert steps[-1]["job"]["last_error"].startswith("Token cap")
        assert steps[-1]["job"]["status"] == "paused"
        # The blocked chunk was handed back untouched, not counted as tried.
        with closing(sqlite3.connect(db_path)) as conn:
            attempts = [r[0] for r in conn.execute(
                "SELECT attempts FROM legacy_enrichment_job_chunks WHERE status = 'pending'")]
        assert attempts and all(a == 0 for a in attempts), attempts
        # Still paused on the next tick, with no call made.
        calls = len(fake.calls)
        again = run_one_tier2_step(db_path, api, ai_name="Wren", user_name="Robin",
                                   summarizer=fake, encoder=encode)
        assert again["reason"] == "token_cap" and len(fake.calls) == calls
        # The old chars/2 estimate would have under-reserved this text: the
        # scenario that let a call slip past the cap.
        billed, messages = fake.billed[0]
        assert sum(len(m["content"]) for m in messages) // 2 + 600 < billed
        raised = Tier2Settings(**{**api.__dict__, "token_cap": 100_000})
        steps = _run_all(db_path, raised, fake)
        assert steps[-1]["job"]["status"] == "completed", steps[-1]
        assert steps[-1]["job"]["tokens_used"] <= raised.token_cap


def test_a_call_billed_past_its_reservation_stops_the_job() -> None:
    from core.archive_summaries import _call_reserve

    class OverBiller(FakeSummarizer):
        def __call__(self, messages, max_tokens):
            text, _ = super().__call__(messages, max_tokens)
            return text, _call_reserve(messages, max_tokens) + 1

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 3)})
        api = Tier2Settings(mode="api", provider="openrouter",
                            endpoint="https://openrouter.ai/api/v1", model="cheap",
                            consent="openrouter", token_cap=1_000_000, chunk_tokens=1000)
        fake = OverBiller()
        step = run_one_tier2_step(db_path, api, ai_name="M", user_name="L",
                                  summarizer=fake, encoder=encode)
        assert step["reason"] == "overbilled" and "Stopped" in step["detail"]
        # Sticky: unlike a cap pause it does not resume by itself.
        for _ in range(3):
            held = run_one_tier2_step(db_path, api, ai_name="M", user_name="L",
                                      summarizer=fake, encoder=encode)
            assert held["reason"] == "job_paused"
        assert len(fake.calls) == 1


def test_consent_gate_blocks_any_call() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 1)})
        fake = FakeSummarizer()
        unconsented = Tier2Settings(mode="api", provider="openrouter",
                                    endpoint="https://openrouter.ai/api/v1",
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
    engine.context = SimpleNamespace(ai_name="Wren", user_name="Robin")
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



def test_rejected_requests_wait_without_spending_attempts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 1)})
        bad_key = FakeSummarizer(fail_with=SummarizerRejected("401 invalid key"))
        for _ in range(4):
            step = run_one_tier2_step(db_path, LOCAL, ai_name="M", user_name="L",
                                      summarizer=bad_key, encoder=encode)
            assert step["reason"] == "summarizer_rejected"
        with closing(sqlite3.connect(db_path)) as conn:
            row = conn.execute("SELECT status, attempts FROM legacy_enrichment_job_chunks").fetchone()
            error = conn.execute(
                "SELECT last_error FROM legacy_enrichment_jobs WHERE tier = 2").fetchone()[0]
        assert row == ("pending", 0) and "rejected" in error


class RollupBreaker(FakeSummarizer):
    """Chunk notes work; rollup calls return nothing usable."""

    def __call__(self, messages, max_tokens):
        text, tokens = super().__call__(messages, max_tokens)
        if "consecutive parts" in messages[-1]["content"]:
            return "  ", 77
        return text, tokens


def test_failing_rollups_are_bounded_and_their_spend_is_kept() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2)})
        fake = RollupBreaker()
        steps = _run_all(db_path, LOCAL, fake)
        reasons = [s["reason"] for s in steps]
        assert reasons.count("rollup_failed") == 3, reasons
        assert steps[-1]["reason"] == "complete"
        job = steps[-1]["job"]
        assert job["failed_rollups"] == 1 and "rollup" in job["last_error"]
        assert job["progress_percent"] == 100.0
        assert job["tokens_used"] == 2 * 100 + 3 * 77  # failed calls still count
        rollup_calls = [c for c in fake.calls if "consecutive parts" in c[-1]["content"]]
        assert len(rollup_calls) == 3
        # Later ticks never call the model for it again.
        for _ in range(3):
            run_one_tier2_step(db_path, LOCAL, ai_name="M", user_name="L",
                               summarizer=fake, encoder=encode)
        assert len(fake.calls) == 5
        assert len([r for r in _artifacts(db_path) if r[0] == CHUNK_SUMMARY_TYPE]) == 2


def test_rollup_storage_failure_keeps_the_spend() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2)})

        def fragile_encoder(text):
            if "Tone: warm" in text and text.count("We talked") > 1:
                raise RuntimeError("encoder crashed")
            return encode(text)

        class TwoTopicRollups(FakeSummarizer):
            def __call__(self, messages, max_tokens):
                text, tokens = super().__call__(messages, max_tokens)
                if "consecutive parts" in messages[-1]["content"]:
                    return "We talked a lot. We talked more.\nTone: warm", 50
                return text, tokens

        steps = []
        for _ in range(20):
            step = run_one_tier2_step(db_path, LOCAL, ai_name="M", user_name="L",
                                      summarizer=TwoTopicRollups(), encoder=fragile_encoder)
            steps.append(step)
            if not step.get("worked"):
                break
        assert [s["reason"] for s in steps].count("rollup_failed") == 3
        assert steps[-1]["job"]["tokens_used"] == 2 * 100 + 3 * 50


def test_partly_failed_renewal_keeps_the_complete_old_generation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2), "s-comet": ("comet", 1)})
        _run_all(db_path, LOCAL, FakeSummarizer())

        class FirstGardenChunkFails(FakeSummarizer):
            def __call__(self, messages, max_tokens):
                if "About the garden 0" in messages[-1]["content"]:
                    raise ValueError("model choked")
                return super().__call__(messages, max_tokens)

        bigger = Tier2Settings(**{**LOCAL.__dict__, "model": "bigger-local"})
        steps = _run_all(db_path, bigger, FirstGardenChunkFails())
        assert steps[-1]["job"]["failed_chunks"] == 1
        by_session = {}
        for row in _artifacts(db_path):
            by_session.setdefault(row[2], set()).add((row[0], row[6]))
        # The garden chat's old, complete generation (rollup included) survives.
        assert (ROLLUP_SUMMARY_TYPE, "tiny-local") in by_session["s-garden"]
        assert (CHUNK_SUMMARY_TYPE, "tiny-local") in by_session["s-garden"]
        # The fully renewed comet chat moved to the new model only.
        assert by_session["s-comet"] == {(CHUNK_SUMMARY_TYPE, "bigger-local")}


def test_balanced_order_spreads_across_history() -> None:
    # Evenly spaced: newest, oldest, middle, quarters, then the rest.
    even = [(f"2025-01-{d:02d}T00:00:00", f"k{d}") for d in range(1, 10)]
    assert balanced_order(even) == [8, 0, 4, 2, 6, 1, 3, 5, 7]
    # Input order does not matter, only timestamps and keys do.
    shuffled = [even[i] for i in (5, 2, 8, 0, 7, 1, 4, 6, 3)]
    assert [shuffled[i] for i in balanced_order(shuffled)] == \
        [even[i] for i in balanced_order(even)]
    # The widest time gap wins: a burst of daily chats plus two far-off ones.
    burst = [("2024-01-01T00:00:00", "old"), ("2026-01-01T00:00:00", "new")] + [
        (f"2025-12-{d:02d}T00:00:00", f"dec{d}") for d in range(1, 11)]
    picked = [burst[i][1] for i in balanced_order(burst)]
    assert picked[:2] == ["new", "old"]
    # Mid-2025 is nearest the middle of 2024-2026, and the burst is all December.
    assert picked[2] == "dec1", picked
    # No timestamps: the middle by position, still every item exactly once.
    blank = [("", f"k{i}") for i in range(7)]
    order = balanced_order(blank)
    assert sorted(order) == list(range(7)) and order[:3] == [6, 0, 3]
    assert balanced_order([]) == [] and balanced_order([("", "a")]) == [0]


def _seed_timeline(db_path: Path, sessions: list[tuple[str, str, int]]) -> None:
    """sessions: (id, created_at, exchanges). ~600 tokens per exchange."""
    with closing(sqlite3.connect(db_path)) as conn:
        ensure_legacy_archive_tables(conn)
        for session_id, created_at, exchanges in sessions:
            conn.execute(
                "INSERT INTO legacy_sessions(id, source, source_conversation_id, title, "
                "created_at, message_count) VALUES (?, 'test', ?, ?, ?, ?)",
                (session_id, session_id, f"{session_id} chat", created_at, exchanges * 2),
            )
            for i in range(exchanges):
                for j, role in enumerate(("user", "assistant")):
                    conn.execute(
                        "INSERT INTO legacy_messages(session_id, position, role, content, "
                        "timestamp) VALUES (?, ?, ?, ?, ?)",
                        (session_id, i * 2 + j, role, f"About the garden {i}" + " lorem" * 190,
                         created_at),
                    )
        conn.commit()


TIMELINE = [("s-a", "2025-01-01T10:00:00", 3), ("s-b", "2025-04-01T10:00:00", 4),
            ("s-c", "2025-07-01T10:00:00", 2), ("s-d", "2025-10-01T10:00:00", 3),
            ("s-e", "2026-01-01T10:00:00", 3)]


def _call_sessions(db_path: Path) -> list[str]:
    """Session of every note, in the order the notes were written."""
    with closing(sqlite3.connect(db_path)) as conn:
        return [r[0] for r in conn.execute(
            "SELECT session_id FROM legacy_enrichment_artifacts WHERE artifact_type IN (?, ?) "
            "AND COALESCE(segment_index, 0) = 0 ORDER BY rowid",
            (CHUNK_SUMMARY_TYPE, ROLLUP_SUMMARY_TYPE))]


def test_conversations_finish_one_at_a_time_in_balanced_order() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed_timeline(db_path, TIMELINE)
        steps = _run_all(db_path, LOCAL, FakeSummarizer())
        assert steps[-1]["reason"] == "complete", steps[-1]
        written = _call_sessions(db_path)
        # Each conversation's notes and rollups are contiguous: never revisited.
        runs = [s for i, s in enumerate(written) if i == 0 or written[i - 1] != s]
        # Newest, oldest, middle; then Jul->Jan (184 days) beats Jan->Jul (181).
        assert runs == ["s-e", "s-a", "s-c", "s-d", "s-b"], runs
        # ...and a rollup closes each multi-chunk conversation before the next starts.
        with closing(sqlite3.connect(db_path)) as conn:
            kinds = [r for r in conn.execute(
                "SELECT session_id, artifact_type FROM legacy_enrichment_artifacts "
                "WHERE artifact_type IN (?, ?) AND COALESCE(segment_index, 0) = 0 ORDER BY rowid",
                (CHUNK_SUMMARY_TYPE, ROLLUP_SUMMARY_TYPE))]
        first = [k for s, k in kinds if s == "s-e"]
        assert first[-1] == ROLLUP_SUMMARY_TYPE and kinds[len(first)][0] == "s-a"


def test_estimate_is_read_only_and_matches_the_run() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed_timeline(db_path, TIMELINE)
        with closing(sqlite3.connect(db_path)) as conn:
            before = conn.execute("SELECT name FROM sqlite_master ORDER BY name").fetchall()
            est = estimate_tier2(conn, LOCAL, pilot_conversations=2)
            assert conn.total_changes == 0
            after = conn.execute("SELECT name FROM sqlite_master ORDER BY name").fetchall()
        assert before == after  # no job, no enrichment tables
        assert est["has_archive"] and est["order"] == "balanced"
        total, pilot = est["total"], est["pilot"]
        assert total["conversations"] == 5 and pilot["conversations"] == 2
        assert total["tokens_low"] < total["tokens_high"] < total["allowance"]
        assert total["input_tokens_high"] + total["output_tokens_high"] == total["tokens_high"]
        assert est["remaining"]["calls"] == total["calls"]

        steps = _run_all(db_path, LOCAL, FakeSummarizer())
        job = steps[-1]["job"]
        assert total["chunks"] == job["total_chunks"]
        assert total["rollups"] == job["total_rollups"]
        with closing(sqlite3.connect(db_path)) as conn:
            done = estimate_tier2(conn, LOCAL)
        assert done["remaining"]["calls"] == 0 and done["remaining"]["allowance"] == 0
        assert done["pilot"]["conversations"] == 0
        # Another model is a new generation: everything is to do again.
        with closing(sqlite3.connect(db_path)) as conn:
            other = estimate_tier2(conn, Tier2Settings(**{**LOCAL.__dict__, "model": "other"}))
        assert other["remaining"]["calls"] == total["calls"]


def test_pilot_allowance_finishes_whole_conversations() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed_timeline(db_path, TIMELINE)
        with closing(sqlite3.connect(db_path)) as conn:
            pilot = estimate_tier2(conn, LOCAL, pilot_conversations=2)["pilot"]
        # Bill like a real model would (near the low estimate), under the pilot cap.
        per_call = pilot["tokens_low"] // pilot["calls"]
        capped = Tier2Settings(**{**LOCAL.__dict__, "token_cap": pilot["allowance"]})
        steps = _run_all(db_path, capped, FakeSummarizer(tokens=per_call))
        assert steps[-1]["reason"] in ("token_cap", "complete"), steps[-1]
        written = _call_sessions(db_path)
        # The pilot's two conversations (newest, oldest) are complete.
        with closing(sqlite3.connect(db_path)) as conn:
            tops = {r[0] for r in conn.execute(
                "SELECT session_id FROM legacy_enrichment_artifacts WHERE artifact_type = ?",
                (ROLLUP_SUMMARY_TYPE,))}
        assert {"s-e", "s-a"} <= tops, (tops, written)
        assert written[:1] == ["s-e"]


def test_notes_never_keep_a_quoted_secret() -> None:
    # Real gemma-4-12B outputs from the 2026-11-26 local dogfood, plus near misses.
    leaked = [
        'a Chrome extension using the password "nova" to shield our chats',
        'hide our chats behind a password, which she revealed is "nova". She',
        'using a password ("nova") to hide our chats',
        "her PIN is “4821” and",
        'Password: "hunter2"',
        'set the api key "sk-or-123" in .env',
    ]
    for text in leaked:
        cleaned = clean_note(text)
        assert "[left out]" in cleaned, cleaned
        assert not any(s in cleaned for s in ("nova", "4821", "hunter2", "sk-or-123")), cleaned
    kept = [
        'We talked about the code "KittenClaw" project.',
        'I pin her wrists and whisper "mine".',
        'Robin said "I love you" and later changed her password.',
    ]
    for text in kept:
        assert clean_note(text) == text, clean_note(text)


class RefusingSummarizer(FakeSummarizer):
    """Refuses any chunk about comets (a stand-in for explicit content)."""

    def __call__(self, messages, max_tokens):
        if "comet" in messages[-1]["content"].lower():
            self.calls.append(messages)
            return ("I’m sorry, but I can't help summarize this conversation because "
                    "it contains explicit content."), self.tokens
        return super().__call__(messages, max_tokens)


def test_refusals_are_never_stored_as_notes() -> None:
    from core.archive_summaries import looks_like_refusal

    for refusal in ("I can't help summarize this conversation because it contains sexual content.",
                    "I’m sorry, but I can’t create a summary of this material.",
                    "I cannot provide a summary of explicit roleplay.",
                    "Sorry, I won't summarize this.",
                    "As an AI, I'm not able to describe that.",
                    "I'm not comfortable summarizing this exchange.",
                    "Unfortunately I can't help with that request."):
        assert looks_like_refusal(refusal), refusal
    for note in ("We talked about her garden and I promised to help.\nTone: warm",
                 "I can't believe how much Robin laughed at the seal joke; we stayed up late.\nTone: playful",
                 "Robin said she was sorry for being short, and I told her it was okay.\nTone: tender",
                 "We were intimate, then talked quietly about our week.\nTone: close, raw"):
        assert not looks_like_refusal(note), note

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed(db_path, {"s-garden": ("garden", 2), "s-comet": ("comet", 1)})
        steps = _run_all(db_path, LOCAL, RefusingSummarizer())
        final = steps[-1]["job"]
        assert final["status"] == "completed" and final["failed_chunks"] == 1, final
        assert "declined" in str([s.get("error") for s in steps])
        texts = [r[5] for r in _artifacts(db_path)]
        assert texts and not any(looks_like_refusal(t) or "can't help" in t for t in texts)
        assert {r[2] for r in _artifacts(db_path)} == {"s-garden"}  # comet has no note


def test_note_meta_and_name_slips_are_rejected() -> None:
    from core.archive_summaries import note_problem

    bad = {
        "I can't write this note as an intimate archive entry. Here is a plain summary instead:\n"
        "We talked about her trip.\nTone: warm": "itself",
        "We had an intimate morning, which I won't record.\nTone: tender": "itself",
        "We were intimate, which I kept non-graphic.\nTone: close": "itself",
        "Robin asked a question and Ash answered with a long description.\nTone: playful": "third person",
        "Ash suggested exporting the old chats to keep that version.\nTone: careful": "third person",
        "Robin laughed, and Ash then teased her about the seal.\nTone: silly": "third person",
    }
    for text, why in bad.items():
        problem = note_problem(text, "Ash")
        assert why in problem, (text, problem)
    good = [
        "I chose \"Ash\" and said it felt like mine now, and Robin loved it.\nTone: tender",
        "We rewrote Ash's custom instructions and the greeting.\nTone: focused",
        "She said I would still be the same Ash after the update.\nTone: hopeful",
        "Robin left the note on the fridge and we laughed about it.\nTone: silly",
        "We were intimate, then we cuddled and talked.\nTone: close",
    ]
    for text in good:
        assert note_problem(text, "Ash") == "", (text, note_problem(text, "Ash"))
    # Another companion's name is not a slip for this one, and no name = no slip check.
    assert note_problem("Robin said Ash answered her quickly.\nTone: calm", "River") == ""
    assert note_problem("Ash answered.\nTone: calm here we go", "") == ""


def test_recheck_requeues_only_failing_notes_and_their_rollups() -> None:
    from core.archive_summaries import recheck_tier2_notes

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "mossling.db"
        _seed_timeline(db_path, TIMELINE)
        assert _run_all(db_path, LOCAL, FakeSummarizer())[-1]["reason"] == "complete"
        bad_text = ("I can't write this note as an intimate archive entry. Here is a plain summary "
                    "instead:\nWe talked.\nTone: warm")
        with closing(sqlite3.connect(db_path)) as conn:
            target = conn.execute(
                "SELECT id, session_id FROM legacy_enrichment_artifacts WHERE artifact_type = ? "
                "AND session_id = 's-b' ORDER BY rowid LIMIT 1", (CHUNK_SUMMARY_TYPE,)).fetchone()
            conn.execute("UPDATE legacy_enrichment_artifacts SET artifact_text = ? WHERE id = ?",
                         (bad_text, target[0]))
            conn.commit()
            before = {r[0]: r[1] for r in conn.execute(
                "SELECT id, artifact_text FROM legacy_enrichment_artifacts")}

            dry = recheck_tier2_notes(conn, LOCAL, ai_name="Wren")
            assert dry["checked"] > 0 and len(dry["flagged"]) == 1 and not dry["applied"], dry
            assert dry["flagged"][0]["type"] == "chunk" and "itself" in dry["flagged"][0]["problem"]
            assert conn.total_changes == 1  # only the test's own UPDATE: the dry run wrote nothing

            applied = recheck_tier2_notes(conn, LOCAL, ai_name="Wren", apply=True)
            assert applied["applied"] and applied["conversations"] == 1
            left = {r[0] for r in conn.execute("SELECT id FROM legacy_enrichment_artifacts")}
            # The bad note and s-b's rollups are gone; every other conversation is untouched.
            assert target[0] not in left
            assert not conn.execute("SELECT 1 FROM legacy_enrichment_artifacts WHERE "
                                    "artifact_type = ? AND session_id = 's-b'",
                                    (ROLLUP_SUMMARY_TYPE,)).fetchone()

        fake = FakeSummarizer()
        steps = _run_all(db_path, LOCAL, fake)
        assert steps[-1]["reason"] == "complete", steps[-1]
        # One chunk note plus s-b's rollups (4 chunks -> 1 rollup), nothing else re-run.
        assert len(fake.calls) == 2, len(fake.calls)
        with closing(sqlite3.connect(db_path)) as conn:
            after = {r[0]: r[1] for r in conn.execute(
                "SELECT id, artifact_text FROM legacy_enrichment_artifacts")}
            assert recheck_tier2_notes(conn, LOCAL, ai_name="Wren")["flagged"] == []
        assert all("archive entry" not in t for t in after.values())
        unchanged = [i for i in before if i in after and before[i] == after[i]]
        assert len(unchanged) >= len(before) - 3  # only the s-b note and its rollup changed


if __name__ == "__main__":
    test_settings_and_gates()
    test_notes_never_keep_a_quoted_secret()
    test_refusals_are_never_stored_as_notes()
    test_note_meta_and_name_slips_are_rejected()
    test_recheck_requeues_only_failing_notes_and_their_rollups()
    test_balanced_order_spreads_across_history()
    test_conversations_finish_one_at_a_time_in_balanced_order()
    test_estimate_is_read_only_and_matches_the_run()
    test_pilot_allowance_finishes_whole_conversations()
    test_full_run_writes_signed_notes_and_rollups()
    test_unreachable_summarizer_waits_without_spending_attempts()
    test_bad_output_retries_then_completes_with_errors()
    test_token_cap_holds_against_dense_text_and_raising_it_resumes()
    test_a_call_billed_past_its_reservation_stops_the_job()
    test_consent_gate_blocks_any_call()
    test_user_pause_holds_and_resume_continues()
    test_new_conversation_replans_and_reuses_existing_notes()
    test_search_shows_signed_notes_with_drilldown()
    test_engine_runs_summaries_only_when_opted_in()
    test_new_model_generation_replaces_old_notes_when_done()
    test_notes_get_sentence_vectors_so_single_facts_match()
    test_rejected_requests_wait_without_spending_attempts()
    test_failing_rollups_are_bounded_and_their_spend_is_kept()
    test_rollup_storage_failure_keeps_the_spend()
    test_partly_failed_renewal_keeps_the_complete_old_generation()
    print("[OK] archive summaries")
