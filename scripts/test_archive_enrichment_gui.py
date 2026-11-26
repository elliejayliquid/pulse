"""GUI routes for the Enrichment window's archive notes (Tier 2).

Covers gui/api.py get_archive_enrichment_overview, preview_archive_enrichment,
save_archive_enrichment_settings, pause/resume_tier2_enrichment, and the
shared read-only core/archive_overview.py. Offline: no model, no box.
"""

import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

sys.path.append(os.getcwd())

from core.archive_enrichment import plan_archive_enrichment
from core.archive_overview import archive_enrichment_overview, tier2_state
from core.archive_summaries import Tier2Settings, plan_tier2_summaries, tier2_settings
from core.legacy_archive import ensure_legacy_archive_tables
from gui.api import PulseAPI

SECRET_TEXT = "Piper bites when you rub her belly"
SECRET_KEY = "sk-or-v1-supersecret"
LOCAL_TIER2 = ('enrichment:\n  tier2:\n    mode: "local"\n'
               '    endpoint: "http://127.0.0.1:8013/v1"\n    model: "gemma-4-12B"\n')


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_persona(root: Path, name: str = "demo", config: str = LOCAL_TIER2) -> Path:
    persona_dir = root / "personas" / name
    (persona_dir / "data").mkdir(parents=True)
    (persona_dir / "persona.yaml").write_text(f"name: {name.title()}\n", encoding="utf-8")
    (persona_dir / "config.yaml").write_text(config, encoding="utf-8")
    db_path = persona_dir / "data" / f"{name}.db"
    with closing(sqlite3.connect(db_path)) as conn:
        ensure_legacy_archive_tables(conn)
        for n, created in enumerate(("2025-01-01T10:00:00", "2025-06-01T10:00:00",
                                     "2026-01-01T10:00:00")):
            sid = f"s-{n}"
            conn.execute(
                "INSERT INTO legacy_sessions(id, source, source_conversation_id, title, "
                "created_at, message_count) VALUES (?, 'test', ?, ?, ?, 4)",
                (sid, sid, f"Chat {n}", created),
            )
            for i in range(4):
                conn.execute(
                    "INSERT INTO legacy_messages(session_id, position, role, content, timestamp) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (sid, i, "user" if i % 2 == 0 else "assistant",
                     f"{SECRET_TEXT} {i}" + " lorem" * 300, created),
                )
        plan_archive_enrichment(conn, schedule_mode="paused")  # a Tier 1 job
        conn.commit()
    return db_path


def _no_leaks(payload) -> None:
    text = json.dumps(payload)
    assert SECRET_TEXT not in text, "archive text leaked into a payload"
    assert SECRET_KEY not in text, "an API key value leaked into a payload"


def test_local_overview_preview_and_read_only() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = _make_persona(root)
        (root / "personas" / "demo" / ".env").write_text(
            f"OPENROUTER_API_KEY={SECRET_KEY}\n", encoding="utf-8")
        api = PulseAPI(root)
        before = _digest(db_path)

        result = api.get_archive_enrichment_overview("demo")
        assert result["ok"], result
        overview = result["overview"]
        assert overview["source"] == "local-db" and overview["remote"] is False
        assert overview["archive"]["conversations"] == 3
        assert overview["tier1"]["status"] == "paused"
        assert overview["tier2"]["status"] == "waiting", overview["tier2"]
        assert overview["settings"]["destination"] == "http://127.0.0.1:8013"
        _no_leaks(result)

        # A stale local endpoint is never silently reused for a named provider...
        stale = api.preview_archive_enrichment(
            "demo", {"mode": "api", "provider": "openrouter", "model": "m"})
        assert "https://openrouter.ai" in stale["preview"]["gate"], stale
        # ...the window clears it when a named provider is chosen.
        draft = {"mode": "api", "provider": "openrouter", "model": "anthropic/claude-haiku-5.5",
                 "endpoint": ""}
        result = api.preview_archive_enrichment("demo", draft, pilot_conversations=1)
        assert result["ok"] and result["source"] == "local-db", result
        preview = result["preview"]
        assert "consent" in preview["gate"]
        assert preview["settings"]["key"] == "present"  # found in the persona .env
        assert preview["settings"]["required_consent"] == "openrouter"
        assert preview["estimate"]["pilot"]["conversations"] == 1
        assert preview["estimate"]["total"]["conversations"] == 3
        _no_leaks(result)
        # Opening, previewing and estimating wrote nothing.
        assert _digest(db_path) == before
        # ...and the config file is untouched by a preview.
        assert "mode: \"local\"" in (root / "personas" / "demo" / "config.yaml").read_text()


def test_save_validates_and_never_starts_work() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = _make_persona(root)
        api = PulseAPI(root)
        before = _digest(db_path)
        bad = api.save_archive_enrichment_settings(
            "demo", {"mode": "api", "provider": "openrouter", "model": "m", "endpoint": ""})
        assert bad["ok"] is False and "consent" in bad["error"], bad
        good = api.save_archive_enrichment_settings(
            "demo", {"mode": "api", "provider": "openrouter", "model": "m", "endpoint": "",
                     "consent": "openrouter", "token_cap": 250000})
        assert good["ok"] and good["changed"], good
        assert "next time" in good["notice"] or "Restart" in good["notice"]
        assert api.save_archive_enrichment_settings(
            "demo", {"token_cap": 250000})["notice"] == "No changes to save."
        assert _digest(db_path) == before  # saving settings queued nothing
        config = (root / "personas" / "demo" / "config.yaml").read_text(encoding="utf-8")
        import yaml
        assert tier2_settings(yaml.safe_load(config)).token_cap == 250000


def test_local_pause_and_resume_only_touch_tier2_jobs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = _make_persona(root)
        settings = Tier2Settings(mode="local", provider="local",
                                 endpoint="http://127.0.0.1:8013/v1", model="gemma-4-12B")
        with closing(sqlite3.connect(db_path)) as conn:
            job = plan_tier2_summaries(conn, settings)
            tier1_id = conn.execute(
                "SELECT id FROM legacy_enrichment_jobs WHERE tier = 1").fetchone()[0]
            conn.commit()
        api = PulseAPI(root)
        paused = api.pause_tier2_enrichment("demo", job["id"])
        assert paused["ok"] and paused["job"]["job_status"] == "paused", paused
        overview = api.get_archive_enrichment_overview("demo")["overview"]
        assert overview["tier2"]["status"] == "paused", overview["tier2"]
        resumed = api.resume_tier2_enrichment("demo", job["id"])
        assert resumed["ok"] and resumed["job"]["job_status"] == "queued", resumed
        wrong = api.pause_tier2_enrichment("demo", tier1_id)
        assert wrong["ok"] is False and "not an archive notes job" in wrong["error"]
        missing = api.pause_tier2_enrichment("demo", "summary_nope")
        assert missing["ok"] is False and "not found" in missing["error"]


class _FakeRemote:
    def __init__(self, answer: dict):
        self.answer, self.calls = answer, []

    def is_remote(self, persona):
        return True

    def enrichment(self, persona, *args, timeout=45):
        self.calls.append(args)
        return self.answer

    def unsynced(self, persona):
        return {"files": ["config.yaml"]}

    # used by get_status() for running checks
    def status(self, persona):
        return {"running": False, "remote": True}

    def running_on_box(self, persona):
        return False


def test_remote_routes_go_to_the_box_and_never_write_the_backup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = _make_persona(root, "boxboy")
        (root / "personas" / "boxboy" / "remote.json").write_text("{}", encoding="utf-8")
        settings = Tier2Settings(mode="local", provider="local",
                                 endpoint="http://127.0.0.1:8013/v1", model="gemma-4-12B")
        with closing(sqlite3.connect(db_path)) as conn:
            job = plan_tier2_summaries(conn, settings)
            conn.commit()
        api = PulseAPI(root)
        before = _digest(db_path)

        # Box unreachable: last-known overview from the backup, controls refused.
        api.remote = _FakeRemote({"ok": False, "error": "ssh: connect timed out"})
        overview = api.get_archive_enrichment_overview("boxboy")
        assert overview["ok"], overview
        ov = overview["overview"]
        assert ov["source"] == "remote-last-known" and ov["remote"] is True
        assert "timed out" in ov["remote_error"] and ov["unsynced"] == ["config.yaml"]
        preview = api.preview_archive_enrichment("boxboy", {"model": "other"})
        assert preview["ok"] and preview["source"] == "remote-last-known", preview
        refused = api.pause_tier2_enrichment("boxboy", job["id"])
        assert refused["ok"] is False and "timed out" in refused["error"]
        assert _digest(db_path) == before  # the PC backup was never written
        _no_leaks([overview, preview])

        # Box reachable: its answers pass straight through, with the right arguments.
        live = {"ok": True, "overview": {"source": "remote-live", "tier2": {"status": "running"}},
                "estimate": {"gate": ""}, "job": {"job_id": job["id"], "job_status": "pausing"}}
        api.remote = _FakeRemote(live)
        ov = api.get_archive_enrichment_overview("boxboy")["overview"]
        assert ov["source"] == "remote-live" and ov["tier2"]["status"] == "running"
        assert api.preview_archive_enrichment("boxboy", {"model": "m"}, 2)["source"] == "remote-live"
        assert api.pause_tier2_enrichment("boxboy", job["id"])["job"]["job_status"] == "pausing"
        assert api.remote.calls == [("overview",), ("estimate", '{"model": "m"}', "2"),
                                    ("pause", job["id"])]
        saved = api.save_archive_enrichment_settings("boxboy", {"model": "gemma-4-27B"})
        assert saved["ok"] and "Sync config.yaml to the box" in saved["notice"], saved
        assert _digest(db_path) == before


def test_state_mapping_names_every_case() -> None:
    local = Tier2Settings(mode="local", provider="local", endpoint="http://127.0.0.1:1/v1",
                          model="m")
    api = Tier2Settings(mode="api", provider="openrouter", endpoint="https://openrouter.ai/api/v1",
                        model="m", consent="openrouter", token_cap=10)

    def state(settings=local, has_archive=True, gate="", key="not_needed", **job):
        full = None if job.get("none") else {
            "generation_spec": settings.spec, "archive_changed": False, "status": "queued",
            "last_error": "", "failed_chunks": 0, "failed_rollups": 0, **job}
        return tier2_state(settings, has_archive=has_archive, gate=gate, key=key, job=full)[0]

    assert state(settings=Tier2Settings()) == "off"
    assert state(has_archive=False) == "no_archive"
    assert state(gate="consent missing") == "needs_setup"
    assert state(settings=api, key="missing") == "needs_setup"
    assert state(none=True) == "waiting"
    assert state(generation_spec="older") == "waiting"
    assert state(archive_changed=True) == "outdated"
    assert state(status="completed") == "complete"
    assert state(status="completed", failed_rollups=1) == "complete_with_errors"
    assert state(status="paused", last_error="Token cap: the next call...") == "token_cap"
    assert state(status="paused", last_error="Stopped: a call was billed...") == "overbilled"
    assert state(status="paused") == "paused"
    assert state(last_error="Waiting for the summarizer: refused") == "summarizer_unavailable"
    assert state(last_error="The summarizer rejected the request: 401") == "summarizer_rejected"
    assert state() == "running"


def test_overview_without_archive_or_db() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        missing = archive_enrichment_overview(Path(tmp) / "none.db", {})
        assert missing["archive"]["conversations"] == 0 and missing["tier2"]["status"] == "off"
        local = archive_enrichment_overview(
            Path(tmp) / "none.db",
            {"enrichment": {"tier2": {"mode": "local", "endpoint": "http://127.0.0.1:1/v1",
                                      "model": "m"}}})
        assert local["tier2"]["status"] == "no_archive"


if __name__ == "__main__":
    test_local_overview_preview_and_read_only()
    test_save_validates_and_never_starts_work()
    test_local_pause_and_resume_only_touch_tier2_jobs()
    test_remote_routes_go_to_the_box_and_never_write_the_backup()
    test_state_mapping_names_every_case()
    test_overview_without_archive_or_db()
    print("[OK] archive enrichment GUI routes")
