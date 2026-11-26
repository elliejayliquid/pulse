"""Read-only overview of a persona's archive enrichment, for the Enrichment window.

One function, ``archive_enrichment_overview()``, shared by the PC GUI (local
personas, and the PC backup copy of a remote one) and ``pulse_ctl.py
enrichment`` on the box (remote personas, live). It opens the database
read-only and never writes: no job, no table creation, no recovery.

The result is numbers and labels only. It never contains archive text,
notes, prompts, or API key values (designs/conversation_import_continuity.md,
"Backend/API contract for the GUI slice").
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from core.archive_enrichment import enrichment_job_status
from core.archive_summaries import (
    PROVIDER_KEY_ENV,
    Tier2Settings,
    endpoint_origin,
    estimate_tier2,
    required_consent,
    tier2_gate,
    tier2_job_status,
    tier2_settings,
)

DETAIL_CHARS = 300


def open_readonly(db_path: str | Path) -> sqlite3.Connection:
    """A connection that cannot write, even by accident."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=10)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone())


def _latest_job_id(conn: sqlite3.Connection, tier: int) -> str:
    if not _table_exists(conn, "legacy_enrichment_jobs"):
        return ""
    row = conn.execute(
        "SELECT id FROM legacy_enrichment_jobs WHERE tier = ? "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        (int(tier),),
    ).fetchone()
    return str(row[0]) if row else ""


def key_env_name(settings: Tier2Settings) -> str:
    """The env var an API run reads its key from ('' when none is needed)."""
    if settings.mode != "api":
        return ""
    return settings.api_key_env or PROVIDER_KEY_ENV.get(settings.provider, "")


def key_status(settings: Tier2Settings, env: dict[str, str] | None = None) -> str:
    """present / missing / not_needed. Never the value."""
    name = key_env_name(settings)
    if not name:
        return "not_needed"
    source = os.environ if env is None else env
    return "present" if str(source.get(name) or "").strip() else "missing"


def public_settings(settings: Tier2Settings, key: str) -> dict[str, Any]:
    """What the window may show about the saved settings (no secrets)."""
    return {
        "mode": settings.mode,
        "provider": settings.provider,
        "endpoint": settings.endpoint,
        "model": settings.model,
        "api_key_env": key_env_name(settings),
        "key": key,
        "consent": settings.consent,
        "required_consent": required_consent(settings) if settings.mode == "api" else "",
        "destination": (required_consent(settings) if settings.mode == "api"
                        else endpoint_origin(settings.endpoint)),
        "token_cap": settings.token_cap,
        "generation_spec": settings.spec,
    }


def _short(text: str) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= DETAIL_CHARS else text[:DETAIL_CHARS - 1] + "…"


def tier2_state(settings: Tier2Settings, *, has_archive: bool, gate: str, key: str,
                job: dict[str, Any] | None) -> tuple[str, str]:
    """(status, detail) for the Archive notes lane, in the window's vocabulary.

    off, no_archive, needs_setup, waiting, summarizer_unavailable,
    summarizer_rejected, running, paused, token_cap, overbilled, outdated,
    complete, complete_with_errors.
    """
    if settings.mode == "off":
        return "off", "Archive notes are off. Keyword and semantic search still work."
    if not has_archive:
        return "no_archive", "Add chats to searchable history first."
    if gate:
        return "needs_setup", gate
    if key == "missing":
        return "needs_setup", f"Missing API key: set {key_env_name(settings)} in .env."
    if job is None or job.get("generation_spec") != settings.spec:
        return "waiting", "Not started for these settings yet. Runs when the companion is idle."
    if job.get("archive_changed"):
        return "outdated", "The archive changed since this plan. It will be re-planned before more work."
    status, error = str(job.get("status") or ""), str(job.get("last_error") or "")
    if status == "completed":
        if job.get("failed_chunks") or job.get("failed_rollups"):
            return "complete_with_errors", _short(error) or "Some notes could not be written."
        return "complete", ""
    if status == "paused":
        if error.startswith("Token cap"):
            return "token_cap", _short(error)
        if error.startswith("Stopped:"):
            return "overbilled", _short(error)
        return "paused", "Paused. Resume to continue."
    if error.startswith("Waiting for the summarizer"):
        if settings.mode == "local":
            return "summarizer_unavailable", "Waiting for the local model to be reachable."
        return "summarizer_unavailable", _short(error)
    if error.startswith("The summarizer rejected"):
        return "summarizer_rejected", _short(error)
    if status in ("pausing",):
        return "paused", "Pausing after the current note."
    return "running", ""


def archive_enrichment_overview(db_path: str | Path, config: dict, *,
                                env: dict[str, str] | None = None,
                                source: str = "local-db") -> dict[str, Any]:
    """Coverage and Tier 2 status for one persona database, read-only.

    config is the merged persona config (it supplies enrichment.tier2 and,
    for local mode, the persona's own llama-server). env is where the API
    key would be found; it is only checked for presence.
    """
    settings = tier2_settings(config)
    key = key_status(settings, env)
    result: dict[str, Any] = {
        "source": source,
        "settings": public_settings(settings, key),
        "archive": {"conversations": 0, "messages": 0, "first_date": "", "last_date": ""},
        "tier1": None,
        "tier2": None,
    }
    path = Path(db_path)
    conn = open_readonly(path) if path.is_file() else None
    try:
        has_archive = bool(conn) and _table_exists(conn, "legacy_sessions")
        if has_archive:
            row = conn.execute(
                "SELECT COUNT(*), MIN(NULLIF(created_at, '')), MAX(NULLIF(created_at, '')) "
                "FROM legacy_sessions"
            ).fetchone()
            messages = conn.execute("SELECT COUNT(*) FROM legacy_messages").fetchone()[0]
            result["archive"] = {"conversations": int(row[0] or 0), "messages": int(messages or 0),
                                 "first_date": str(row[1] or ""), "last_date": str(row[2] or "")}
            has_archive = bool(row[0])

        tier1_id = _latest_job_id(conn, 1) if conn else ""
        if tier1_id:
            t1 = enrichment_job_status(conn, tier1_id)
            result["tier1"] = {
                "job_id": t1["id"], "status": t1["status"],
                "completed_chunks": t1["completed_chunks"], "total_chunks": t1["total_chunks"],
                "failed_chunks": int(t1["chunk_counts"].get("failed", 0)),
                "progress_percent": t1["progress_percent"], "updated_at": t1["updated_at"],
                "archive_changed": t1["archive_changed"],
            }

        tier2_id = _latest_job_id(conn, 2) if conn else ""
        job = tier2_job_status(conn, tier2_id, ensure=False) if tier2_id else None
        gate = tier2_gate(settings) if settings.mode != "off" else ""
        status, detail = tier2_state(settings, has_archive=has_archive, gate=gate, key=key, job=job)
        lane: dict[str, Any] = {"status": status, "detail": detail, "job_id": ""}
        if job is not None:
            lane.update({
                "job_id": job["id"],
                "job_status": job["status"],
                "matches_settings": job["generation_spec"] == settings.spec,
                "progress_percent": job["progress_percent"],
                "completed_chunks": job["completed_chunks"], "total_chunks": job["total_chunks"],
                "failed_chunks": job["failed_chunks"],
                "completed_rollups": job["completed_rollups"], "total_rollups": job["total_rollups"],
                "failed_rollups": job["failed_rollups"],
                "tokens_used": job["tokens_used"],
                "created_at": job["created_at"], "updated_at": job["updated_at"],
                "archive_changed": job["archive_changed"],
                "generation_spec": job["generation_spec"],
            })
        lane["token_cap"] = settings.token_cap
        lane["model"] = settings.model
        lane["provider"] = settings.provider
        lane["destination"] = result["settings"]["destination"]
        result["tier2"] = lane
        return result
    finally:
        if conn is not None:
            conn.close()


def archive_enrichment_estimate(db_path: str | Path, config: dict, *,
                                env: dict[str, str] | None = None,
                                pilot_conversations: int | None = None) -> dict[str, Any]:
    """Read-only estimate for (draft) settings: what a run would plan and cost in tokens."""
    settings = tier2_settings(config)
    key = key_status(settings, env)
    gate = tier2_gate(settings) if settings.mode != "off" else ""
    out: dict[str, Any] = {"settings": public_settings(settings, key), "gate": gate,
                           "estimate": None}
    path = Path(db_path)
    if not path.is_file():
        return out
    conn = open_readonly(path)
    try:
        if not _table_exists(conn, "legacy_sessions"):
            return out
        kwargs = {} if pilot_conversations is None else {"pilot_conversations": pilot_conversations}
        out["estimate"] = estimate_tier2(conn, settings, **kwargs)
        return out
    finally:
        conn.close()


def control_tier2(db_path: str | Path, job_id: str, action: str) -> dict[str, Any]:
    """Pause or resume one Tier 2 job in a live persona database.

    Writes, so it is only for the database the persona actually runs on:
    a local persona's DB from the GUI, or a remote persona's DB from
    pulse_ctl on the box. Never the PC's backup copy of a remote persona.
    """
    from core.archive_enrichment import pause_enrichment_job, resume_enrichment_job

    if action not in ("pause", "resume"):
        raise ValueError("Action must be pause or resume.")
    conn = sqlite3.connect(str(db_path), timeout=10)
    try:
        row = conn.execute(
            "SELECT tier FROM legacy_enrichment_jobs WHERE id = ?", (str(job_id or ""),)
        ).fetchone() if _table_exists(conn, "legacy_enrichment_jobs") else None
        if not row:
            raise ValueError("Archive notes job not found.")
        if int(row[0]) != 2:
            raise ValueError("That job is not an archive notes job.")
        if action == "pause":
            pause_enrichment_job(conn, str(job_id))
        else:
            resume_enrichment_job(conn, str(job_id))
        conn.commit()
        job = tier2_job_status(conn, str(job_id), ensure=False)
        return {"job_id": job["id"], "job_status": job["status"]}
    finally:
        conn.close()


def load_persona_config(app_root: str | Path, persona: str) -> tuple[dict, dict[str, str], Path]:
    """(merged config, env, database path) for one persona, quietly.

    Mirrors pulse.resolve_persona for what enrichment needs (base config +
    persona overlay, the per-persona database), without importing pulse.py,
    which would reconfigure logging. env layers the process environment, the
    root .env and the persona .env, as the daemon does; it is only used to
    check whether a key is present.
    """
    import yaml
    from dotenv import dotenv_values

    root = Path(app_root)
    persona_dir = root / "personas" / persona

    def load(path: Path) -> dict:
        try:
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except FileNotFoundError:
            return {}

    def merge(base: dict, overlay: dict) -> dict:
        out = dict(base)
        for key, value in (overlay or {}).items():
            out[key] = (merge(out[key], value)
                        if isinstance(out.get(key), dict) and isinstance(value, dict) else value)
        return out

    config = merge(load(root / "config.yaml"), load(persona_dir / "config.yaml"))
    env: dict[str, str] = dict(os.environ)
    for env_file in (root / ".env", persona_dir / ".env"):
        if env_file.is_file():
            env.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
    return config, env, persona_dir / "data" / f"{persona}.db"


def apply_tier2_draft(config: dict, draft: dict | None) -> dict:
    """The merged config with a window draft laid over enrichment.tier2 (no I/O)."""
    allowed = {"mode", "provider", "endpoint", "model", "api_key_env", "consent", "token_cap"}
    draft = {k: v for k, v in (draft or {}).items() if k in allowed}
    enrichment = dict((config or {}).get("enrichment") or {})
    tier2 = dict(enrichment.get("tier2") or {})
    tier2.update(draft)
    enrichment["tier2"] = tier2
    return {**(config or {}), "enrichment": enrichment}
