"""Backend bridge for the Pulse Engine desktop GUI.

Phase 1 is intentionally read-only for persona configs. The GUI can inspect
personas, merged config, identity, status files, and logs without mutating the
project.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from core import yaml_loader
from core.archive_enrichment import (
    ensure_enrichment_tables,
    latest_enrichment_job,
    pause_enrichment_job,
    plan_archive_enrichment,
    recover_interrupted_enrichment_jobs,
    resume_enrichment_job,
)
from core.archive_pricing import openrouter_snapshot, priced_estimate
from core.archive_overview import (
    apply_tier2_draft,
    archive_enrichment_estimate,
    archive_enrichment_overview,
    control_tier2,
    load_persona_config,
)
from core.legacy_archive import (
    archive_batch_summary,
    archive_batch_status,
    archive_staged_batch,
    continuation_preflight,
    ensure_legacy_archive_tables,
    legacy_migration_preview,
    migrate_legacy_database,
    remove_archived_conversation,
)
from gui.backup import BackupManager
from gui.config_editor import ConfigEditor, _set_top_level_field
from gui.import_preview import preview_import_file
from gui.import_staging import (
    clean_curation,
    delete_batch,
    list_batches,
    load_batch,
    stage_batch,
    update_curation,
)
from gui.openrouter_import import parse_openrouter_chat
from gui.remote_bridge import RemoteBridge
from core.db import PulseDatabase, normalize_resident_id
from core.scheduler import (
    ScheduleManager,
    describe_cron,
    generate_schedule_id,
    parse_human_time,
    parse_recurring_time,
)
from core.journal_mirror import (
    journal_memory_display_text,
    search_summary_is_thin,
)
from skills.journal import VALID_ENTRY_TYPES


STATUS_STALE_AFTER_SECONDS = 120
LANTERN_STALE_HOURS = 24
LANTERN_EXPIRED_HOURS = 7 * 24
LANTERN_FIELDS = ("mode", "mood", "focus", "note", "open_thread")
GARDEN_WIDTH = 12
GARDEN_HEIGHT = 8
GARDEN_EMPTY = "."
GARDEN_SEEDLING = "🌱"
GARDEN_SPROUT = "🌿"
GARDEN_SHIMMER = "✨"
GARDEN_WILTED = "🥀"
CORE_ANCHOR_TEMPLATES = {
    "_self": {
        "title": "Who I Am",
        "sections": (
            "who_i_am",
            "what_im_like",
            "my_preferences",
            "how_i_present_myself",
            "what_im_working_on",
            "extra_notes",
        ),
    },
    "_user": {
        "title": "About My Human",
        "sections": (
            "who_they_are",
            "what_theyre_like",
            "their_preferences",
            "how_they_communicate",
            "extra_notes",
        ),
    },
    "_relationship": {
        "title": "Our Relationship",
        "sections": (
            "how_we_relate",
            "our_dynamic",
            "shared_context",
            "boundaries_or_norms",
            "extra_notes",
        ),
    },
}


PROVIDER_KEY_MAP = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "bedrock": "AWS_BEARER_TOKEN_BEDROCK",
}

PROVIDER_KEY_LABELS = {
    "OPENROUTER_API_KEY": "OpenRouter API Key",
    "OPENAI_API_KEY": "OpenAI API Key",
    "ANTHROPIC_API_KEY": "Anthropic API Key",
    "AWS_BEARER_TOKEN_BEDROCK": "AWS Bedrock API Key",
    "TELEGRAM_BOT_TOKEN": "Telegram Bot Token",
}

SECRET_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,80}$")
MEMORY_STATUSES = {"current", "historical", "superseded", "archived"}
MEMORY_CONFIDENCES = {"high", "medium", "low"}
MEMORY_SOURCES = {"user_defined", "model_extracted", "imported", "system"}
PERSONA_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
RESERVED_PERSONA_NAMES = {"__base__", "_template"}


SKILL_ICONS = {
    "dev": "{}",
    "garden": "🌱",
    "journal": "📖",
    "lantern": "🕯",
    "lor": "🌐",
    "mcp": "🔌",
    "memory": "🧠",
    "paint": "🎨",
    "schedule": "⏰",
    "sticker": "★",
    "tasks": "✓",
    "tts": "🔊",
    "web_search": "🔍",
}


@dataclass
class ProcessInfo:
    persona: str
    pid: int
    started_at: str
    process: Any = None


def deep_merge(base: dict, overlay: dict) -> dict:
    """Recursively merge overlay into base. Overlay values win."""
    merged = dict(base or {})
    for key, value in (overlay or {}).items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml_loader.safe_load(f) or {}


def _parse_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 4:
        return "****"
    return "********" + value[-4:]


def _secret_label(key_name: str) -> str:
    return PROVIDER_KEY_LABELS.get(key_name, key_name)


def _env_line_key(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        return None
    key = stripped.split("=", 1)[0].strip()
    return key if SECRET_KEY_RE.match(key) else None


def _write_env_preserving(path: Path, updates: dict[str, str | None]) -> None:
    """Apply env var updates while preserving comments, order, and unknown lines."""
    existing_lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    remaining = dict(updates)
    output: list[str] = []

    for line in existing_lines:
        key = _env_line_key(line)
        if key and key in remaining:
            value = remaining.pop(key)
            if value:
                output.append(f"{key}={value}")
            continue
        output.append(line)

    for key, value in remaining.items():
        if value:
            output.append(f"{key}={value}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    content = "\n".join(output)
    tmp.write_text((content + "\n") if content else "", encoding="utf-8")
    os.replace(tmp, path)


def _safe_rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _connect_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open a GUI-side SQLite connection that waits briefly on writer locks."""
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def _yaml_scalar(value: str) -> str:
    dumped = yaml.safe_dump({"value": value}, allow_unicode=True, sort_keys=False)
    return dumped.split(":", 1)[1].strip()


def _replace_top_level_scalar(path: Path, key: str, value: str) -> None:
    replacement = f"{key}: {_yaml_scalar(value)}"
    lines = path.read_text(encoding="utf-8").splitlines()
    replaced = False
    for index, line in enumerate(lines):
        if re.match(rf"^{re.escape(key)}\s*:", line):
            lines[index] = replacement
            replaced = True
            break
    if not replaced:
        lines.insert(0, replacement)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class PulseAPI:
    """Backend bridge called from JS as window.pywebview.api.*."""

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.base_config_path = self.root / "config.yaml"
        self.personas_dir = self.root / "personas"
        self.prefs_path = self.root / "data" / "gui_prefs.json"
        self.backups = BackupManager(self.root)
        self.config_editor = ConfigEditor(self.root, self.backups)
        self.processes: dict[str, ProcessInfo] = {}
        self._window = None
        self._close_requested: list[str] | None = None
        self._force_close = False
        self._import_previews: dict[str, dict[str, Any]] = {}
        self.remote = RemoteBridge(self.root)

    # Persona management

    def list_personas(self) -> list[dict]:
        personas: list[dict] = [self._base_persona_summary()]
        if self.personas_dir.exists():
            for path in sorted(self.personas_dir.iterdir()):
                if not path.is_dir() or path.name.startswith(".") or path.name == "_template":
                    continue
                personas.append(self._persona_summary(path.name))
        return personas

    def load_persona(self, name: str) -> dict:
        base_config = _load_yaml(self.base_config_path)
        base_identity = self._load_identity(None)

        if name == "__base__":
            config = base_config
            identity = base_identity
            persona_dir = self.root
            overlay = {}
        else:
            persona_dir = self.personas_dir / name
            overlay = _load_yaml(persona_dir / "config.yaml")
            config = deep_merge(base_config, overlay)
            identity = deep_merge(base_identity, self._load_identity(name))
            self._apply_persona_defaults(config, name)

        return {
            "name": name,
            "display_name": identity.get("name") or ("Base Config" if name == "__base__" else name.title()),
            "config": config,
            "overlay": overlay,
            "identity": identity,
            "summary": self._build_summary(name, config, identity),
            "skills": self._list_skills(config),
            "channels": self._list_channels(config),
            "key_status": self.get_key_status(name),
            "status": self.get_status(name),
            "core_anchors": self._core_anchor_statuses(name),
            "remote": self._remote_info(name),
            "paths": {
                "persona_dir": _safe_rel(persona_dir, self.root),
                "config": _safe_rel(persona_dir / "config.yaml", self.root) if name != "__base__" else "config.yaml",
                "identity": self._identity_path(name),
                "avatar": self._avatar_data_uri(name),
            },
        }

    def preview_persona_save(self, name: str, changes: dict) -> dict:
        try:
            preview = self.config_editor.preview(name, changes)
            return {"ok": True, "preview": preview}
        except (FileNotFoundError, ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}

    def save_persona(self, name: str, changes: dict, identity: dict | None = None) -> dict:
        try:
            return self.config_editor.save(name, changes)
        except (FileNotFoundError, ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}

    def create_persona(self, fields: Any) -> dict:
        created_dir: Path | None = None
        try:
            cleaned = self._clean_new_persona_fields(fields)
            slug = cleaned["slug"]
            persona_dir = self.personas_dir / slug
            template_dir = self.personas_dir / "_template"

            if not template_dir.is_dir():
                raise FileNotFoundError("Persona template not found: personas/_template")
            if persona_dir.exists():
                raise ValueError(f"Persona already exists: {slug}")

            self.personas_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(template_dir, persona_dir)
            created_dir = persona_dir

            identity_path = persona_dir / "persona.yaml"
            if not identity_path.exists():
                raise FileNotFoundError("Template is missing persona.yaml")
            _replace_top_level_scalar(identity_path, "name", cleaned["display_name"])
            _replace_top_level_scalar(identity_path, "user_name", cleaned["user_name"])

            db_path = self._persona_database_path(slug)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            db = PulseDatabase(db_path)
            db.close()

            summary = self._persona_summary(slug)
            return {
                "ok": True,
                "persona": summary,
                "name": slug,
                "display_name": cleaned["display_name"],
                "db_path": _safe_rel(db_path, self.root),
            }
        except (FileNotFoundError, ValueError, OSError, yaml.YAMLError) as e:
            if created_dir is not None:
                try:
                    resolved = created_dir.resolve()
                    personas_root = self.personas_dir.resolve()
                    if resolved.parent == personas_root and resolved.name not in RESERVED_PERSONA_NAMES:
                        shutil.rmtree(resolved)
                except OSError:
                    pass
            return {"ok": False, "error": str(e)}

    def delete_persona(self, name: str) -> dict:
        return {
            "ok": False,
            "error": "Persona deletion/archive is planned for a later safe-write phase.",
        }

    def import_openrouter_chat(self, persona: str, path: str) -> dict:
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        if self._persona_is_running(persona):
            return {"ok": False, "error": "Stop this persona before importing conversation history."}
        try:
            export_path = Path(path).expanduser()
            if not export_path.is_absolute():
                export_path = (self.root / export_path).resolve()
            if not export_path.is_file():
                raise FileNotFoundError("OpenRouter export file not found.")
            parsed = parse_openrouter_chat(export_path)
            db_path = self._persona_database_path(persona)
            db = PulseDatabase(db_path)
            try:
                session_id = self._unique_session_id(db, parsed.session_id)
                db.create_session(session_id, parsed.title)
                for message in parsed.messages:
                    db.save_message(
                        session_id,
                        message.role,
                        message.content,
                        timestamp=message.timestamp,
                    )
            finally:
                db.close()
            return {
                "ok": True,
                "session_id": session_id,
                "title": parsed.title,
                "imported_messages": len(parsed.messages),
                "skipped_reasoning": parsed.skipped_reasoning,
                "path": str(export_path),
            }
        except (FileNotFoundError, ValueError, OSError, sqlite3.Error, json.JSONDecodeError) as e:
            return {"ok": False, "error": str(e)}

    def preview_conversation_import(self, path: str) -> dict:
        """Dry-run a conversation export into normalized preview data.

        This intentionally does not write to persona DBs, memories, journals, or
        live sessions. The parsed batch is cached in memory for click-through
        detail until the GUI process exits or another preview replaces it.
        """
        try:
            export_path = self._resolve_import_file(path, "Conversation export file")
            batch = preview_import_file(export_path)
            preview_id = self._preview_id(export_path)
            batch_dict = batch.to_dict()
            # One preview at a time: a parsed batch can be hundreds of MB, so
            # a new preview evicts the previous one instead of accumulating.
            self._import_previews.clear()
            self._import_previews[preview_id] = {
                "path": str(export_path),
                "batch": batch,
            }
            return {
                "ok": True,
                "preview_id": preview_id,
                "path": self._display_import_path(export_path),
                "batch": batch_dict,
            }
        except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as e:
            return {"ok": False, "error": str(e)}

    def get_import_preview_conversation(
        self,
        preview_id: str,
        conversation_id: str,
        message_offset: int = 0,
        message_limit: int = 160,
    ) -> dict:
        entry = self._import_previews.get(str(preview_id or ""))
        if not entry:
            return {"ok": False, "error": "Import preview expired. Choose the export again."}
        batch = entry["batch"]
        for conversation in batch.conversations:
            if conversation.id == conversation_id:
                return {
                    "ok": True,
                    "conversation": conversation.to_detail_dict(message_offset, message_limit),
                }
        return {"ok": False, "error": "Conversation not found in this preview."}

    def stage_import(self, persona: str, preview_id: str, curation: Any = None) -> dict:
        """Persist the current preview into the persona's staging tables.

        Writes only to the import_* quarantine tables — never to live
        sessions, messages, memories, journal, or context. Re-staging the
        same export replaces its previous staged rows.
        """
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        entry = self._import_previews.get(str(preview_id or ""))
        if not entry:
            return {"ok": False, "error": "Import preview expired. Choose the export again."}
        try:
            cleaned = clean_curation(curation)
            db_path = self._persona_database_path(persona)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = _connect_sqlite(db_path)
            try:
                result = stage_batch(conn, str(preview_id), entry["batch"], entry["path"], cleaned)
                conn.commit()
            finally:
                conn.close()
            entry["staged_persona"] = persona
            return {"ok": True, "batch_id": str(preview_id), **result}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def list_import_batches(self, persona: str) -> dict:
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": True, "batches": []}
            conn = _connect_sqlite(db_path)
            try:
                return {"ok": True, "batches": list_batches(conn)}
            finally:
                conn.close()
        except (OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def resume_import_batch(self, persona: str, batch_id: str = "") -> dict:
        """Load a staged batch back into the preview cache for browsing."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "No staged imports for this persona yet."}
            conn = _connect_sqlite(db_path)
            try:
                if not batch_id:
                    batches = list_batches(conn)
                    if not batches:
                        return {"ok": False, "error": "No staged imports for this persona yet."}
                    batch_id = batches[0]["id"]
                loaded = load_batch(conn, str(batch_id))
            finally:
                conn.close()
            if not loaded:
                return {"ok": False, "error": "Staged import not found."}
            self._import_previews.clear()
            self._import_previews[str(batch_id)] = {
                "path": loaded["file_path"],
                "batch": loaded["batch"],
                "staged_persona": persona,
            }
            return {
                "ok": True,
                "preview_id": str(batch_id),
                "path": loaded["file_path"],
                "staged": True,
                "staged_at": loaded["staged_at"],
                "choices": loaded["choices"],
                "continuation_id": loaded["continuation_id"],
                "batch": loaded["batch"].to_dict(),
            }
        except (OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def update_import_curation(self, persona: str, batch_id: str, curation: Any = None) -> dict:
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            cleaned = clean_curation(curation)
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Staged import not found."}
            conn = _connect_sqlite(db_path)
            try:
                updated = update_curation(conn, str(batch_id or ""), cleaned)
                conn.commit()
            finally:
                conn.close()
            if not updated:
                return {"ok": False, "error": "Staged import not found."}
            return {"ok": True, "batch_id": str(batch_id)}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def delete_import_batch(self, persona: str, batch_id: str) -> dict:
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Staged import not found."}
            conn = _connect_sqlite(db_path)
            try:
                removed = delete_batch(conn, str(batch_id or ""))
                conn.commit()
            finally:
                conn.close()
            if not removed:
                return {"ok": False, "error": "Staged import not found."}
            entry = self._import_previews.get(str(batch_id or ""))
            if entry:
                entry.pop("staged_persona", None)
            return {"ok": True}
        except (OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def prepare_import_archive(self, persona: str, batch_id: str) -> dict:
        """Compute the staging-to-archive confirmation without archiving rows."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Staged import not found."}
            conn = _connect_sqlite(db_path)
            try:
                summary = archive_batch_summary(conn, str(batch_id or ""))
                migration = legacy_migration_preview(
                    conn,
                    self._configured_legacy_database_path(persona),
                )
                conn.commit()  # Archive schema setup only; staged/live rows are unchanged.
            finally:
                conn.close()
            return {"ok": True, "summary": summary, "legacy_migration": migration}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def archive_import_batch(self, persona: str, batch_id: str) -> dict:
        """Add kept staged chats to the persona-local searchable archive.

        This is Phase 3a only: it writes legacy_* archive tables and never
        touches live sessions/messages, memories, journal entries, or context.
        """
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Staged import not found."}
            conn = _connect_sqlite(db_path)
            try:
                ensure_legacy_archive_tables(conn)
                conn.commit()
                conn.execute("SAVEPOINT legacy_archive_migration")
                try:
                    migration = migrate_legacy_database(
                        conn,
                        self._configured_legacy_database_path(persona),
                        ensure_schema=False,
                    )
                    conn.execute("RELEASE SAVEPOINT legacy_archive_migration")
                except (OSError, sqlite3.Error) as migration_error:
                    conn.execute("ROLLBACK TO SAVEPOINT legacy_archive_migration")
                    conn.execute("RELEASE SAVEPOINT legacy_archive_migration")
                    migration = {
                        "migrated": False,
                        "reason": "error",
                        "error": str(migration_error),
                    }
                result = archive_staged_batch(conn, str(batch_id or ""))
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return {"ok": True, "summary": result, "legacy_migration": migration}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def get_import_archive_status(self, persona: str, batch_id: str) -> dict:
        """Return archive state for every conversation in a staged batch."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Staged import not found."}
            conn = _connect_sqlite(db_path)
            try:
                conversations = archive_batch_status(conn, str(batch_id or ""))
                conn.commit()
            finally:
                conn.close()
            return {"ok": True, "conversations": conversations}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def prepare_import_continuation(self, persona: str, batch_id: str) -> dict:
        """Compute a read-only archive-to-live continuation preflight."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Staged import not found."}
            landing_budget, recent_tail_exchanges = self._continuation_landing_config(persona)
            conn = _connect_sqlite(db_path)
            try:
                conn.execute("PRAGMA query_only = ON")
                preflight = continuation_preflight(
                    conn,
                    str(batch_id or ""),
                    landing_budget_tokens=landing_budget,
                    recent_tail_exchanges=recent_tail_exchanges,
                )
            finally:
                conn.close()
            preflight["persona"] = persona
            preflight["persona_running"] = self._persona_is_running(persona)
            preflight["safety"]["database_file"] = db_path.name
            preflight["safety"]["database_size"] = db_path.stat().st_size
            return {"ok": True, "preflight": preflight}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def get_import_enrichment_status(self, persona: str) -> dict:
        """Return the latest durable enrichment plan and recover stale work."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": True, "job": None, "recovered_jobs": []}
            with closing(_connect_sqlite(db_path)) as conn:
                ensure_enrichment_tables(conn)
                recovered = recover_interrupted_enrichment_jobs(conn)
                job = latest_enrichment_job(conn)
                conn.commit()
            return {"ok": True, "job": job, "recovered_jobs": recovered}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def plan_import_enrichment(self, persona: str, schedule_mode: str = "paused") -> dict:
        """Persist an exchange-safe archive plan without running any models."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Searchable history not found."}
            with closing(_connect_sqlite(db_path)) as conn:
                ensure_enrichment_tables(conn)
                recover_interrupted_enrichment_jobs(conn)
                job = plan_archive_enrichment(
                    conn,
                    schedule_mode=str(schedule_mode or "paused"),
                    chunk_token_budget=self._enrichment_chunk_budget(persona),
                )
                conn.commit()
            return {"ok": True, "job": job}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def pause_import_enrichment(self, persona: str, job_id: str) -> dict:
        """Persist a pause or cooperative pause request for enrichment."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Enrichment job not found."}
            with closing(_connect_sqlite(db_path)) as conn:
                ensure_enrichment_tables(conn)
                job = pause_enrichment_job(conn, str(job_id or ""))
                conn.commit()
            return {"ok": True, "job": job}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def resume_import_enrichment(self, persona: str, job_id: str) -> dict:
        """Queue a paused durable plan without repeating completed chunks."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Enrichment job not found."}
            with closing(_connect_sqlite(db_path)) as conn:
                ensure_enrichment_tables(conn)
                recover_interrupted_enrichment_jobs(conn)
                job = resume_enrichment_job(conn, str(job_id or ""))
                conn.commit()
            return {"ok": True, "job": job}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    # --- Archive notes (Tier 2) for the Enrichment window -------------------
    # designs/conversation_import_continuity.md, "Backend/API contract for the
    # GUI slice". Local personas read/act on their own DB. Box personas go
    # through `pulse-ctl enrichment` (live); when the box is unreachable, the
    # overview and estimate fall back to the PC backup copy, read-only, and
    # say so ("remote-last-known"). Nothing here returns archive text, notes,
    # prompts or key values.

    def _enrichment_persona(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        if not (self.personas_dir / persona).is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        return {"ok": True}

    def _local_enrichment_context(self, persona: str) -> tuple[dict, dict, Path]:
        config, env, _ = load_persona_config(self.root, persona)
        return config, env, self._persona_database_path(persona)

    def get_archive_enrichment_overview(self, persona: str) -> dict:
        """Coverage (keyword, semantic passages, archive notes) and Tier 2 status."""
        validation = self._enrichment_persona(persona)
        if not validation["ok"]:
            return validation
        try:
            remote_error = ""
            if self.remote.is_remote(persona):
                result = self.remote.enrichment(persona, "overview")
                if result.get("ok"):
                    overview = result["overview"]
                else:
                    remote_error = result.get("error") or "The box did not answer."
                    config, env, db_path = self._local_enrichment_context(persona)
                    overview = archive_enrichment_overview(
                        db_path, config, env=env, source="remote-last-known")
                overview["remote"] = True
                overview["remote_error"] = remote_error
                overview["unsynced"] = self.remote.unsynced(persona).get("files", [])
            else:
                config, env, db_path = self._local_enrichment_context(persona)
                overview = archive_enrichment_overview(db_path, config, env=env)
                overview["remote"] = False
                overview["remote_error"] = ""
                overview["unsynced"] = []
            overview["running"] = self._persona_is_running(persona)
            return {"ok": True, "overview": overview}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    @property
    def _price_cache_path(self) -> Path:
        return self.root / "gui_data" / "price_cache.json"

    def _with_pricing(self, result: dict, refresh: bool) -> dict:
        """Add the cost range. Pricing never sends archive text and never breaks a preview."""
        if result.get("ok") and result.get("preview"):
            try:
                result["preview"] = priced_estimate(
                    result["preview"], cache_path=self._price_cache_path, refresh=refresh)
            except Exception as e:  # a price problem must not hide the token estimate
                result["preview"]["pricing"] = {"status": "unavailable", "costs": {},
                                                "detail": f"Couldn't price this: {e}"}
        return result

    def refresh_archive_enrichment_prices(self) -> dict:
        """Re-check OpenRouter's public price list (sends no archive text)."""
        snapshot = openrouter_snapshot(self._price_cache_path, refresh=True)
        return {"ok": not snapshot["error"], "checked_at": snapshot["checked_at"],
                "models": len(snapshot["models"]), "error": snapshot["error"]}

    def preview_archive_enrichment(self, persona: str, draft: dict | None = None,
                                   pilot_conversations: int | None = None,
                                   refresh_prices: bool = False) -> dict:
        """Read-only estimate for draft settings: no config write, no job, no model call.

        Adds a cost range from the price snapshot (OpenRouter's public list;
        local is free; other providers say "price unavailable").
        """
        return self._with_pricing(
            self._preview_archive_enrichment(persona, draft, pilot_conversations),
            bool(refresh_prices))

    def _preview_archive_enrichment(self, persona: str, draft: dict | None,
                                    pilot_conversations: int | None) -> dict:
        validation = self._enrichment_persona(persona)
        if not validation["ok"]:
            return validation
        if draft is not None and not isinstance(draft, dict):
            return {"ok": False, "error": "Settings must be an object."}
        try:
            pilot = None if pilot_conversations is None else max(1, int(pilot_conversations))
            if self.remote.is_remote(persona):
                args = ["estimate", json.dumps(draft or {})]
                if pilot is not None:
                    args.append(str(pilot))
                result = self.remote.enrichment(persona, *args, timeout=90)
                if result.get("ok"):
                    return {"ok": True, "source": "remote-live", "preview": result["estimate"]}
                config, env, db_path = self._local_enrichment_context(persona)
                preview = archive_enrichment_estimate(
                    db_path, apply_tier2_draft(config, draft), env=env, pilot_conversations=pilot)
                return {"ok": True, "source": "remote-last-known", "preview": preview,
                        "remote_error": result.get("error") or "The box did not answer."}
            config, env, db_path = self._local_enrichment_context(persona)
            preview = archive_enrichment_estimate(
                db_path, apply_tier2_draft(config, draft), env=env, pilot_conversations=pilot)
            return {"ok": True, "source": "local-db", "preview": preview}
        except (TypeError, ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def save_archive_enrichment_settings(self, persona: str, draft: dict) -> dict:
        """Write enrichment.tier2 through ConfigEditor. Saving never starts work."""
        validation = self._enrichment_persona(persona)
        if not validation["ok"]:
            return validation
        if not isinstance(draft, dict):
            return {"ok": False, "error": "Settings must be an object."}
        try:
            result = self.config_editor.save(persona, {"enrichment_tier2": draft})
        except (FileNotFoundError, ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}
        if not result.get("changed"):
            notice = "No changes to save."
        elif self.remote.is_remote(persona):
            notice = "Saved on this PC. Sync config.yaml to the box, then restart."
        elif self._persona_is_running(persona):
            notice = "Saved. Restart to use the new settings."
        else:
            notice = "Saved. The new settings apply the next time this companion starts."
        return {**result, "notice": notice}

    def _control_tier2(self, persona: str, job_id: str, action: str) -> dict:
        validation = self._enrichment_persona(persona)
        if not validation["ok"]:
            return validation
        job_id = str(job_id or "")
        if self.remote.is_remote(persona):
            # Never the PC's backup copy: it would be overwritten on the next pull.
            result = self.remote.enrichment(persona, action, job_id)
            if not result.get("ok"):
                return {"ok": False, "error": result.get("error")
                        or "Live controls need the box connection."}
            return {"ok": True, "job": result["job"]}
        try:
            return {"ok": True,
                    "job": control_tier2(self._persona_database_path(persona), job_id, action)}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def pause_tier2_enrichment(self, persona: str, job_id: str) -> dict:
        """Pause archive notes (a running worker stops after its current note)."""
        return self._control_tier2(persona, job_id, "pause")

    def resume_tier2_enrichment(self, persona: str, job_id: str) -> dict:
        """Resume paused archive notes without repeating finished ones."""
        return self._control_tier2(persona, job_id, "resume")

    def remove_import_archive_conversation(
        self,
        persona: str,
        batch_id: str,
        conversation_id: str,
    ) -> dict:
        """Remove one archive copy while preserving the staged review rows."""
        validation = self._validate_persona_for_db_write(persona)
        if not validation["ok"]:
            return validation
        try:
            db_path = self._persona_database_path(persona)
            if not db_path.is_file():
                return {"ok": False, "error": "Staged import not found."}
            conn = _connect_sqlite(db_path)
            try:
                result = remove_archived_conversation(
                    conn,
                    str(batch_id or ""),
                    str(conversation_id or ""),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return {"ok": True, **result}
        except (ValueError, OSError, sqlite3.Error) as e:
            return {"ok": False, "error": str(e)}

    def _clean_new_persona_fields(self, fields: Any) -> dict[str, str]:
        if isinstance(fields, str):
            payload = {"display_name": fields, "user_name": "Your Name"}
        elif isinstance(fields, dict):
            payload = fields
        else:
            raise ValueError("Persona details must be an object.")

        display_name = self._clean_short_text(payload.get("display_name") or payload.get("name"), "Display name")
        user_name = self._clean_short_text(payload.get("user_name") or payload.get("user"), "Human name")
        slug = str(payload.get("slug") or "").strip().lower()
        if not slug:
            slug = self._slug_from_display_name(display_name)
        self._validate_new_persona_slug(slug)
        return {"display_name": display_name, "user_name": user_name, "slug": slug}

    def _clean_short_text(self, value: Any, label: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{label} is required.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{label} is required.")
        if "\x00" in cleaned or "\r" in cleaned or "\n" in cleaned:
            raise ValueError(f"{label} must be a single line.")
        if len(cleaned) > 120:
            raise ValueError(f"{label} is too long.")
        return cleaned

    def _slug_from_display_name(self, display_name: str) -> str:
        slug = re.sub(r"[^a-z0-9_-]+", "-", display_name.lower()).strip("-_")
        slug = re.sub(r"[-_]{2,}", "-", slug)
        return slug or "persona"

    def _validate_new_persona_slug(self, slug: str) -> None:
        if not PERSONA_SLUG_RE.match(slug):
            raise ValueError("Slug must start with a lowercase letter or number and use only lowercase letters, numbers, hyphens, or underscores.")
        if slug in RESERVED_PERSONA_NAMES:
            raise ValueError(f"Reserved persona name: {slug}")
        persona_dir = self.personas_dir / slug
        if persona_dir.exists():
            raise ValueError(f"Persona already exists: {slug}")

    def _unique_session_id(self, db: PulseDatabase, base_id: str) -> str:
        candidate = base_id
        index = 2
        while db.conn.execute("SELECT 1 FROM sessions WHERE id = ?", (candidate,)).fetchone():
            candidate = f"{base_id}_{index}"
            index += 1
        return candidate

    # Backups

    def create_backup(self, persona: str, reason: str = "manual") -> dict:
        try:
            backup = self.backups.create_backup(persona, reason=reason)
            return {"ok": True, "backup": backup}
        except (FileNotFoundError, ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}

    def list_backups(self, persona: str) -> dict:
        try:
            backups = self.backups.list_backups(persona)
            return {"ok": True, "backups": backups}
        except (FileNotFoundError, ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}

    def restore_backup(self, persona: str, backup_path: str) -> dict:
        try:
            return self.backups.restore(persona, backup_path)
        except (FileNotFoundError, ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}

    def restore_last_backup(self, persona: str) -> dict:
        try:
            backups = self.backups.list_backups(persona)
            if not backups:
                return {"ok": False, "error": "No backups available."}
            return self.backups.restore(persona, backups[0]["path"])
        except (FileNotFoundError, ValueError, OSError) as e:
            return {"ok": False, "error": str(e)}

    def restore_db_before_image(self, persona: str, stamp: str) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        if not re.fullmatch(r"\d{8}_\d{6}(?:_\d{6})?(?:_\d{2})?", str(stamp or "")):
            return {"ok": False, "error": "Invalid undo stamp."}

        backup_root = (self.root / "gui_data" / "db_backups" / persona).resolve()
        backup_dir = (backup_root / stamp).resolve()
        try:
            backup_dir.relative_to(backup_root)
        except ValueError:
            return {"ok": False, "error": "Invalid undo path."}
        if not backup_dir.is_dir():
            return {"ok": False, "error": "Undo snapshot not found."}

        files = sorted(backup_dir.glob("*.json"))
        if not files:
            return {"ok": False, "error": "Undo snapshot is empty."}

        db_path = self._persona_database_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Persona database not found."}
        mj_db_path = self._memory_journal_db_path(persona)

        restored = 0
        try:
            # Memories/journal rows may live in a shared pool DB; restore each
            # snapshot into the DB its table actually lives in.
            by_target: dict[Path, list[dict]] = {}
            for file in files:
                payload = json.loads(file.read_text(encoding="utf-8"))
                if payload.get("persona") != persona:
                    raise ValueError("Undo snapshot belongs to another persona.")
                table = str(payload.get("table") or "")
                target = mj_db_path if table in ("memories", "journal_entries") else db_path
                by_target.setdefault(target, []).append(payload)
            for target, payloads in by_target.items():
                with closing(_connect_sqlite(target)) as conn:
                    conn.row_factory = sqlite3.Row
                    with conn:
                        for payload in payloads:
                            table = str(payload.get("table") or "")
                            delete_where = self._json_restore_db_value(payload.get("delete_where"))
                            if delete_where:
                                restored += self._delete_table_rows_for_undo(conn, table, delete_where)
                            before = self._json_restore_db_value(payload.get("before"))
                            restored += self._restore_table_before_image(conn, table, before)
        except (sqlite3.Error, OSError, ValueError, json.JSONDecodeError) as e:
            return {"ok": False, "error": f"Could not restore undo snapshot: {e}"}

        return {
            "ok": True,
            "changed": True,
            "restored": restored,
            "stamp": stamp,
            "running": self._persona_is_running(persona),
        }

    # File pickers

    def pick_voice_sample(self, persona: str, current_path: str = "") -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        if not self._window:
            return {"ok": False, "error": "File dialog requires pywebview."}
        start_dir = ""
        if current_path:
            candidate = (self.root / current_path).resolve()
            if candidate.parent.is_dir():
                start_dir = str(candidate.parent)
        try:
            import webview
            result = self._window.create_file_dialog(
                webview.OPEN_DIALOG,
                directory=start_dir,
                allow_multiple=False,
                file_types=(
                    "Audio Files (*.ogg;*.wav;*.mp3;*.flac;*.opus)",
                    "All Files (*.*)",
                ),
            )
        except Exception as e:
            return {"ok": False, "error": f"File dialog failed: {e}"}
        if not result:
            return {"ok": False}
        chosen = Path(result[0])
        if not chosen.is_file():
            return {"ok": False, "error": "Selected file does not exist."}
        dest_dir = self.personas_dir / persona / "data" / "tts" / "voice_ref"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / chosen.name
        if chosen.resolve() != dest.resolve():
            shutil.copy2(chosen, dest)
        rel_path = dest.relative_to(self.root).as_posix()
        return {"ok": True, "path": rel_path}

    # Avatar + accent (header modal, self-contained — not threaded through
    # the settings editableSnapshot()/collectEditableChanges() machinery)

    AVATAR_MAX_BYTES = 8 * 1024 * 1024
    ACCENT_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

    @staticmethod
    def _image_kind(data: bytes) -> tuple[str, str] | None:
        """Detect avatar image type by magic bytes. Returns (ext, mime) or None."""
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            return ".png", "image/png"
        if data[:3] == b"\xff\xd8\xff":
            return ".jpg", "image/jpeg"
        return None

    def pick_avatar(self, persona: str, current_path: str = "") -> dict:
        """Open a file dialog for an avatar image. Returns the chosen path and a
        preview data URI — the copy into the persona dir happens in set_avatar
        (on Save), so the modal can preview before committing."""
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        if not self._window:
            return {"ok": False, "error": "File dialog requires pywebview."}
        try:
            import webview
            result = self._window.create_file_dialog(
                webview.OPEN_DIALOG,
                allow_multiple=False,
                file_types=(
                    "Images (*.png;*.jpg;*.jpeg)",
                    "All Files (*.*)",
                ),
            )
        except Exception as e:
            return {"ok": False, "error": f"File dialog failed: {e}"}
        if not result:
            return {"ok": False}
        chosen = Path(result[0])
        if not chosen.is_file():
            return {"ok": False, "error": "Selected file does not exist."}
        try:
            size = chosen.stat().st_size
        except OSError as e:
            return {"ok": False, "error": f"Could not read the image: {e}"}
        if size > self.AVATAR_MAX_BYTES:
            return {"ok": False, "error": "Image is too large (max 8 MB)."}
        try:
            data = chosen.read_bytes()
        except OSError as e:
            return {"ok": False, "error": f"Could not read the image: {e}"}
        kind = self._image_kind(data)
        if not kind:
            return {"ok": False, "error": "That file is not a PNG or JPEG image."}
        _, mime = kind
        preview = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        return {"ok": True, "path": str(chosen), "preview": preview}

    def set_avatar(self, persona: str, src_path: str) -> dict:
        """Validate and copy the chosen image into personas/{persona}/avatar.<ext>,
        removing any pre-existing avatar.* first so the ext scan can't serve a
        stale file."""
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        if not src_path:
            return {"ok": False, "error": "No image selected."}
        src = Path(src_path)
        if not src.is_file():
            return {"ok": False, "error": "Selected file no longer exists."}
        try:
            if src.stat().st_size > self.AVATAR_MAX_BYTES:
                return {"ok": False, "error": "Image is too large (max 8 MB)."}
            data = src.read_bytes()
        except OSError as e:
            return {"ok": False, "error": f"Could not read the image: {e}"}
        kind = self._image_kind(data)
        if not kind:
            return {"ok": False, "error": "That file is not a PNG or JPEG image."}
        ext, _ = kind
        base = self.personas_dir / persona
        if not base.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        try:
            self._remove_avatar_files(base)
            shutil.copy2(src, base / f"avatar{ext}")
        except OSError as e:
            return {"ok": False, "error": f"Could not save the avatar: {e}"}
        return {"ok": True}

    def clear_avatar(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        base = self.personas_dir / persona
        try:
            removed = self._remove_avatar_files(base)
        except OSError as e:
            return {"ok": False, "error": f"Could not remove the avatar: {e}"}
        return {"ok": True, "changed": removed}

    @staticmethod
    def _remove_avatar_files(base: Path) -> bool:
        removed = False
        for ext in (".png", ".jpg", ".jpeg"):
            path = base / f"avatar{ext}"
            if path.exists():
                path.unlink()
                removed = True
        return removed

    def set_accent(self, persona: str, hex_color: str) -> dict:
        """Write a top-level `accent: "#rrggbb"` into the persona's config.yaml."""
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        if not isinstance(hex_color, str) or not self.ACCENT_RE.match(hex_color.strip()):
            return {"ok": False, "error": "Accent must be a #rrggbb hex color."}
        hex_color = hex_color.strip().lower()
        base = self.personas_dir / persona
        if not base.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        config_path = base / "config.yaml"
        try:
            original = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
            updated = _set_top_level_field(original, "accent", hex_color)
            if updated == original:
                return {"ok": True, "changed": False, "accent": hex_color}
            self.config_editor._atomic_write(config_path, updated)
        except (OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not save the accent color: {e}"}
        return {"ok": True, "changed": True, "accent": hex_color}

    def pick_folder(self, current_path: str = "") -> dict:
        if not self._window:
            return {"ok": False, "error": "Folder dialog requires pywebview."}
        start_dir = ""
        if current_path:
            candidate = Path(current_path)
            if candidate.is_dir():
                start_dir = str(candidate)
            elif candidate.parent.is_dir():
                start_dir = str(candidate.parent)
        try:
            import webview
            result = self._window.create_file_dialog(
                webview.FOLDER_DIALOG,
                directory=start_dir,
            )
        except Exception as e:
            return {"ok": False, "error": f"Folder dialog failed: {e}"}
        if not result:
            return {"ok": False}
        chosen = result[0] if isinstance(result, (list, tuple)) else result
        return {"ok": True, "path": str(chosen)}

    def _relative_model_file(self, models_dir: str, chosen_path: str) -> str:
        if not models_dir:
            raise ValueError("Set Models Dir before choosing a model file.")
        models_path = Path(models_dir).expanduser().resolve()
        if not models_path.is_dir():
            raise ValueError("Models Dir does not exist.")

        chosen = Path(chosen_path).expanduser().resolve()
        if not chosen.is_file():
            raise ValueError("Selected file does not exist.")
        if chosen.suffix.lower() != ".gguf":
            raise ValueError("Choose a .gguf model file.")
        try:
            rel_path = chosen.relative_to(models_path)
        except ValueError as e:
            raise ValueError("Choose a .gguf file inside Models Dir.") from e
        return rel_path.as_posix()

    def pick_model_file(self, models_dir: str = "", current_file: str = "") -> dict:
        if not self._window:
            return {"ok": False, "error": "File dialog requires pywebview."}
        if not models_dir:
            return {"ok": False, "error": "Set Models Dir before choosing a model file."}

        models_path = Path(models_dir).expanduser()
        if not models_path.is_dir():
            return {"ok": False, "error": "Models Dir does not exist."}

        start_dir = str(models_path)
        if current_file:
            candidate = models_path / current_file
            if candidate.parent.is_dir():
                start_dir = str(candidate.parent)
        try:
            import webview
            result = self._window.create_file_dialog(
                webview.OPEN_DIALOG,
                directory=start_dir,
                allow_multiple=False,
                file_types=(
                    "GGUF Models (*.gguf)",
                    "All Files (*.*)",
                ),
            )
        except Exception as e:
            return {"ok": False, "error": f"File dialog failed: {e}"}
        if not result:
            return {"ok": False}
        chosen = result[0] if isinstance(result, (list, tuple)) else result
        try:
            return {"ok": True, "path": self._relative_model_file(models_dir, str(chosen))}
        except ValueError as e:
            return {"ok": False, "error": str(e)}

    def pick_openrouter_export(self, current_path: str = "") -> dict:
        if not self._window:
            return {"ok": False, "error": "File dialog requires pywebview."}
        start_dir = str(self.root)
        if current_path:
            candidate = Path(current_path).expanduser()
            if not candidate.is_absolute():
                candidate = self.root / candidate
            if candidate.is_file():
                start_dir = str(candidate.parent)
            elif candidate.parent.is_dir():
                start_dir = str(candidate.parent)
        try:
            import webview
            result = self._window.create_file_dialog(
                webview.OPEN_DIALOG,
                directory=start_dir,
                allow_multiple=False,
                file_types=(
                    "OpenRouter JSON (*.json)",
                    "All Files (*.*)",
                ),
            )
        except Exception as e:
            return {"ok": False, "error": f"File dialog failed: {e}"}
        if not result:
            return {"ok": False}
        chosen = Path(result[0] if isinstance(result, (list, tuple)) else result)
        if not chosen.is_file():
            return {"ok": False, "error": "Selected file does not exist."}
        try:
            return {"ok": True, "path": chosen.resolve().relative_to(self.root).as_posix()}
        except ValueError:
            return {"ok": True, "path": str(chosen)}

    def pick_conversation_export(self, current_path: str = "") -> dict:
        if not self._window:
            return {"ok": False, "error": "File dialog requires pywebview."}
        start_dir = str(self.root)
        if current_path:
            candidate = Path(current_path).expanduser()
            if not candidate.is_absolute():
                candidate = self.root / candidate
            if candidate.is_file():
                start_dir = str(candidate.parent)
            elif candidate.parent.is_dir():
                start_dir = str(candidate.parent)
        try:
            import webview
            result = self._window.create_file_dialog(
                webview.OPEN_DIALOG,
                directory=start_dir,
                allow_multiple=False,
                file_types=(
                    "Conversation exports (*.json;*.md;*.markdown)",
                    "JSON exports (*.json)",
                    "Markdown exports (*.md;*.markdown)",
                    "All Files (*.*)",
                ),
            )
        except Exception as e:
            return {"ok": False, "error": f"File dialog failed: {e}"}
        if not result:
            return {"ok": False}
        chosen = Path(result[0] if isinstance(result, (list, tuple)) else result)
        if not chosen.is_file():
            return {"ok": False, "error": "Selected file does not exist."}
        return {"ok": True, "path": self._display_import_path(chosen)}

    def _resolve_import_file(self, path: str, label: str) -> Path:
        raw = str(path or "").strip()
        if not raw:
            raise ValueError(f"{label} is required.")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = (self.root / candidate).resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"{label} not found.")
        return candidate

    def _display_import_path(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def _preview_id(self, path: Path) -> str:
        stat = path.stat()
        digest = hashlib.sha256(
            f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}".encode("utf-8")
        ).hexdigest()
        return digest[:16]

    # Secrets/status/logs

    def _merged_config_for(self, persona: str) -> dict:
        config = _load_yaml(self.base_config_path)
        if persona and persona != "__base__":
            config = deep_merge(config, _load_yaml(self.personas_dir / persona / "config.yaml"))
        return config

    def _secret_keys_for(self, persona: str, config: dict | None = None) -> list[str]:
        config = config or self._merged_config_for(persona)
        provider = config.get("provider", {})
        provider_type = provider.get("type", "local")
        api_key_env = provider.get("api_key_env", "") or PROVIDER_KEY_MAP.get(provider_type, "")
        keys = list(PROVIDER_KEY_MAP.values())
        if provider_type != "local" and api_key_env:
            keys.append(api_key_env)
        keys.append("TELEGRAM_BOT_TOKEN")
        unique = []
        for key in keys:
            if key and key not in unique:
                unique.append(key)
        return unique

    def get_key_status(self, persona: str) -> dict:
        config = self._merged_config_for(persona)

        root_env = _parse_env(self.root / ".env")
        persona_env = _parse_env(self.personas_dir / persona / ".env") if persona and persona != "__base__" else {}
        env = {**root_env, **persona_env}

        provider = config.get("provider", {})
        provider_type = provider.get("type", "local")
        api_key_env = provider.get("api_key_env", "")
        expected_api_key_env = PROVIDER_KEY_MAP.get(provider_type, "")
        effective_api_key_env = api_key_env or expected_api_key_env
        provider_key_status = {
            key: bool(env.get(value))
            for key, value in PROVIDER_KEY_MAP.items()
        }
        provider_key_sources = {
            key: (
                "persona" if persona_env.get(value)
                else "inherited" if root_env.get(value)
                else "missing"
            )
            for key, value in PROVIDER_KEY_MAP.items()
        }
        channels = config.get("channels", {})
        telegram = channels.get("telegram", {})
        telegram_enabled = telegram.get("enabled", True) if isinstance(telegram, dict) else bool(telegram)
        telegram_key = "TELEGRAM_BOT_TOKEN"
        return {
            "provider_type": provider_type,
            "api_key_env": api_key_env,
            "expected_api_key_env": expected_api_key_env,
            "api_key_set": bool(effective_api_key_env and env.get(effective_api_key_env)),
            "api_key_source": (
                "persona" if effective_api_key_env and persona_env.get(effective_api_key_env)
                else "inherited" if effective_api_key_env and root_env.get(effective_api_key_env)
                else "missing"
            ),
            "provider_key_status": provider_key_status,
            "provider_key_sources": provider_key_sources,
            "telegram_key": telegram_key,
            "telegram_set": bool(env.get(telegram_key)),
            "telegram_source": (
                "persona" if persona_env.get(telegram_key)
                else "inherited" if root_env.get(telegram_key)
                else "missing"
            ),
            "telegram_enabled": telegram_enabled,
        }

    def get_secrets(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}

        config = self._merged_config_for(persona)
        root_env = _parse_env(self.root / ".env")
        persona_env = _parse_env(persona_dir / ".env")
        provider = config.get("provider", {})
        provider_type = provider.get("type", "local")
        api_key_env = provider.get("api_key_env", "")

        secrets = []
        for key_name in self._secret_keys_for(persona, config):
            if not SECRET_KEY_RE.match(key_name):
                continue
            persona_value = persona_env.get(key_name, "")
            root_value = root_env.get(key_name, "")
            if persona_value:
                source = "persona"
                masked = _mask_secret(persona_value)
            elif root_value:
                source = "inherited"
                masked = _mask_secret(root_value)
            else:
                source = "missing"
                masked = ""
            secrets.append({
                "key": key_name,
                "label": _secret_label(key_name),
                "masked": masked,
                "source": source,
            })

        return {
            "ok": True,
            "provider_type": provider_type,
            "api_key_env": api_key_env,
            "secrets": secrets,
        }

    def reveal_secret(self, persona: str, key_name: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if key_name not in self._secret_keys_for(persona):
            return {"ok": False, "error": "Secret key is not editable for this persona."}
        if not SECRET_KEY_RE.match(key_name):
            return {"ok": False, "error": "Invalid secret key name."}

        root_env = _parse_env(self.root / ".env")
        persona_env = _parse_env(persona_dir / ".env")
        value = persona_env.get(key_name, "") or root_env.get(key_name, "")
        return {"ok": True, "key": key_name, "value": value}

    def save_secrets(self, persona: str, updates: dict) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Cannot edit base secrets from the GUI."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if not isinstance(updates, dict):
            return {"ok": False, "error": "Invalid secret update payload."}

        allowed = set(self._secret_keys_for(persona))
        clean_updates: dict[str, str | None] = {}
        for key, value in updates.items():
            key_name = str(key)
            if key_name not in allowed or not SECRET_KEY_RE.match(key_name):
                return {"ok": False, "error": f"Secret key is not editable: {key_name}"}
            if value is None:
                clean_updates[key_name] = None
                continue
            if not isinstance(value, str):
                return {"ok": False, "error": f"Invalid value for {key_name}."}
            cleaned = value.strip()
            if "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
                return {"ok": False, "error": f"Invalid value for {key_name}."}
            if len(cleaned) > 10000:
                return {"ok": False, "error": f"Secret value is too long: {key_name}."}
            clean_updates[key_name] = cleaned or None

        if not clean_updates:
            return {"ok": True, "changed": False}

        self.backups.create_backup(persona, reason="pre-secret-edit")
        env_path = persona_dir / ".env"
        before = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
        _write_env_preserving(env_path, clean_updates)
        after = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
        return {"ok": True, "changed": before != after}

    def test_mcp_server(self, server: dict) -> dict:
        """Dry-run connect to one MCP server entry and list its tools.

        Touches no persona state — spawns/contacts the server, lists tools,
        and disconnects. Lets the user validate an entry before saving and
        restarting the persona.
        """
        try:
            cleaned = self.config_editor._clean_mcp_servers([server or {}])
        except ValueError as e:
            return {"ok": False, "error": str(e)}

        try:
            from skills.mcp import MCP_AVAILABLE, _McpRuntime, _McpServer
        except Exception as e:
            return {"ok": False, "error": f"MCP support unavailable: {e}"}
        if not MCP_AVAILABLE:
            return {"ok": False, "error": "The 'mcp' package is not installed (pip install mcp)."}

        entry = cleaned[0]
        runtime = _McpRuntime()
        mcp_server = _McpServer(entry["name"], entry)
        try:
            runtime.call(mcp_server.connect(), 25)
            tools = [
                {
                    "name": tool.name,
                    "description": (tool.description or "").strip().split("\n")[0][:160],
                }
                for tool in mcp_server.tools
            ]
            return {"ok": True, "server": entry["name"], "tool_count": len(tools), "tools": tools}
        except Exception as e:
            reason = str(e) or type(e).__name__
            return {"ok": False, "error": f"Could not connect: {reason}"}
        finally:
            try:
                runtime.call(mcp_server.close(), 10)
            except Exception:
                pass
            runtime.stop()

    def get_status(self, persona: str | None = None) -> dict:
        self._cleanup_processes()
        if persona is None:
            return {name: self.get_status(name) for name in self._persona_names()}

        if self.remote.is_remote(persona):
            return self.remote.status(persona)
        status = self._read_status_file(persona)
        proc = self.processes.get(persona)
        if proc:
            file_phase = status.get("phase", "")
            engine_alive = file_phase in ("starting", "running")
            status.update({
                "running": True,
                "stale": False,
                "persona": persona,
                "pid": proc.pid,
                "phase": file_phase if engine_alive else "starting",
                "started_at": proc.started_at,
                "source": "gui-process-registry",
            })
        else:
            status.setdefault("running", False)
            status.setdefault("persona", persona)
            status.setdefault("phase", "stopped")
            status.setdefault("source", "status-file" if status.get("updated_at") else "none")
        return status

    def get_log_tail(self, persona: str, lines: int = 80) -> str:
        if not persona or persona == "__base__":
            return ""
        if self.remote.is_remote(persona):
            return self.remote.log(persona, lines)
        path = self.root / "logs" / f"{persona}.log"
        if not path.exists():
            return f"No log file yet: {_safe_rel(path, self.root)}"
        data = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(data[-max(1, min(lines, 500)):])

    def get_lantern(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}

        config = self._merged_config_for(persona)
        self._apply_persona_defaults(config, persona)
        db_path = Path(config.get("paths", {}).get("database") or (persona_dir / "data" / f"{persona}.db"))
        if not db_path.is_absolute():
            db_path = (self.root / db_path).resolve()

        row = self._read_lantern_row(db_path, persona)
        if not row:
            return {
                "ok": True,
                "exists": False,
                "persona": persona,
                "db_path": _safe_rel(db_path, self.root),
            }

        age_hours = self._hours_since(row.get("updated_at", ""))
        stale = age_hours is None or age_hours > LANTERN_STALE_HOURS
        expired = age_hours is None or age_hours > LANTERN_EXPIRED_HOURS
        state = "expired" if expired else "stale" if stale else "current"
        fields = {
            key: row.get(key) or ""
            for key in ("mode", "mood", "focus", "note", "open_thread")
        }
        return {
            "ok": True,
            "exists": True,
            "persona": persona,
            "resident_id": row.get("resident_id") or persona,
            "state": state,
            "stale": stale,
            "expired": expired,
            "updated_at": row.get("updated_at", ""),
            "updated_at_display": self._format_timestamp(row.get("updated_at", "")),
            "age_label": self._age_label(age_hours),
            "age_hours": age_hours,
            "fields": fields,
            "empty": not any(fields.values()),
            "db_path": _safe_rel(db_path, self.root),
        }

    def set_lantern(self, persona: str, fields: dict) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        try:
            cleaned = self._clean_lantern_fields(fields or {})
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        if not any(cleaned.values()):
            return {"ok": False, "error": "Lantern needs at least one field. Use Dim/Clear to leave a resting note."}

        db_path = self._persona_database_path(persona)
        before = self._read_lantern_row(db_path, persona)
        if self._lantern_fields_match(before, cleaned):
            return {
                "ok": True,
                "changed": False,
                "lantern": self.get_lantern(persona),
                "running": self._persona_is_running(persona),
            }
        updated_at = datetime.now(timezone.utc).isoformat()
        try:
            self._write_db_before_image(persona, "lantern-update", "resident_lanterns", before)
            self._upsert_lantern(db_path, persona, cleaned, updated_at)
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not update lantern: {e}"}

        return {
            "ok": True,
            "changed": True,
            "lantern": self.get_lantern(persona),
            "running": self._persona_is_running(persona),
        }

    def dim_lantern(self, persona: str, note: str | None = None) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        try:
            cleaned_note = self._clean_lantern_text(note or "Lantern dimmed; no active state set.", "note")
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        fields = {
            "mode": "",
            "mood": "",
            "focus": "",
            "note": cleaned_note,
            "open_thread": "",
        }
        db_path = self._persona_database_path(persona)
        before = self._read_lantern_row(db_path, persona)
        if self._lantern_fields_match(before, fields):
            return {
                "ok": True,
                "changed": False,
                "lantern": self.get_lantern(persona),
                "running": self._persona_is_running(persona),
            }
        updated_at = datetime.now(timezone.utc).isoformat()
        try:
            self._write_db_before_image(persona, "lantern-dim", "resident_lanterns", before)
            self._upsert_lantern(db_path, persona, fields, updated_at)
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not dim lantern: {e}"}

        return {
            "ok": True,
            "changed": True,
            "lantern": self.get_lantern(persona),
            "running": self._persona_is_running(persona),
        }

    def get_garden_summary(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}

        db_path = self._persona_database_path(persona)
        if not db_path.exists():
            return self._empty_garden_summary(persona, db_path)

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                if not self._table_columns(conn, "garden_plants"):
                    return self._empty_garden_summary(persona, db_path)
                has_memories = bool(self._table_columns(conn, "memories"))
                rows = conn.execute(
                    """
                    SELECT g.*, m.text AS memory_text
                    FROM garden_plants g
                    LEFT JOIN memories m ON m.id = g.memory_id
                    ORDER BY g.y ASC, g.x ASC
                    """
                    if has_memories else
                    "SELECT g.*, NULL AS memory_text FROM garden_plants g ORDER BY g.y ASC, g.x ASC"
                ).fetchall()
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read garden: {e}"}

        plants = [self._format_garden_plant(dict(row)) for row in rows]
        plant_map = {(plant["x"], plant["y"]): plant for plant in plants}
        grid = [
            [
                plant_map.get((x, y)) or {
                    "x": x,
                    "y": y,
                    "emoji": GARDEN_EMPTY,
                    "empty": True,
                    "tooltip": f"Empty plot ({x}, {y})",
                }
                for x in range(GARDEN_WIDTH)
            ]
            for y in range(GARDEN_HEIGHT)
        ]
        wilted = sum(1 for plant in plants if plant["stage"] == "Wilted")
        needs_water = sum(1 for plant in plants if plant["can_water"])
        return {
            "ok": True,
            "persona": persona,
            "width": GARDEN_WIDTH,
            "height": GARDEN_HEIGHT,
            "plant_count": len(plants),
            "wilted_count": wilted,
            "needs_water_count": needs_water,
            "plants": plants,
            "grid": grid,
            "db_path": _safe_rel(db_path, self.root),
        }

    def get_paint_gallery(self, persona: str, limit: int = 12) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}

        paintings_dir = self._paintings_dir(persona)
        index_path = paintings_dir / "paintings.json"
        if not index_path.exists():
            return self._empty_paint_gallery(persona, paintings_dir)

        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            return {"ok": False, "error": f"Could not read paintings index: {e}"}
        if not isinstance(index, list):
            return {"ok": False, "error": "Paintings index is not a list."}

        limit = max(1, min(int(limit or 12), 24))
        items = [
            self._format_painting_entry(persona, paintings_dir, entry)
            for entry in index[:limit]
            if isinstance(entry, dict)
        ]
        return {
            "ok": True,
            "persona": persona,
            "total": len(index),
            "items": items,
            "paintings_dir": _safe_rel(paintings_dir, self.root),
        }

    def get_web_search_status(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}

        ddgs_available = importlib.util.find_spec("ddgs") is not None
        requests_available = importlib.util.find_spec("requests") is not None
        return {
            "ok": True,
            "persona": persona,
            "ddgs_available": ddgs_available,
            "requests_available": requests_available,
            "tools": [
                {
                    "name": "web_search",
                    "label": "Web search",
                    "status": "ready" if ddgs_available else "missing ddgs",
                    "description": "Searches DuckDuckGo for current web results.",
                },
                {
                    "name": "image_search",
                    "label": "Image search",
                    "status": "ready" if ddgs_available else "missing ddgs",
                    "description": "Finds image results and queues them for Telegram.",
                },
                {
                    "name": "fetch_url",
                    "label": "Fetch URL",
                    "status": "ready" if requests_available else "missing requests",
                    "description": "Reads a page through Jina Reader with injection filtering.",
                },
            ],
        }

    def get_sticker_summary(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}

        db_path = self.root / "stickers" / "stickers.db"
        if not db_path.exists():
            return {
                "ok": True,
                "persona": persona,
                "ready": False,
                "count": 0,
                "with_embeddings": 0,
                "packs": [],
                "db_path": _safe_rel(db_path, self.root),
            }

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                columns = self._table_columns(conn, "stickers")
                if not columns:
                    return {"ok": False, "error": "Sticker database has no stickers table."}
                count = conn.execute("SELECT COUNT(*) FROM stickers").fetchone()[0]
                with_embeddings = (
                    conn.execute("SELECT COUNT(*) FROM stickers WHERE embedding IS NOT NULL").fetchone()[0]
                    if "embedding" in columns else 0
                )
                packs = []
                pack_columns = self._table_columns(conn, "packs")
                if "pack_id" in columns and pack_columns:
                    label_expr = "COALESCE(p.title, p.name)"
                    packs = [
                        row[0] for row in conn.execute(
                            f"""
                            SELECT DISTINCT {label_expr} AS label
                            FROM stickers s
                            JOIN packs p ON p.id = s.pack_id
                            WHERE s.pack_id IS NOT NULL
                            ORDER BY label
                            LIMIT 8
                            """
                        ).fetchall()
                    ]
                elif "pack_id" in columns:
                    packs = [
                        str(row[0]) for row in conn.execute(
                            "SELECT DISTINCT pack_id FROM stickers WHERE pack_id IS NOT NULL ORDER BY pack_id LIMIT 8"
                        ).fetchall()
                    ]
        except sqlite3.Error as e:
            return {"ok": False, "error": f"Could not read sticker database: {e}"}

        return {
            "ok": True,
            "persona": persona,
            "ready": count > 0,
            "count": count,
            "with_embeddings": with_embeddings,
            "packs": packs,
            "db_path": _safe_rel(db_path, self.root),
        }

    def get_tasks_summary(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}

        db_path = self._persona_database_path(persona)
        pending = completed = 0
        recent: list[dict] = []

        if db_path.exists():
            try:
                with closing(_connect_sqlite(db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    if self._table_columns(conn, "tasks"):
                        pending = conn.execute(
                            "SELECT COUNT(*) FROM tasks WHERE completed = 0"
                        ).fetchone()[0]
                        completed = conn.execute(
                            "SELECT COUNT(*) FROM tasks WHERE completed = 1"
                        ).fetchone()[0]
                        recent = [
                            self._format_task_summary(row)
                            for row in conn.execute(
                                """
                                SELECT id, description, list, completed, created_at
                                FROM tasks
                                WHERE completed = 0
                                ORDER BY id DESC
                                LIMIT 5
                                """
                            ).fetchall()
                        ]
            except sqlite3.Error as e:
                return {"ok": False, "error": f"Could not read tasks: {e}"}

        return {
            "ok": True,
            "persona": persona,
            "pending": pending,
            "completed": completed,
            "recent": recent,
            "db_path": _safe_rel(db_path, self.root),
        }

    def list_reminders(self, persona: str, include_completed: bool = False) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid

        try:
            scheduler, db = self._schedule_manager_for(persona)
            try:
                entries = scheduler.list_all() if include_completed else scheduler.list_active()
                items = [self._format_schedule_entry(entry) for entry in entries]
                items.sort(
                    key=lambda item: (
                        item["completed"],
                        not item["enabled"],
                        item["schedule_type"] != "recurring",
                        item.get("created_at") or "",
                    ),
                    reverse=False,
                )
            finally:
                db.close()
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not read reminders: {e}"}

        active = [item for item in items if item["enabled"] and not item["completed"]]
        completed = [item for item in items if item["completed"]]
        return {
            "ok": True,
            "persona": persona,
            "items": items,
            "active_count": len(active),
            "completed_count": len(completed),
            "running": self._persona_is_running(persona),
        }

    def add_reminder(self, persona: str, fields: dict) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid

        try:
            cleaned = self._clean_schedule_insert(fields or {})
            scheduler, db = self._schedule_manager_for(persona)
            try:
                entry = scheduler.add(
                    task=cleaned["task"],
                    created_by="gui",
                    origin="user",
                    when=cleaned["when"],
                    priority=cleaned["priority"],
                )
            finally:
                db.close()
            was_deduped = bool(entry.pop("_was_deduped", False))
            stamp = ""
            if not was_deduped:
                stamp = self._write_db_before_image(
                    persona,
                    "reminder-add",
                    "schedules",
                    None,
                    delete_where={"id": entry["id"]},
                )
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not add reminder: {e}"}

        return {
            "ok": True,
            "changed": not was_deduped,
            "deduped": was_deduped,
            "item": self._format_schedule_entry(entry),
            "undo_stamp": stamp,
            "running": self._persona_is_running(persona),
        }

    def delete_reminder(self, persona: str, reminder_id: str) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid

        reminder_id = str(reminder_id or "").strip()
        if not reminder_id:
            return {"ok": False, "error": "Reminder ID is required."}

        db_path = self._persona_database_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Reminder database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute("SELECT * FROM schedules WHERE id = ?", (reminder_id,)).fetchone()
                if not row:
                    return {"ok": False, "error": f"Reminder {reminder_id} not found."}
                before = dict(row)
                stamp = self._write_db_before_image(persona, "reminder-delete", "schedules", before)
            scheduler, db = self._schedule_manager_for(persona)
            try:
                removed = scheduler.remove(reminder_id)
                if not removed:
                    return {"ok": False, "error": f"Reminder {reminder_id} not found."}
            finally:
                db.close()
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not delete reminder: {e}"}

        return {
            "ok": True,
            "changed": True,
            "reminder_id": reminder_id,
            "undo_stamp": stamp,
            "running": self._persona_is_running(persona),
        }

    def save_reminders(self, persona: str, reminders: list[dict],
                       deleted_ids: list[str] | None = None) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        if not isinstance(reminders, list):
            return {"ok": False, "error": "Reminders must be a list."}
        if deleted_ids is not None and not isinstance(deleted_ids, list):
            return {"ok": False, "error": "Deleted reminder IDs must be a list."}

        db_path = self._persona_database_path(persona)
        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            db = PulseDatabase(db_path)
            db.close()
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                # Scheduled tasks can update last_run while this window is open.
                # Hold the write reservation from the read through the replacement
                # so the GUI cannot overwrite a scheduler change mid-save.
                conn.execute("BEGIN IMMEDIATE")
                before_rows = [
                    dict(row)
                    for row in conn.execute("SELECT * FROM schedules ORDER BY id").fetchall()
                ]
                current = {
                    str(row["id"]): row
                    for row in before_rows
                    if row.get("id") is not None
                }
                cleaned = self._clean_schedule_snapshot(
                    reminders,
                    before_rows,
                    current,
                    deleted_ids=deleted_ids,
                )
                if self._schedule_snapshots_equal(before_rows, cleaned):
                    conn.rollback()
                    changed = False
                    stamp = ""
                else:
                    stamp = self._write_db_before_image(
                        persona,
                        "reminders-save",
                        "schedules",
                        before_rows,
                        delete_where={"__all__": True},
                    )
                    conn.execute("DELETE FROM schedules")
                    for reminder in cleaned:
                        self._insert_schedule_row(conn, reminder)
                    conn.commit()
                    changed = True
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not save reminders: {e}"}

        listed = self.list_reminders(persona, True)
        return {
            "ok": True,
            "changed": changed,
            "undo_stamp": stamp,
            "items": listed.get("items", []),
            "running": self._persona_is_running(persona),
        }

    def list_tasks(self, persona: str, include_completed: bool = True) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid

        db_path = self._persona_database_path(persona)
        tasks: list[dict] = []

        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                self._ensure_tasks_table(conn)
                where = "" if include_completed else "WHERE completed = 0"
                rows = conn.execute(
                    f"""
                    SELECT id, description, list, completed, created_at, completed_at
                    FROM tasks
                    {where}
                    ORDER BY completed ASC, id DESC
                    """
                ).fetchall()
                tasks = [self._format_task(row) for row in rows]
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read tasks: {e}"}

        return {
            "ok": True,
            "persona": persona,
            "tasks": tasks,
            "db_path": _safe_rel(db_path, self.root),
        }

    def add_task(self, persona: str, fields: dict) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid

        db_path = self._persona_database_path(persona)
        try:
            cleaned = self._clean_task_insert(fields or {})
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(_connect_sqlite(db_path)) as conn:
                self._ensure_tasks_table(conn)
                with conn:
                    cur = conn.execute(
                        "INSERT INTO tasks (description, list) VALUES (?, ?)",
                        (cleaned["description"], cleaned["list"]),
                    )
                    task_id = int(cur.lastrowid)
                stamp = self._write_db_before_image(
                    persona,
                    "task-add",
                    "tasks",
                    None,
                    delete_where={"id": task_id},
                )
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not add task: {e}"}

        return {
            "ok": True,
            "changed": True,
            "task_id": task_id,
            "undo_stamp": stamp,
            "running": self._persona_is_running(persona),
        }

    def update_task(self, persona: str, task_id: int, changes: dict) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        try:
            task_id = int(task_id)
        except (TypeError, ValueError):
            return {"ok": False, "error": "Invalid task ID."}

        db_path = self._persona_database_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Task database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                self._ensure_tasks_table(conn)
                row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
                if not row:
                    return {"ok": False, "error": f"Task #{task_id} not found."}
                before = dict(row)
                cleaned = self._clean_task_update(changes or {}, before)
                if not cleaned:
                    task_result = self.get_task(persona, task_id)
                    return {"ok": True, "changed": False, "task": task_result.get("task")}

                stamp = self._write_db_before_image(persona, "task-update", "tasks", before)
                assignments = [f"{key} = ?" for key in cleaned]
                values = list(cleaned.values())
                values.append(task_id)
                with conn:
                    conn.execute(
                        f"UPDATE tasks SET {', '.join(assignments)} WHERE id = ?",
                        values,
                    )
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not update task: {e}"}

        return {
            "ok": True,
            "changed": True,
            "undo_stamp": stamp,
            "task": self.get_task(persona, task_id).get("task"),
            "running": self._persona_is_running(persona),
        }

    def delete_task(self, persona: str, task_id: int) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        try:
            task_id = int(task_id)
        except (TypeError, ValueError):
            return {"ok": False, "error": "Invalid task ID."}

        db_path = self._persona_database_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Task database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                self._ensure_tasks_table(conn)
                row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
                if not row:
                    return {"ok": False, "error": f"Task #{task_id} not found."}
                before = dict(row)
                stamp = self._write_db_before_image(persona, "task-delete", "tasks", before)
                with conn:
                    conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not delete task: {e}"}

        return {
            "ok": True,
            "changed": True,
            "task_id": task_id,
            "undo_stamp": stamp,
            "running": self._persona_is_running(persona),
        }

    def save_tasks(self, persona: str, tasks: list[dict]) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        if not isinstance(tasks, list):
            return {"ok": False, "error": "Tasks must be a list."}

        db_path = self._persona_database_path(persona)
        try:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                self._ensure_tasks_table(conn)
                before_rows = [
                    dict(row)
                    for row in conn.execute(
                        "SELECT * FROM tasks ORDER BY id"
                    ).fetchall()
                ]
                current = {int(row["id"]): row for row in before_rows if row.get("id") is not None}
                cleaned = self._clean_task_snapshot(tasks, current)
                if self._task_snapshots_equal(before_rows, cleaned):
                    return {"ok": True, "changed": False, "tasks": self.list_tasks(persona).get("tasks", [])}

                stamp = self._write_db_before_image(
                    persona,
                    "tasks-save",
                    "tasks",
                    before_rows,
                    delete_where={"__all__": True},
                )
                with conn:
                    conn.execute("DELETE FROM tasks")
                    for task in cleaned:
                        columns = ["description", "list", "completed", "created_at", "completed_at"]
                        values = [
                            task["description"],
                            task["list"],
                            task["completed"],
                            task["created_at"],
                            task["completed_at"],
                        ]
                        if task.get("id") is not None:
                            columns.insert(0, "id")
                            values.insert(0, task["id"])
                        placeholders = ", ".join("?" for _ in columns)
                        names = ", ".join(columns)
                        conn.execute(
                            f"INSERT INTO tasks ({names}) VALUES ({placeholders})",
                            values,
                        )
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not save tasks: {e}"}

        listed = self.list_tasks(persona)
        return {
            "ok": True,
            "changed": True,
            "undo_stamp": stamp,
            "tasks": listed.get("tasks", []),
            "running": self._persona_is_running(persona),
        }

    def get_task(self, persona: str, task_id: int) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        try:
            task_id = int(task_id)
        except (TypeError, ValueError):
            return {"ok": False, "error": "Invalid task ID."}

        db_path = self._persona_database_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Task database not found."}
        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                self._ensure_tasks_table(conn)
                row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
                if not row:
                    return {"ok": False, "error": f"Task #{task_id} not found."}
                return {"ok": True, "task": self._format_task(row)}
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read task: {e}"}

    def list_memories(self, persona: str, view: str = "active",
                      kind: str = "fact", page: int = 1,
                      page_size: int = 25, scope: str = "all") -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if view not in ("active", "archived"):
            return {"ok": False, "error": "Memory view must be active or archived."}
        if isinstance(kind, int):
            page_size = page
            page = kind
            kind = "fact"
        if kind not in ("all", "fact", "journal", "session_log"):
            return {"ok": False, "error": "Memory type must be all, fact, journal, or session_log."}
        if scope not in ("all", "personal"):
            return {"ok": False, "error": "Memory owner scope must be all or personal."}

        db_path = self._memory_journal_db_path(persona)
        page = max(1, int(page or 1))
        page_size = max(5, min(int(page_size or 25), 100))
        if not db_path.exists():
            return self._empty_memory_page(persona, view, kind, page, page_size, db_path, scope)

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                columns = self._table_columns(conn, "memories")
                if not columns:
                    return self._empty_memory_page(persona, view, kind, page, page_size, db_path, scope)

                select_sql = self._memory_select_sql(columns)
                resident_id = normalize_resident_id(persona) if scope == "personal" else None
                where, where_params = self._memory_view_where(view, kind, columns, resident_id)
                total = conn.execute(
                    f"SELECT COUNT(*) FROM memories {where}", where_params
                ).fetchone()[0]
                offset = (page - 1) * page_size
                rows = conn.execute(
                    f"SELECT {select_sql} FROM memories {where} "
                    "ORDER BY date DESC, id DESC LIMIT ? OFFSET ?",
                    (*where_params, page_size, offset),
                ).fetchall()
                all_rows = conn.execute(
                    f"SELECT {select_sql} FROM memories ORDER BY date DESC, id DESC"
                ).fetchall()
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read memories: {e}"}

        history = self._memory_history_index([dict(row) for row in all_rows])
        items = [self._format_memory_item(dict(row), history) for row in rows]
        return {
            "ok": True,
            "persona": persona,
            "view": view,
            "kind": kind,
            "scope": scope,
            "page": page,
            "page_size": page_size,
            "total": total,
            "has_more": offset + len(items) < total,
            "items": items,
            "db_path": _safe_rel(db_path, self.root),
            "shared": self._memory_journal_db_is_shared(persona),
        }

    def get_memory_detail(self, persona: str, memory_id: int) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        try:
            memory_id = int(memory_id)
        except (TypeError, ValueError):
            return {"ok": False, "error": "Invalid memory ID."}

        db_path = self._memory_journal_db_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Memory database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                columns = self._table_columns(conn, "memories")
                if not columns:
                    return {"ok": False, "error": "Memory table not found."}
                select_sql = self._memory_select_sql(columns)
                rows = [
                    dict(row)
                    for row in conn.execute(
                        f"SELECT {select_sql} FROM memories ORDER BY date DESC, id DESC"
                    ).fetchall()
                ]
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read memory: {e}"}

        by_id = {row["id"]: row for row in rows}
        if memory_id not in by_id:
            return {"ok": False, "error": f"Memory #{memory_id} not found."}

        superseded_by = {
            row["supersedes"]: row["id"]
            for row in rows
            if row.get("supersedes")
        }
        current_id = memory_id
        seen = set()
        while superseded_by.get(current_id) and current_id not in seen:
            seen.add(current_id)
            current_id = superseded_by[current_id]

        chain = []
        cursor = current_id
        seen.clear()
        while cursor and cursor in by_id and cursor not in seen:
            seen.add(cursor)
            chain.append(by_id[cursor])
            cursor = by_id[cursor].get("supersedes")

        chain = self._hydrate_memory_detail_rows(db_path, chain)
        history = self._memory_history_index(rows)
        return {
            "ok": True,
            "persona": persona,
            "memory_id": memory_id,
            "current_id": current_id,
            "versions": [self._format_memory_item(row, history) for row in chain],
            "db_path": _safe_rel(db_path, self.root),
        }

    def add_memory(self, persona: str, fields: dict) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid

        db_path = self._memory_journal_db_path(persona)
        try:
            cleaned = self._clean_memory_insert(fields or {})
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(_connect_sqlite(db_path)) as conn:
                self._ensure_memories_table(conn)
                memory_date = cleaned["date"] or datetime.now(timezone.utc).isoformat()
                with conn:
                    cur = conn.execute(
                        "INSERT INTO memories "
                        "(text, tags, type, importance, embedding, supersedes, "
                        "journal_file, date, status, confidence, source, "
                        "last_confirmed, time_sensitive, valid_until, resident_id) "
                        "VALUES (?, ?, 'fact', ?, NULL, NULL, NULL, ?, ?, ?, ?, NULL, ?, ?, ?)",
                        (
                            cleaned["text"],
                            json.dumps(cleaned["tags"], ensure_ascii=False),
                            cleaned["importance"],
                            memory_date,
                            cleaned["status"],
                            cleaned["confidence"],
                            cleaned["source"],
                            cleaned["time_sensitive"],
                            cleaned["valid_until"],
                            normalize_resident_id(persona),
                        ),
                    )
                    memory_id = int(cur.lastrowid)
                stamp = self._write_db_before_image(
                    persona,
                    "memory-add",
                    "memories",
                    None,
                    delete_where={"id": memory_id},
                )
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not add memory: {e}"}

        return {
            "ok": True,
            "changed": True,
            "memory_id": memory_id,
            "undo_stamp": stamp,
            "memory": self.get_memory_detail(persona, memory_id),
            "running": self._persona_is_running(persona),
        }

    def update_memory(self, persona: str, memory_id: int, changes: dict) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        try:
            memory_id = int(memory_id)
        except (TypeError, ValueError):
            return {"ok": False, "error": "Invalid memory ID."}

        db_path = self._memory_journal_db_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Memory database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
                if not row:
                    return {"ok": False, "error": f"Memory #{memory_id} not found."}
                before = dict(row)
                if before.get("type") == "journal":
                    return {
                        "ok": False,
                        "error": "Journal memories are mirrors. Edit the linked journal entry instead.",
                    }

                cleaned, text_changed = self._clean_memory_update(changes or {}, before)
                if not cleaned:
                    return {"ok": True, "changed": False, "memory": self.get_memory_detail(persona, memory_id)}

                stamp = self._write_db_before_image(persona, "memory-update", "memories", before)
                assignments = [f"{key} = ?" for key in cleaned]
                values = list(cleaned.values())
                if text_changed:
                    assignments.append("embedding = NULL")
                values.append(memory_id)
                with conn:
                    conn.execute(
                        f"UPDATE memories SET {', '.join(assignments)} WHERE id = ?",
                        values,
                    )
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not update memory: {e}"}

        return {
            "ok": True,
            "changed": True,
            "undo_stamp": stamp,
            "memory": self.get_memory_detail(persona, memory_id),
            "running": self._persona_is_running(persona),
        }

    def delete_memory(self, persona: str, memory_id: int) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        try:
            memory_id = int(memory_id)
        except (TypeError, ValueError):
            return {"ok": False, "error": "Invalid memory ID."}

        db_path = self._memory_journal_db_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Memory database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
                if not row:
                    return {"ok": False, "error": f"Memory #{memory_id} not found."}
                deleted = dict(row)
                if deleted.get("type") == "journal":
                    return {
                        "ok": False,
                        "error": "Journal memories are mirrors. Delete the linked journal entry instead.",
                    }
                children = [
                    dict(child)
                    for child in conn.execute(
                        "SELECT * FROM memories WHERE supersedes = ?",
                        (memory_id,),
                    ).fetchall()
                ]
                stamp = self._write_db_before_image(
                    persona,
                    "memory-delete",
                    "memories",
                    [deleted] + children,
                )
                with conn:
                    conn.execute(
                        "UPDATE memories SET supersedes = ? WHERE supersedes = ?",
                        (deleted.get("supersedes"), memory_id),
                    )
                    conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not delete memory: {e}"}

        return {
            "ok": True,
            "changed": True,
            "undo_stamp": stamp,
            "deleted_id": memory_id,
            "relinked": len(children),
            "running": self._persona_is_running(persona),
        }

    def delete_all_memories(self, persona: str, include_journal: bool = False) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        db_path = self._memory_journal_db_path(persona)
        if not db_path.exists():
            return {"ok": True, "changed": False, "deleted": 0}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                where = "" if include_journal else "WHERE type != 'journal'"
                rows = [dict(row) for row in conn.execute(f"SELECT * FROM memories {where}").fetchall()]
                if not rows:
                    return {"ok": True, "changed": False, "deleted": 0}
                stamp = self._write_db_before_image(
                    persona,
                    "memory-delete-all",
                    "memories",
                    rows,
                )
                with conn:
                    conn.execute(f"DELETE FROM memories {where}")
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not delete memories: {e}"}

        return {
            "ok": True,
            "changed": True,
            "undo_stamp": stamp,
            "deleted": len(rows),
            "running": self._persona_is_running(persona),
        }

    def list_journal_entries(self, persona: str, view: str = "active",
                             entry_type: str = "all", page: int = 1,
                             page_size: int = 25) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if view not in ("active", "resolved", "all"):
            return {"ok": False, "error": "Journal view must be active, resolved, or all."}
        allowed_types = {
            "all", "event", "preference", "topic", "tone",
            "open_thread", "follow_up", "reflection",
        }
        if entry_type not in allowed_types:
            return {"ok": False, "error": "Journal type filter is not recognized."}

        db_path = self._memory_journal_db_path(persona)
        page = max(1, int(page or 1))
        page_size = max(5, min(int(page_size or 25), 100))
        if not db_path.exists():
            return self._empty_journal_page(persona, view, entry_type, page, page_size, db_path)

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                columns = self._table_columns(conn, "journal_entries")
                if not columns:
                    return self._empty_journal_page(persona, view, entry_type, page, page_size, db_path)
                select_sql = self._journal_select_sql(columns)
                where, params = self._journal_where(view, entry_type, columns)
                total = conn.execute(f"SELECT COUNT(*) FROM journal_entries {where}", params).fetchone()[0]
                offset = (page - 1) * page_size
                rows = conn.execute(
                    f"SELECT {select_sql} FROM journal_entries {where} "
                    "ORDER BY date DESC, id DESC LIMIT ? OFFSET ?",
                    (*params, page_size, offset),
                ).fetchall()
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read journal entries: {e}"}

        items = [self._format_journal_entry(dict(row), detail=False) for row in rows]
        return {
            "ok": True,
            "persona": persona,
            "view": view,
            "entry_type": entry_type,
            "page": page,
            "page_size": page_size,
            "total": total,
            "has_more": offset + len(items) < total,
            "items": items,
            "db_path": _safe_rel(db_path, self.root),
            "shared": self._memory_journal_db_is_shared(persona),
        }

    def get_journal_entry(self, persona: str, entry_id: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        entry_id = str(entry_id or "").strip()
        if not entry_id:
            return {"ok": False, "error": "Journal entry ID is required."}

        db_path = self._memory_journal_db_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Journal database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                columns = self._table_columns(conn, "journal_entries")
                if not columns:
                    return {"ok": False, "error": "Journal table not found."}
                select_sql = self._journal_select_sql(columns)
                row = conn.execute(
                    f"SELECT {select_sql} FROM journal_entries WHERE id = ?",
                    (entry_id,),
                ).fetchone()
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read journal entry: {e}"}

        if not row:
            return {"ok": False, "error": f"Journal entry {entry_id} not found."}
        return {
            "ok": True,
            "persona": persona,
            "entry": self._format_journal_entry(dict(row), detail=True),
            "db_path": _safe_rel(db_path, self.root),
        }

    def update_journal_entry(self, persona: str, entry_id: str, changes: dict) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        entry_id = str(entry_id or "").strip()
        if not entry_id or entry_id.startswith("_"):
            return {"ok": False, "error": "Choose a transient journal entry."}
        db_path = self._memory_journal_db_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Journal database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                self._ensure_memories_table(conn)
                entry_row = conn.execute(
                    "SELECT * FROM journal_entries WHERE id = ?",
                    (entry_id,),
                ).fetchone()
                if not entry_row:
                    return {"ok": False, "error": f"Journal entry {entry_id} not found."}
                before_entry = dict(entry_row)
                cleaned, mirror_stale = self._clean_journal_update(changes or {}, before_entry)
                if not cleaned:
                    return {"ok": True, "changed": False, "entry": self.get_journal_entry(persona, entry_id)}

                journal_file = f"entries/{entry_id}.md"
                before_mirrors = [
                    dict(row)
                    for row in conn.execute(
                        "SELECT * FROM memories WHERE type = 'journal' AND journal_file = ?",
                        (journal_file,),
                    ).fetchall()
                ]
                stamp = self._write_db_before_image(
                    persona,
                    "journal-update-entry",
                    "journal_entries",
                    before_entry,
                )
                self._write_db_before_image(
                    persona,
                    "journal-update-memory",
                    "memories",
                    before_mirrors,
                    stamp=stamp,
                    delete_where={"type": "journal", "journal_file": journal_file} if not before_mirrors else None,
                )

                assignments = [f"{key} = ?" for key in cleaned]
                values = list(cleaned.values())
                values.append(entry_id)
                with conn:
                    conn.execute(
                        f"UPDATE journal_entries SET {', '.join(assignments)} WHERE id = ?",
                        values,
                    )
                    updated_entry = dict(before_entry)
                    updated_entry.update(cleaned)
                    if mirror_stale:
                        self._upsert_journal_mirror(conn, updated_entry)
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not update journal entry: {e}"}

        return {
            "ok": True,
            "changed": True,
            "undo_stamp": stamp,
            "entry": self.get_journal_entry(persona, entry_id),
            "running": self._persona_is_running(persona),
        }

    def delete_journal_entry(self, persona: str, entry_id: str) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        entry_id = str(entry_id or "").strip()
        if not entry_id or entry_id.startswith("_"):
            return {"ok": False, "error": "Choose a transient journal entry."}
        db_path = self._memory_journal_db_path(persona)
        if not db_path.exists():
            return {"ok": False, "error": "Journal database not found."}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                entry_row = conn.execute(
                    "SELECT * FROM journal_entries WHERE id = ?",
                    (entry_id,),
                ).fetchone()
                if not entry_row:
                    return {"ok": False, "error": f"Journal entry {entry_id} not found."}
                before_entry = dict(entry_row)
                journal_file = f"entries/{entry_id}.md"
                before_mirrors = [
                    dict(row)
                    for row in conn.execute(
                        "SELECT * FROM memories WHERE type = 'journal' AND journal_file = ?",
                        (journal_file,),
                    ).fetchall()
                ]
                stamp = self._write_db_before_image(
                    persona,
                    "journal-delete-entry",
                    "journal_entries",
                    before_entry,
                )
                self._write_db_before_image(
                    persona,
                    "journal-delete-memory",
                    "memories",
                    before_mirrors,
                    stamp=stamp,
                )
                with conn:
                    conn.execute("DELETE FROM journal_entries WHERE id = ?", (entry_id,))
                    conn.execute(
                        "DELETE FROM memories WHERE type = 'journal' AND journal_file = ?",
                        (journal_file,),
                    )
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not delete journal entry: {e}"}

        return {
            "ok": True,
            "changed": True,
            "undo_stamp": stamp,
            "deleted_id": entry_id,
            "deleted_mirrors": len(before_mirrors),
            "running": self._persona_is_running(persona),
        }

    def delete_all_journal_entries(self, persona: str) -> dict:
        valid = self._validate_persona_for_db_write(persona)
        if not valid["ok"]:
            return valid
        db_path = self._memory_journal_db_path(persona)
        if not db_path.exists():
            return {"ok": True, "changed": False, "deleted": 0}

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                entries = [dict(row) for row in conn.execute("SELECT * FROM journal_entries").fetchall()]
                if not entries:
                    return {"ok": True, "changed": False, "deleted": 0}
                journal_files = [f"entries/{row['id']}.md" for row in entries]
                placeholders = ", ".join("?" for _ in journal_files)
                mirrors = [
                    dict(row)
                    for row in conn.execute(
                        "SELECT * FROM memories WHERE type = 'journal' "
                        f"AND journal_file IN ({placeholders})",
                        tuple(journal_files),
                    ).fetchall()
                ]
                stamp = self._write_db_before_image(
                    persona,
                    "journal-delete-all-entries",
                    "journal_entries",
                    entries,
                )
                self._write_db_before_image(
                    persona,
                    "journal-delete-all-memories",
                    "memories",
                    mirrors,
                    stamp=stamp,
                )
                with conn:
                    conn.execute("DELETE FROM journal_entries")
                    conn.execute(
                        "DELETE FROM memories WHERE type = 'journal' "
                        f"AND journal_file IN ({placeholders})",
                        tuple(journal_files),
                    )
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not delete journal entries: {e}"}

        return {
            "ok": True,
            "changed": True,
            "undo_stamp": stamp,
            "deleted": len(entries),
            "deleted_mirrors": len(mirrors),
            "running": self._persona_is_running(persona),
        }

    def get_core_anchor(self, persona: str, anchor_id: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if anchor_id not in CORE_ANCHOR_TEMPLATES:
            return {"ok": False, "error": "Core anchor must be _self, _user, or _relationship."}

        db_path = self._persona_database_path(persona)
        if not db_path.exists():
            return {
                "ok": True,
                "persona": persona,
                "anchor": self._empty_core_anchor(anchor_id),
                "db_path": _safe_rel(db_path, self.root),
            }

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                columns = self._table_columns(conn, "identity")
                if not columns:
                    return {
                        "ok": True,
                        "persona": persona,
                        "anchor": self._empty_core_anchor(anchor_id),
                        "db_path": _safe_rel(db_path, self.root),
                    }
                select_sql = self._core_anchor_select_sql(columns)
                row = conn.execute(
                    f"SELECT {select_sql} FROM identity WHERE id = ?",
                    (anchor_id,),
                ).fetchone()
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read core anchor: {e}"}

        anchor = (
            self._format_core_anchor(dict(row))
            if row else self._empty_core_anchor(anchor_id)
        )
        return {
            "ok": True,
            "persona": persona,
            "anchor": anchor,
            "db_path": _safe_rel(db_path, self.root),
        }

    def set_core_anchor(self, persona: str, anchor_id: str, sections: dict) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if anchor_id not in CORE_ANCHOR_TEMPLATES:
            return {"ok": False, "error": "Core anchor must be _self, _user, or _relationship."}

        db_path = self._persona_database_path(persona)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            before = self._read_core_anchor_row(db_path, anchor_id)
            cleaned = self._clean_core_anchor_sections(anchor_id, sections or {}, before)
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not read core anchor: {e}"}

        if before is None and not any(value.strip() for value in cleaned.values()):
            return {
                "ok": True,
                "changed": False,
                "anchor": self._empty_core_anchor(anchor_id),
                "running": self._persona_is_running(persona),
            }

        before_sections = self._core_sections_from_row(before)
        if before is not None and before_sections == cleaned:
            current = self.get_core_anchor(persona, anchor_id)
            return {
                "ok": True,
                "changed": False,
                "anchor": current.get("anchor") or self._empty_core_anchor(anchor_id),
                "running": self._persona_is_running(persona),
            }

        template = CORE_ANCHOR_TEMPLATES[anchor_id]
        updated_at = datetime.now(timezone.utc).isoformat()
        try:
            self._write_db_before_image(persona, f"core-{anchor_id}", "identity", before)
            self._upsert_core_anchor(
                db_path,
                anchor_id,
                template["title"],
                cleaned,
                updated_at,
            )
        except (sqlite3.Error, OSError) as e:
            return {"ok": False, "error": f"Could not update core anchor: {e}"}

        current = self.get_core_anchor(persona, anchor_id)
        return {
            "ok": True,
            "changed": True,
            "anchor": current.get("anchor") or self._empty_core_anchor(anchor_id),
            "running": self._persona_is_running(persona),
        }

    def _core_anchor_statuses(self, persona: str) -> dict:
        anchor_ids = ("_self", "_user", "_relationship")
        statuses = {
            anchor_id: {"exists": False, "has_content": False}
            for anchor_id in anchor_ids
        }
        if not persona or persona == "__base__":
            return statuses
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return statuses
        db_path = self._persona_database_path(persona)
        if not db_path.exists():
            return statuses
        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                columns = self._table_columns(conn, "identity")
                if not columns:
                    return statuses
                select_sql = self._core_anchor_select_sql(columns)
                rows = conn.execute(
                    f"SELECT {select_sql} FROM identity WHERE id IN (?, ?, ?)",
                    anchor_ids,
                ).fetchall()
        except (sqlite3.Error, OSError):
            return statuses

        for row in rows:
            anchor = self._format_core_anchor(dict(row))
            statuses[anchor["id"]] = {
                "exists": True,
                "has_content": not anchor["empty"],
            }
        return statuses

    def stop_pulse(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona before stopping Pulse."}
        if not (self.personas_dir / persona).is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if self.remote.is_remote(persona):
            return self.remote.control(persona, "stop")

        data_dir = self._persona_data_dir(persona)
        data_dir.mkdir(parents=True, exist_ok=True)
        sentinel = data_dir / "shutdown_requested"
        sentinel.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")

        status = self.get_status(persona)
        status["phase"] = "stopping"
        return {"ok": True, "status": status}

    def start_pulse(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona before starting Pulse."}
        if not (self.personas_dir / persona).is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if self.remote.is_remote(persona):
            # Starts on the box: the PC copy is a backup, and running it here would
            # fight the remote one over the Telegram bot (pulse.py refuses too)
            return self.remote.control(persona, "start")
        if (self.personas_dir / persona / "remote.json").is_file():
            return {
                "ok": False,
                "error": f"{persona} lives on the remote host, but gui_data/remote.json is missing. "
                         f"Start it there: remote.bat start {persona}",
            }

        self._cleanup_processes()
        running = [
            name for name, info in self.processes.items()
            if info.process is not None and info.process.poll() is None
        ]
        if running:
            return {
                "ok": False,
                "error": f"Pulse is already running for {running[0]}. Stop it before starting another persona.",
            }

        status = self.get_status(persona)
        if status.get("running") and not status.get("stale"):
            return {
                "ok": False,
                "error": f"Pulse appears to already be running for {persona}. Refresh status or stop it first.",
            }

        data_dir = self._persona_data_dir(persona)
        data_dir.mkdir(parents=True, exist_ok=True)
        sentinel = data_dir / "shutdown_requested"
        if sentinel.exists():
            sentinel.unlink()

        creationflags = 0
        if os.name == "nt":
            creationflags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        process = subprocess.Popen(
            [sys.executable, "pulse.py", "--persona", persona],
            cwd=str(self.root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        self.processes[persona] = ProcessInfo(
            persona=persona,
            pid=process.pid,
            started_at=datetime.now(timezone.utc).isoformat(),
            process=process,
        )
        return {"ok": True, "status": self.get_status(persona)}

    # Remote personas (designs/remote_host.md §5.3)

    def _remote_info(self, persona: str) -> dict | None:
        if not self.remote.is_remote(persona):
            return None
        return {"host": self.remote.host(), "unsynced": self.remote.unsynced(persona).get("files", [])}

    def _require_remote(self, persona: str) -> dict | None:
        if self.remote.is_remote(persona):
            return None
        return {"ok": False, "error": f"{persona} isn't a remote persona."}

    def remote_restart(self, persona: str) -> dict:
        return self._require_remote(persona) or self.remote.control(persona, "restart")

    def remote_unsynced(self, persona: str) -> dict:
        if not self.remote.is_remote(persona):
            return {"ok": True, "files": []}
        return self.remote.unsynced(persona)

    def remote_sync_check(self, persona: str) -> dict:
        return self._require_remote(persona) or self.remote.sync_check(persona)

    def remote_sync_apply(self, persona: str, choices: dict) -> dict:
        return self._require_remote(persona) or self.remote.sync_apply(persona, choices)

    def remote_backup_state(self, persona: str) -> dict:
        return self._require_remote(persona) or self.remote.backup_state(persona)

    def remote_pull_backup(self, persona: str) -> dict:
        return self._require_remote(persona) or self.remote.pull_backup(persona)

    # Writing desk (designs/writing_desk.md §7). Box personas are read and
    # edited live through `pulse-ctl desk`; local ones straight from their DB.

    def _desk_call(self, persona: str, op: str, *args: Any, text: str | None = None) -> dict:
        from core import desk_service

        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        if not (self.personas_dir / persona).is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if self.remote.is_remote(persona):
            stdin = text.encode("utf-8") if text is not None else None
            result = self.remote.desk(persona, op, *[str(a) for a in args], stdin=stdin)
            if result.get("ok"):
                result["live_from"] = self.remote.host() or "the box"
            return result
        if (self.personas_dir / persona / "remote.json").is_file():
            # Marked remote but remote mode is off on this PC: never edit the backup copy.
            return {"ok": False, "error": f"{persona} lives on the box, and remote mode isn't set up on this PC."}
        db_path = self._persona_database_path(persona)
        try:
            if op == "overview":
                result = desk_service.overview(db_path)
            elif op == "detail":
                result = desk_service.detail(db_path, int(args[0]))
            elif op == "diff":
                b = int(args[2]) if len(args) > 2 and args[2] not in (None, "") else None
                result = desk_service.diff(db_path, int(args[0]), int(args[1]), b)
            elif op == "version":
                result = desk_service.version_text(db_path, int(args[0]), int(args[1]))
            elif op == "note":
                result = desk_service.add_note(db_path, int(args[0]), text or "")
            elif op == "import":
                result = desk_service.import_edit(db_path, int(args[0]), text or "",
                                                  str(args[1]) if len(args) > 1 else "")
            elif op == "delete-note":
                result = desk_service.delete_note(db_path, int(args[0]), int(args[1]))
            elif op == "restore-note":
                result = desk_service.restore_note(db_path, int(args[0]), json.loads(text or "{}"))
            else:
                return {"ok": False, "error": f"Unknown desk operation: {op}"}
        except desk_service.DeskError as e:
            return {"ok": False, "error": str(e)}
        except (sqlite3.Error, OSError, ValueError) as e:
            return {"ok": False, "error": f"Could not read the writing desk: {e}"}
        return {"ok": True, **result}

    def desk_overview(self, persona: str) -> dict:
        return self._desk_call(persona, "overview")

    def desk_detail(self, persona: str, doc_id: int) -> dict:
        result = self._desk_call(persona, "detail", int(doc_id))
        if result.get("ok"):
            result["editing"] = self._desk_edit_state(persona, int(doc_id))
        return result

    def desk_diff(self, persona: str, doc_id: int, a: int, b: int | None = None) -> dict:
        return self._desk_call(persona, "diff", int(doc_id), int(a), "" if b in (None, "") else int(b))

    def desk_version(self, persona: str, doc_id: int, number: int) -> dict:
        return self._desk_call(persona, "version", int(doc_id), int(number))

    def desk_add_note(self, persona: str, doc_id: int, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            return {"ok": False, "error": "The note is empty."}
        return self._desk_call(persona, "note", int(doc_id), text=text)

    def desk_delete_note(self, persona: str, doc_id: int, note_id: int) -> dict:
        return self._desk_call(persona, "delete-note", int(doc_id), int(note_id))

    def desk_restore_note(self, persona: str, doc_id: int, note: dict) -> dict:
        if not isinstance(note, dict):
            return {"ok": False, "error": "Nothing to restore."}
        return self._desk_call(persona, "restore-note", int(doc_id), text=json.dumps(note))

    # "Edit in my editor": export to a .md under gui_data, open it with the
    # system's default app, and bring the saved file back in on request.

    def _desk_edit_dir(self, persona: str, doc_id: int) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", persona)
        return self.root / "gui_data" / "desk_edits" / safe / str(int(doc_id))

    def _desk_edit_meta(self, persona: str, doc_id: int) -> dict | None:
        meta_path = self._desk_edit_dir(persona, doc_id) / "edit.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        path = Path(meta.get("path", ""))
        return meta if path.is_file() else None

    def _desk_edit_state(self, persona: str, doc_id: int) -> dict | None:
        meta = self._desk_edit_meta(persona, doc_id)
        if not meta:
            return None
        path = Path(meta["path"])
        try:
            current = path.read_text(encoding="utf-8-sig")
        except OSError:
            return None
        from core.desk import word_count
        return {
            "path": str(path),
            "opened_at": meta.get("opened_at"),
            "changed": hashlib.sha256(current.encode("utf-8")).hexdigest() != meta.get("base_sha"),
            "words_before": meta.get("base_words", 0),
            "words_now": word_count(current),
        }

    def desk_edit_open(self, persona: str, doc_id: int) -> dict:
        doc_id = int(doc_id)
        existing = self._desk_edit_meta(persona, doc_id)
        if existing:
            self._open_path(Path(existing["path"]))
            return {"ok": True, "reopened": True, "editing": self._desk_edit_state(persona, doc_id)}
        detail = self._desk_call(persona, "detail", doc_id)
        if not detail.get("ok"):
            return detail
        doc = detail["doc"]
        body = doc.get("body") or ""
        folder = self._desk_edit_dir(persona, doc_id)
        folder.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", doc.get("title") or "draft").strip(". ")[:80] or "draft"
        path = folder / f"{stem}.md"
        path.write_text(body, encoding="utf-8", newline="\n")
        from core.desk import word_count
        meta = {
            "persona": persona,
            "doc_id": doc_id,
            "path": str(path),
            "base_updated_at": doc.get("updated_at", ""),
            "base_sha": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "base_words": word_count(body),
            "opened_at": datetime.now(timezone.utc).isoformat(),
        }
        (folder / "edit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        try:
            self._open_path(path)
        except OSError as e:
            return {"ok": False, "error": f"Saved the draft to {path}, but couldn't open an editor: {e}"}
        return {"ok": True, "editing": self._desk_edit_state(persona, doc_id)}

    def desk_edit_status(self, persona: str, doc_id: int) -> dict:
        return {"ok": True, "editing": self._desk_edit_state(persona, int(doc_id))}

    def desk_edit_import(self, persona: str, doc_id: int) -> dict:
        doc_id = int(doc_id)
        meta = self._desk_edit_meta(persona, doc_id)
        if not meta:
            return {"ok": False, "error": "There's no open edit for this draft."}
        try:
            text = Path(meta["path"]).read_text(encoding="utf-8-sig")
        except OSError as e:
            return {"ok": False, "error": f"Couldn't read the edited file: {e}"}
        result = self._desk_call(persona, "import", doc_id, meta.get("base_updated_at", ""), text=text)
        if result.get("ok"):
            shutil.rmtree(self._desk_edit_dir(persona, doc_id), ignore_errors=True)
        return result

    def desk_edit_discard(self, persona: str, doc_id: int) -> dict:
        shutil.rmtree(self._desk_edit_dir(persona, int(doc_id)), ignore_errors=True)
        return {"ok": True}

    # Shell helpers

    def check_close_request(self) -> list[str] | None:
        req = self._close_requested
        self._close_requested = None
        return req

    def get_running_personas(self) -> list[str]:
        self._cleanup_processes()
        running = set(
            name for name, info in self.processes.items()
            if info.process is not None and info.process.poll() is None
        )
        for name in self._persona_names():
            if self.remote.is_remote(name):
                continue  # lives on the box: closing the GUI doesn't touch it
            status = self._read_status_file(name)
            if status.get("running") and not status.get("stale"):
                running.add(name)
        return sorted(running)

    def stop_all_and_close(self) -> dict:
        for persona in list(self.processes.keys()):
            self.stop_pulse(persona)
        self._force_close = True
        if self._window:
            self._window.destroy()
        return {"ok": True}

    def close_keep_running(self) -> dict:
        self._force_close = True
        if self._window:
            self._window.destroy()
        return {"ok": True}

    def open_folder(self, persona: str) -> dict:
        persona_dir = self.root if persona == "__base__" else self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Folder not found: {persona}"}
        self._open_path(persona_dir)
        return {"ok": True}

    def _open_path(self, path: Path) -> None:
        if os.name == "nt":
            os.startfile(str(path))
        else:
            import subprocess as _sp
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            _sp.Popen([opener, str(path)])

    # Preferences

    def get_prefs(self) -> dict:
        try:
            return json.loads(self.prefs_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def save_prefs(self, prefs: dict) -> dict:
        self.prefs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.prefs_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(prefs or {}, indent=2), encoding="utf-8")
        tmp.replace(self.prefs_path)
        return {"ok": True}

    # Internal helpers

    def _persona_names(self) -> list[str]:
        if not self.personas_dir.exists():
            return []
        return [
            p.name for p in sorted(self.personas_dir.iterdir())
            if p.is_dir() and not p.name.startswith(".") and p.name != "_template"
        ]

    def _cleanup_processes(self) -> None:
        finished = [
            name for name, info in self.processes.items()
            if info.process is not None and info.process.poll() is not None
        ]
        for name in finished:
            self.processes.pop(name, None)

    def _persona_data_dir(self, persona: str) -> Path:
        return self.personas_dir / persona / "data"

    def _persona_database_path(self, persona: str) -> Path:
        config = self._merged_config_for(persona)
        self._apply_persona_defaults(config, persona)
        db_path = Path(config.get("paths", {}).get("database") or self._persona_data_dir(persona) / f"{persona}.db")
        if not db_path.is_absolute():
            db_path = (self.root / db_path).resolve()
        return db_path

    def _continuation_landing_config(self, persona: str) -> tuple[int, int]:
        """Return the configured raw landing budget and recent-tail exchange cap."""
        config = self._merged_config_for(persona)
        provider = config.get("provider", {})
        model = config.get("model", {})
        if provider.get("type", "local") != "local" and provider.get("max_context"):
            max_context = provider.get("max_context")
        else:
            max_context = model.get("max_context", 16384)
        try:
            max_context = max(1, int(max_context))
        except (TypeError, ValueError):
            max_context = 16384

        context_budget = config.get("context_budget", {})
        try:
            landing_budget = int(context_budget.get("conversation") or int(max_context * 0.25))
        except (TypeError, ValueError):
            landing_budget = int(max_context * 0.25)
        try:
            recent_tail = int(context_budget.get("recent_tail_exchanges") or 4)
        except (TypeError, ValueError):
            recent_tail = 4
        return max(1, landing_budget), max(1, recent_tail)

    def _enrichment_chunk_budget(self, persona: str) -> int:
        """Return the exchange-chunk planning budget, independent of landing."""
        config = self._merged_config_for(persona)
        context_budget = config.get("context_budget", {})
        try:
            value = int(context_budget.get("enrichment_chunk_tokens") or 220)
        except (TypeError, ValueError):
            value = 220
        return max(128, value)

    def _configured_legacy_database_path(self, persona: str) -> Path | None:
        config = self._merged_config_for(persona)
        raw = str(config.get("paths", {}).get("legacy_db") or "").strip()
        if raw:
            path = Path(raw)
            if not path.is_absolute():
                path = (self.root / path).resolve()
            return path if path.is_file() else None
        fallback = self._persona_data_dir(persona) / "legacy.db"
        return fallback.resolve() if fallback.is_file() else None

    def _memory_journal_db_path(self, persona: str) -> Path:
        """DB that holds this persona's memories/journal entries.

        Mirrors pulse.py's shared-database detection: personas whose
        paths.memories points outside their own data dir share a pool with
        other companions via a shared.db living alongside the memory files.
        Everything else (sessions, schedules, identity, ...) stays in the
        per-persona DB.
        """
        config = self._merged_config_for(persona)
        self._apply_persona_defaults(config, persona)
        paths = config.get("paths", {})

        # Explicit config wins (personas can declare paths.shared_database).
        explicit = str(paths.get("shared_database", "") or "")
        if explicit:
            shared_db = Path(explicit)
            if not shared_db.is_absolute():
                shared_db = (self.root / shared_db).resolve()
            if shared_db.exists():
                return shared_db

        # Otherwise detect like pulse.py does: memories dir outside the
        # persona's own data dir with a shared.db alongside.
        memories_path = Path(paths.get("memories", "") or "")
        persona_data = self._persona_data_dir(persona)
        if (
            str(memories_path)
            and memories_path.is_absolute()
            and not str(memories_path).startswith(str(persona_data))
        ):
            shared_db = memories_path / "shared.db"
            if shared_db.exists():
                return shared_db
        return self._persona_database_path(persona)

    def _memory_journal_db_is_shared(self, persona: str) -> bool:
        return self._memory_journal_db_path(persona) != self._persona_database_path(persona)

    def _validate_persona_for_db_write(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {"ok": False, "error": "Choose a persona first."}
        persona_dir = self.personas_dir / persona
        if not persona_dir.is_dir():
            return {"ok": False, "error": f"Persona not found: {persona}"}
        if (persona_dir / "remote.json").is_file():
            # The PC copy of his database is a snapshot backup: an edit here would be
            # lost on the next pull and never reach him. Live remote DB edits are Phase 3.
            return {
                "ok": False,
                "error": f"{persona} lives on the box, and this database is only a backup copy. "
                         "Memory, journal and other database edits for him aren't supported from the PC yet.",
            }
        return {"ok": True}

    def _persona_is_running(self, persona: str) -> bool:
        status = self.get_status(persona)
        return bool(status.get("running")) and not bool(status.get("stale"))

    def _clean_lantern_fields(self, fields: dict) -> dict[str, str]:
        unknown = set(fields) - set(LANTERN_FIELDS)
        if unknown:
            raise ValueError(f"Unknown lantern field: {sorted(unknown)[0]}")
        return {
            key: self._clean_lantern_text(fields.get(key, ""), key)
            for key in LANTERN_FIELDS
        }

    def _clean_lantern_text(self, value: Any, field: str) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError(f"Lantern field {field} must be text.")
        if "\x00" in value:
            raise ValueError(f"Lantern field {field} contains an invalid character.")
        value = value.replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(value) > 2000:
            raise ValueError(f"Lantern field {field} is too long.")
        return value

    def _lantern_fields_match(self, row: dict | None, fields: dict[str, str]) -> bool:
        if not row:
            return False
        return all((row.get(key) or "") == (fields.get(key) or "") for key in LANTERN_FIELDS)

    def _core_sections_from_row(self, row: dict | None) -> dict[str, str]:
        if not row:
            return {}
        raw = row.get("sections") or "{}"
        try:
            sections = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError):
            sections = {}
        if not isinstance(sections, dict):
            return {}
        return {str(key): str(value or "") for key, value in sections.items()}

    def _clean_core_anchor_sections(self, anchor_id: str, sections: dict,
                                    before: dict | None) -> dict[str, str]:
        if not isinstance(sections, dict):
            raise ValueError("Core sections must be an object.")
        template_keys = list(CORE_ANCHOR_TEMPLATES[anchor_id]["sections"])
        before_sections = self._core_sections_from_row(before)
        allowed = set(template_keys) | set(before_sections)
        for key in sections:
            if key not in allowed:
                raise ValueError(f"Unknown core section: {key}")

        ordered_keys = list(before_sections) if before_sections else template_keys[:]
        for key in sections:
            if key not in ordered_keys:
                ordered_keys.append(key)

        cleaned = {}
        total_length = 0
        for key in ordered_keys:
            value = sections.get(key, before_sections.get(key, ""))
            if not isinstance(value, str):
                raise ValueError(f"Core section {key} must be text.")
            value = value.replace("\r\n", "\n").replace("\r", "\n")
            if "\x00" in value:
                raise ValueError(f"Core section {key} contains an invalid character.")
            if len(value) > 12000:
                raise ValueError(f"Core section {key} is too long.")
            total_length += len(value)
            cleaned[key] = value
        if total_length > 50000:
            raise ValueError("Core anchor is too long.")
        return cleaned

    def _ensure_lantern_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS resident_lanterns (
                resident_id TEXT PRIMARY KEY,
                mode TEXT,
                mood TEXT,
                focus TEXT,
                note TEXT,
                open_thread TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )

    def _upsert_lantern(self, db_path: Path, persona: str,
                        fields: dict[str, str], updated_at: str) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(_connect_sqlite(db_path)) as conn:
            self._ensure_lantern_table(conn)
            with conn:
                conn.execute(
                    """
                    INSERT INTO resident_lanterns
                        (resident_id, mode, mood, focus, note, open_thread, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(resident_id) DO UPDATE SET
                        mode = excluded.mode,
                        mood = excluded.mood,
                        focus = excluded.focus,
                        note = excluded.note,
                        open_thread = excluded.open_thread,
                        updated_at = excluded.updated_at
                    """,
                    (
                        persona,
                        fields["mode"],
                        fields["mood"],
                        fields["focus"],
                        fields["note"],
                        fields["open_thread"],
                        updated_at,
                    ),
                )

    def _ensure_identity_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS identity (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                sections TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                last_updated TEXT
            )
            """
        )

    def _upsert_core_anchor(self, db_path: Path, anchor_id: str, title: str,
                            sections: dict[str, str], updated_at: str) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(_connect_sqlite(db_path)) as conn:
            self._ensure_identity_table(conn)
            with conn:
                conn.execute(
                    """
                    INSERT INTO identity (id, title, sections, last_updated)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        title = excluded.title,
                        sections = excluded.sections,
                        last_updated = excluded.last_updated
                    """,
                    (
                        anchor_id,
                        title,
                        json.dumps(sections, ensure_ascii=False),
                        updated_at,
                    ),
                )

    def _clean_memory_update(self, changes: dict, before: dict) -> tuple[dict, bool]:
        if not isinstance(changes, dict):
            raise ValueError("Memory changes must be an object.")
        allowed = {
            "text", "tags", "importance", "status", "confidence", "source",
            "time_sensitive", "valid_until", "date",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"Unknown memory field: {sorted(unknown)[0]}")

        cleaned: dict[str, Any] = {}
        text_changed = False
        if "text" in changes:
            text = self._clean_db_text(changes.get("text"), "Memory text", max_len=50000)
            if not text.strip():
                raise ValueError("Memory text cannot be empty.")
            if text != (before.get("text") or ""):
                cleaned["text"] = text
                text_changed = True

        if "tags" in changes:
            tags = self._clean_tag_list(changes.get("tags"))
            before_tags = self._decode_tags(before.get("tags"))
            if tags != before_tags:
                cleaned["tags"] = json.dumps(tags, ensure_ascii=False)

        if "importance" in changes:
            importance = self._clean_int(changes.get("importance"), "Memory importance", 1, 10)
            if importance != before.get("importance"):
                cleaned["importance"] = importance

        for field, allowed_values in (
            ("status", MEMORY_STATUSES),
            ("confidence", MEMORY_CONFIDENCES),
            ("source", MEMORY_SOURCES),
        ):
            if field in changes:
                value = str(changes.get(field) or "").strip()
                if value not in allowed_values:
                    raise ValueError(f"Invalid memory {field}: {value}")
                if field == "status":
                    before_status = before.get("status") or ""
                    if value != before_status and "superseded" in (value, before_status):
                        raise ValueError(
                            "Superseding is managed automatically and cannot be "
                            "set or cleared here."
                        )
                if value != (before.get(field) or ""):
                    cleaned[field] = value

        if "time_sensitive" in changes:
            value = int(bool(changes.get("time_sensitive")))
            before_value = before.get("time_sensitive")
            before_bool = int(bool(before_value)) if before_value is not None else None
            if value != before_bool:
                cleaned["time_sensitive"] = value

        if "valid_until" in changes:
            value = self._clean_optional_db_text(changes.get("valid_until"), "Valid until", max_len=80)
            if value != (before.get("valid_until") or ""):
                cleaned["valid_until"] = value or None

        return cleaned, text_changed

    def _clean_memory_insert(self, fields: dict) -> dict:
        if not isinstance(fields, dict):
            raise ValueError("Memory fields must be an object.")
        allowed = {
            "text", "tags", "importance", "status", "confidence", "source",
            "time_sensitive", "valid_until", "date",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown memory field: {sorted(unknown)[0]}")

        text = self._clean_db_text(fields.get("text"), "Memory text", max_len=50000)
        if not text.strip():
            raise ValueError("Memory text cannot be empty.")

        status = str(fields.get("status") or "current").strip()
        if status not in MEMORY_STATUSES:
            raise ValueError(f"Invalid memory status: {status}")
        if status == "superseded":
            raise ValueError("New memories cannot start as superseded.")
        confidence = str(fields.get("confidence") or "medium").strip()
        if confidence not in MEMORY_CONFIDENCES:
            raise ValueError(f"Invalid memory confidence: {confidence}")
        source = str(fields.get("source") or "user_defined").strip()
        if source not in MEMORY_SOURCES:
            raise ValueError(f"Invalid memory source: {source}")

        return {
            "text": text,
            "tags": self._clean_tag_list(fields.get("tags")),
            "importance": self._clean_int(fields.get("importance", 5), "Memory importance", 1, 10),
            "status": status,
            "confidence": confidence,
            "source": source,
            "date": self._clean_memory_date(fields.get("date")),
            "time_sensitive": int(bool(fields.get("time_sensitive"))) if "time_sensitive" in fields else None,
            "valid_until": self._clean_optional_db_text(fields.get("valid_until"), "Valid until", max_len=80) or None,
        }

    def _clean_memory_date(self, value: Any) -> str | None:
        raw = self._clean_optional_db_text(value, "Memory date", max_len=80)
        if not raw:
            return None
        candidate = raw
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
            candidate = f"{candidate}T00:00:00+00:00"
        try:
            datetime.fromisoformat(candidate.replace("Z", "+00:00"))
        except ValueError as e:
            raise ValueError("Memory date must be YYYY-MM-DD or an ISO timestamp.") from e
        return candidate

    def _clean_journal_update(self, changes: dict, before: dict) -> tuple[dict, bool]:
        if not isinstance(changes, dict):
            raise ValueError("Journal changes must be an object.")
        allowed = {
            "title", "entry_type", "content", "why_it_mattered",
            "search_summary", "tags", "importance", "pinned", "resolved",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"Unknown journal field: {sorted(unknown)[0]}")

        cleaned: dict[str, Any] = {}
        mirror_stale = False
        textual_changed = False

        if "title" in changes:
            title = self._clean_optional_db_text(changes.get("title"), "Journal title", max_len=500)
            if title != (before.get("title") or ""):
                cleaned["title"] = title or None
                textual_changed = True

        if "entry_type" in changes:
            entry_type = str(changes.get("entry_type") or "").strip()
            if entry_type not in VALID_ENTRY_TYPES:
                raise ValueError(f"Invalid journal entry type: {entry_type}")
            if entry_type != (before.get("entry_type") or ""):
                cleaned["entry_type"] = entry_type
                textual_changed = True

        if "content" in changes:
            content = self._clean_db_text(changes.get("content"), "Journal content", max_len=120000)
            if not content.strip():
                raise ValueError("Journal content cannot be empty.")
            if content != (before.get("content") or ""):
                cleaned["content"] = content
                cleaned["summary_needs_review"] = 1
                textual_changed = True
                mirror_stale = True

        if "why_it_mattered" in changes:
            why = self._clean_optional_db_text(changes.get("why_it_mattered"), "Why it mattered", max_len=12000)
            if why != (before.get("why_it_mattered") or ""):
                cleaned["why_it_mattered"] = why or None
                textual_changed = True

        if "search_summary" in changes:
            summary = self._clean_optional_db_text(changes.get("search_summary"), "Search summary", max_len=12000)
            if summary != (before.get("search_summary") or ""):
                cleaned["search_summary"] = summary or None
                cleaned["summary_needs_review"] = int(search_summary_is_thin(summary))
                textual_changed = True
                mirror_stale = True

        if "tags" in changes:
            tags = self._clean_tag_list(changes.get("tags"))
            before_tags = self._decode_tags(before.get("tags"))
            if tags != before_tags:
                cleaned["tags"] = json.dumps(tags, ensure_ascii=False)
                textual_changed = True

        if "importance" in changes:
            importance = self._clean_int(changes.get("importance"), "Journal importance", 1, 10)
            if importance != before.get("importance"):
                cleaned["importance"] = importance

        if "pinned" in changes:
            pinned = int(bool(changes.get("pinned")))
            if pinned != int(bool(before.get("pinned"))):
                cleaned["pinned"] = pinned

        if "resolved" in changes:
            entry_type = cleaned.get("entry_type") or before.get("entry_type")
            resolved = None
            if entry_type in ("open_thread", "follow_up"):
                resolved = int(bool(changes.get("resolved")))
            if resolved != before.get("resolved"):
                cleaned["resolved"] = resolved
        elif "entry_type" in cleaned:
            if cleaned["entry_type"] in ("open_thread", "follow_up"):
                if before.get("resolved") is None:
                    cleaned["resolved"] = 0
            elif before.get("resolved") is not None:
                cleaned["resolved"] = None

        if textual_changed:
            cleaned["date"] = datetime.now(timezone.utc).isoformat()
            mirror_stale = True
        elif cleaned:
            cleaned["date"] = datetime.now(timezone.utc).isoformat()

        return cleaned, mirror_stale

    def _clean_db_text(self, value: Any, label: str, *, max_len: int) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{label} must be text.")
        if "\x00" in value:
            raise ValueError(f"{label} contains an invalid character.")
        value = value.replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(value) > max_len:
            raise ValueError(f"{label} is too long.")
        return value

    def _clean_optional_db_text(self, value: Any, label: str, *, max_len: int) -> str:
        if value is None:
            return ""
        return self._clean_db_text(value, label, max_len=max_len)

    def _clean_tag_list(self, value: Any) -> list[str]:
        if value is None:
            return []
        raw = value.split(",") if isinstance(value, str) else value
        if not isinstance(raw, list):
            raise ValueError("Tags must be a list or comma-separated text.")
        tags = []
        seen = set()
        for item in raw:
            tag = str(item or "").strip()
            if not tag:
                continue
            if "\x00" in tag:
                raise ValueError("Tag contains an invalid character.")
            if len(tag) > 80:
                raise ValueError("Tag is too long.")
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                tags.append(tag)
        if len(tags) > 50:
            raise ValueError("Too many tags.")
        return tags

    def _clean_int(self, value: Any, label: str, minimum: int, maximum: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{label} must be a number.") from e
        if number < minimum or number > maximum:
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")
        return number

    def _upsert_journal_mirror(self, conn: sqlite3.Connection,
                               entry: dict) -> None:
        entry_id = str(entry.get("id") or "")
        journal_file = f"entries/{entry_id}.md"
        tags = ["journal"] + self._decode_tags(entry.get("tags"))
        display_text = journal_memory_display_text({
            **entry,
            "tags": self._decode_tags(entry.get("tags")),
        })
        now = entry.get("date") or datetime.now(timezone.utc).isoformat()
        resident_id = normalize_resident_id(entry.get("author"))
        row = conn.execute(
            "SELECT id FROM memories WHERE type = 'journal' AND journal_file = ? "
            "ORDER BY id ASC LIMIT 1",
            (journal_file,),
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE memories SET text = ?, tags = ?, importance = ?, "
                "embedding = ?, journal_file = ?, date = ?, status = ?, "
                "confidence = ?, source = ? WHERE id = ?",
                (
                    display_text,
                    json.dumps(tags, ensure_ascii=False),
                    5,
                    None,
                    journal_file,
                    now,
                    "current",
                    "medium",
                    "model_extracted",
                    row["id"],
                ),
            )
            return

        conn.execute(
            "INSERT INTO memories "
            "(text, tags, type, importance, embedding, journal_file, date, "
            "status, confidence, source, resident_id) "
            "VALUES (?, ?, 'journal', ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                display_text,
                json.dumps(tags, ensure_ascii=False),
                5,
                None,
                journal_file,
                now,
                "current",
                "medium",
                "model_extracted",
                resident_id,
            ),
        )

    def _write_db_before_image(self, persona: str, action: str,
                               table: str, before: Any,
                               stamp: str | None = None,
                               delete_where: dict[str, Any] | None = None) -> str:
        stamp = stamp or self._new_db_backup_stamp(persona)
        safe_action = re.sub(r"[^a-zA-Z0-9_-]+", "-", action).strip("-") or "db-edit"
        out_dir = self.root / "gui_data" / "db_backups" / persona / stamp
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "persona": persona,
            "action": action,
            "table": table,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "before": self._json_safe_db_value(before),
            "delete_where": self._json_safe_db_value(delete_where),
        }
        (out_dir / f"{safe_action}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return stamp

    def _new_db_backup_stamp(self, persona: str) -> str:
        base = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        root = self.root / "gui_data" / "db_backups" / persona
        stamp = base
        counter = 2
        while (root / stamp).exists():
            stamp = f"{base}_{counter:02d}"
            counter += 1
        return stamp

    def _json_safe_db_value(self, value: Any) -> Any:
        if isinstance(value, (bytes, bytearray)):
            return {"__pulse_bytes_b64": base64.b64encode(bytes(value)).decode("ascii")}
        if isinstance(value, dict):
            return {str(key): self._json_safe_db_value(val) for key, val in value.items()}
        if isinstance(value, list):
            return [self._json_safe_db_value(item) for item in value]
        return value

    def _json_restore_db_value(self, value: Any) -> Any:
        if isinstance(value, dict):
            if set(value) == {"__pulse_bytes_b64"}:
                return base64.b64decode(value["__pulse_bytes_b64"].encode("ascii"))
            return {key: self._json_restore_db_value(val) for key, val in value.items()}
        if isinstance(value, list):
            return [self._json_restore_db_value(item) for item in value]
        return value

    def _ensure_memories_table(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                text            TEXT NOT NULL,
                tags            TEXT NOT NULL DEFAULT '[]',
                type            TEXT NOT NULL DEFAULT 'fact',
                importance      INTEGER NOT NULL DEFAULT 5,
                retrieval_count INTEGER NOT NULL DEFAULT 0,
                last_accessed   TEXT,
                supersedes      INTEGER,
                journal_file    TEXT,
                date            TEXT NOT NULL DEFAULT (datetime('now')),
                status          TEXT,
                confidence      TEXT,
                source          TEXT,
                last_confirmed  TEXT,
                time_sensitive  INTEGER,
                valid_until     TEXT,
                resident_id     TEXT,
                embedding       BLOB
            );
            CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(type, date DESC);
            CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance DESC);
            """
        )
        for stmt in [
            "ALTER TABLE memories ADD COLUMN status TEXT",
            "ALTER TABLE memories ADD COLUMN confidence TEXT",
            "ALTER TABLE memories ADD COLUMN source TEXT",
            "ALTER TABLE memories ADD COLUMN last_confirmed TEXT",
            "ALTER TABLE memories ADD COLUMN time_sensitive INTEGER",
            "ALTER TABLE memories ADD COLUMN valid_until TEXT",
            "ALTER TABLE memories ADD COLUMN resident_id TEXT",
        ]:
            try:
                conn.execute(stmt)
            except sqlite3.OperationalError:
                pass
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_status "
            "ON memories(status, date DESC)"
        )

    def _ensure_tasks_table(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                description  TEXT NOT NULL,
                list         TEXT NOT NULL DEFAULT 'Daily',
                completed    INTEGER NOT NULL DEFAULT 0,
                created_at   TEXT NOT NULL DEFAULT (datetime('now')),
                completed_at TEXT
            )
            """
        )

    def _schedule_manager_for(self, persona: str) -> tuple[ScheduleManager, PulseDatabase]:
        config = self._merged_config_for(persona)
        self._apply_persona_defaults(config, persona)
        db = PulseDatabase(self._persona_database_path(persona))
        config["_db"] = db
        config["_shared_db"] = db
        return ScheduleManager(config), db

    def _format_schedule_entry(self, entry: dict) -> dict:
        stype = entry.get("schedule_type") or "once"
        cron = entry.get("cron") or ""
        run_at = entry.get("run_at") or ""
        completed = bool(entry.get("completed"))
        if stype == "recurring":
            when_label = describe_cron(cron) if cron else "recurring"
        else:
            when_label = entry.get("run_at_local") or run_at or "unscheduled"
            if completed:
                when_label = f"{when_label} (completed)"
        editor = self._schedule_editor_fields(entry)
        return {
            "id": entry.get("id") or "",
            "task": entry.get("task") or "",
            "short_task": self._short_text(entry.get("task") or "", 120),
            "priority": entry.get("priority") or "routine",
            "origin": entry.get("origin") or "companion",
            "created_by": entry.get("created_by") or "companion",
            "created_at": entry.get("created_at") or "",
            "created_at_local": entry.get("created_at_local") or "",
            "enabled": bool(entry.get("enabled", True)),
            "schedule_type": stype,
            "cron": cron,
            "run_at": run_at,
            "run_at_local": entry.get("run_at_local") or "",
            "last_run": entry.get("last_run") or "",
            "completed": completed,
            "when_label": when_label,
            "when": editor.get("when", ""),
            "editor": editor,
        }

    def _schedule_editor_fields(self, entry: dict) -> dict:
        """Return safe, local form values for schedules the GUI can edit."""
        empty = {
            "editable": False,
            "mode": "custom",
            "time": "",
            "date": "",
            "weekday": "monday",
            "monthday": 1,
            "year_date": "",
            "when": "",
        }
        stype = entry.get("schedule_type") or "once"
        if stype == "once":
            run_at = str(entry.get("run_at") or "").strip()
            if not run_at:
                return empty
            try:
                local_dt = datetime.fromisoformat(run_at).astimezone()
            except ValueError:
                return empty
            date_value = local_dt.strftime("%Y-%m-%d")
            time_value = local_dt.strftime("%H:%M")
            return {
                **empty,
                "editable": True,
                "mode": "once",
                "time": time_value,
                "date": date_value,
                "when": f"{date_value} {time_value}",
            }

        cron = str(entry.get("cron") or "").strip()
        parts = cron.split()
        if len(parts) != 5:
            return empty
        minute, hour, dom, month, dow = parts
        try:
            minute_value = int(minute)
            hour_value = int(hour)
        except ValueError:
            return empty
        if not (0 <= minute_value <= 59 and 0 <= hour_value <= 23):
            return empty
        time_value = f"{hour_value:02d}:{minute_value:02d}"

        if dom == "*" and month == "*" and dow == "*":
            return {
                **empty,
                "editable": True,
                "mode": "daily",
                "time": time_value,
                "when": f"daily {time_value}",
            }
        if dom == "*" and month == "*" and dow != "*":
            try:
                weekday_value = int(dow)
                weekday = [
                    "sunday", "monday", "tuesday", "wednesday",
                    "thursday", "friday", "saturday",
                ][weekday_value]
            except (ValueError, IndexError):
                return empty
            return {
                **empty,
                "editable": True,
                "mode": "weekly",
                "time": time_value,
                "weekday": weekday,
                "when": f"weekly {weekday} {time_value}",
            }
        if dom != "*" and month == "*" and dow == "*":
            try:
                day_value = int(dom)
            except ValueError:
                return empty
            if not 1 <= day_value <= 31:
                return empty
            return {
                **empty,
                "editable": True,
                "mode": "monthly",
                "time": time_value,
                "monthday": day_value,
                "when": f"monthly {day_value} {time_value}",
            }
        if dom != "*" and month != "*" and dow == "*":
            try:
                day_value = int(dom)
                month_value = int(month)
                # Leap-year anchor keeps February 29 representable in <input type=date>.
                datetime(2000, month_value, day_value)
            except ValueError:
                return empty
            month_name = [
                "jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec",
            ][month_value - 1]
            year_date = f"2000-{month_value:02d}-{day_value:02d}"
            return {
                **empty,
                "editable": True,
                "mode": "yearly",
                "time": time_value,
                "year_date": year_date,
                "when": f"yearly {month_name} {day_value} {time_value}",
            }
        return empty

    def _clean_schedule_insert(self, fields: dict) -> dict:
        if not isinstance(fields, dict):
            raise ValueError("Reminder fields must be an object.")
        allowed = {"task", "when", "priority"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown reminder field: {sorted(unknown)[0]}")
        task = self._clean_db_text(fields.get("task"), "Reminder text", max_len=2000)
        if not task.strip():
            raise ValueError("Reminder text cannot be empty.")
        when = self._clean_db_text(fields.get("when"), "Reminder time", max_len=240)
        if not when.strip():
            raise ValueError("Reminder time cannot be empty.")
        priority = self._clean_optional_db_text(
            fields.get("priority", "routine"),
            "Reminder priority",
            max_len=40,
        ).strip() or "routine"
        if priority not in {"urgent", "routine", "creative"}:
            raise ValueError("Reminder priority must be urgent, routine, or creative.")
        return {"task": task, "when": when, "priority": priority}

    def _clean_schedule_snapshot(self, reminders: list[dict],
                                 before_rows: list[dict],
                                 current: dict[str, dict],
                                 deleted_ids: list[str] | None = None) -> list[dict]:
        requested_ids = {
            str(reminder.get("id") or "").strip()
            for reminder in reminders
            if isinstance(reminder, dict) and reminder.get("id")
        }
        if deleted_ids is None:
            # Backward compatibility for the original full-snapshot API.
            deleted = {
                str(row.get("id") or "")
                for row in before_rows
                if not row.get("completed") and str(row.get("id") or "") not in requested_ids
            }
        else:
            deleted = {str(value or "").strip() for value in deleted_ids}
            if "" in deleted:
                raise ValueError("Deleted reminder IDs cannot be empty.")
            missing = deleted - set(current)
            if missing:
                raise ValueError(f"Reminder {sorted(missing)[0]} no longer exists.")

        kept: list[dict] = [
            dict(row)
            for row in before_rows
            if str(row.get("id") or "") not in deleted
        ]
        positions = {
            str(row.get("id") or ""): index
            for index, row in enumerate(kept)
        }
        seen: set[str] = set()
        for reminder in reminders:
            if not isinstance(reminder, dict):
                raise ValueError("Each reminder must be an object.")
            reminder_id = str(reminder.get("id") or "").strip()
            if reminder_id:
                if reminder_id in seen:
                    raise ValueError(f"Reminder {reminder_id} appears more than once.")
                if reminder_id in deleted:
                    raise ValueError(f"Reminder {reminder_id} cannot be kept and deleted.")
                row = current.get(reminder_id)
                if not row:
                    raise ValueError(f"Reminder {reminder_id} no longer exists.")
                cleaned = self._clean_schedule_update(reminder)
                updated = dict(row)
                if "task" in cleaned:
                    updated["task"] = cleaned["task"]
                if "priority" in cleaned:
                    updated["priority"] = cleaned["priority"]
                if "when" in cleaned:
                    current_when = self._schedule_editor_fields(row).get("when", "")
                    if cleaned["when"] != current_when:
                        self._apply_schedule_when(updated, cleaned["when"])
                kept[positions[reminder_id]] = updated
                seen.add(reminder_id)
                continue
            cleaned = self._clean_schedule_insert(reminder)
            kept.append(self._build_schedule_row(cleaned))
        return kept

    def _clean_schedule_update(self, reminder: dict) -> dict:
        allowed = {"id", "task", "when", "priority"}
        unknown = set(reminder) - allowed
        if unknown:
            raise ValueError(f"Unknown reminder field: {sorted(unknown)[0]}")
        cleaned: dict = {}
        if "task" in reminder:
            task = self._clean_db_text(reminder.get("task"), "Reminder text", max_len=2000)
            if not task.strip():
                raise ValueError("Reminder text cannot be empty.")
            cleaned["task"] = task
        if "priority" in reminder:
            priority = self._clean_optional_db_text(
                reminder.get("priority"),
                "Reminder priority",
                max_len=40,
            ).strip()
            if priority not in {"urgent", "routine", "creative"}:
                raise ValueError("Reminder priority must be urgent, routine, or creative.")
            cleaned["priority"] = priority
        if "when" in reminder:
            when = self._clean_db_text(reminder.get("when"), "Reminder time", max_len=240)
            if not when.strip():
                raise ValueError("Reminder time cannot be empty.")
            cleaned["when"] = when
        return cleaned

    def _build_schedule_row(self, cleaned: dict) -> dict:
        now_utc = datetime.now(timezone.utc)
        now_local = datetime.now()
        row = {
            "id": generate_schedule_id(),
            "task": cleaned["task"],
            "created_by": "gui",
            "origin": "user",
            "priority": cleaned["priority"],
            "created_at": now_utc.isoformat(),
            "created_at_local": now_local.strftime("%A %b %d, %I:%M %p"),
            "enabled": 1,
            "completed": 0,
            "last_run": None,
            "cron": None,
            "run_at": None,
            "run_at_local": None,
        }
        self._apply_schedule_when(row, cleaned["when"])
        return row

    def _apply_schedule_when(self, row: dict, when: str) -> None:
        recurring = parse_recurring_time(when)
        if recurring:
            cron, _label = recurring
            row["schedule_type"] = "recurring"
            row["cron"] = cron
            row["run_at"] = None
            row["run_at_local"] = None
            row["completed"] = 0
            return

        parsed = parse_human_time(when)
        if not parsed:
            raise ValueError(
                "Cannot create a one-time reminder without a time. "
                "Use 'in 30 minutes', 'in 2 hours', or 'tomorrow 3pm'."
            )
        row["schedule_type"] = "once"
        row["cron"] = None
        row["run_at"] = parsed.isoformat()
        row["run_at_local"] = parsed.astimezone().strftime("%A %b %d, %I:%M %p")
        row["completed"] = 0

    def _insert_schedule_row(self, conn: sqlite3.Connection, row: dict) -> None:
        columns = [
            "id", "task", "created_by", "origin", "priority",
            "created_at", "created_at_local", "enabled", "schedule_type",
            "cron", "run_at", "run_at_local", "completed", "last_run",
        ]
        conn.execute(
            f"INSERT INTO schedules ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            [row.get(column) for column in columns],
        )

    def _schedule_snapshots_equal(self, before: list[dict], after: list[dict]) -> bool:
        def normalize(rows: list[dict]) -> list[dict]:
            columns = [
                "id", "task", "created_by", "origin", "priority",
                "created_at", "created_at_local", "enabled", "schedule_type",
                "cron", "run_at", "run_at_local", "completed", "last_run",
            ]
            normalized = []
            for row in rows:
                normalized.append({column: row.get(column) for column in columns})
            return sorted(normalized, key=lambda row: str(row.get("id") or ""))
        return normalize(before) == normalize(after)

    def _format_task(self, row: sqlite3.Row | dict) -> dict:
        data = dict(row)
        return {
            "id": data.get("id"),
            "description": data.get("description") or "",
            "list": data.get("list") or "Daily",
            "completed": bool(data.get("completed")),
            "created_at": data.get("created_at") or "",
            "completed_at": data.get("completed_at") or "",
            "short_description": self._short_text(data.get("description") or "", 140),
        }

    def _clean_task_insert(self, fields: dict) -> dict:
        if not isinstance(fields, dict):
            raise ValueError("Task fields must be an object.")
        allowed = {"description", "list"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unknown task field: {sorted(unknown)[0]}")
        description = self._clean_db_text(
            fields.get("description"),
            "Task description",
            max_len=2000,
        )
        if not description.strip():
            raise ValueError("Task description cannot be empty.")
        list_name = self._clean_optional_db_text(
            fields.get("list", "Daily"),
            "Task list",
            max_len=120,
        ).strip() or "Daily"
        return {"description": description, "list": list_name}

    def _clean_task_update(self, changes: dict, before: dict) -> dict:
        if not isinstance(changes, dict):
            raise ValueError("Task changes must be an object.")
        allowed = {"description", "list", "completed"}
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"Unknown task field: {sorted(unknown)[0]}")

        cleaned: dict[str, Any] = {}
        if "description" in changes:
            description = self._clean_db_text(
                changes.get("description"),
                "Task description",
                max_len=2000,
            )
            if not description.strip():
                raise ValueError("Task description cannot be empty.")
            if description != (before.get("description") or ""):
                cleaned["description"] = description

        if "list" in changes:
            list_name = self._clean_optional_db_text(
                changes.get("list"),
                "Task list",
                max_len=120,
            ).strip() or "Daily"
            if list_name != (before.get("list") or "Daily"):
                cleaned["list"] = list_name

        if "completed" in changes:
            completed = self._clean_task_bool(changes.get("completed"), "Task completed")
            before_completed = bool(before.get("completed"))
            if completed != before_completed:
                cleaned["completed"] = 1 if completed else 0
                cleaned["completed_at"] = datetime.now(timezone.utc).isoformat() if completed else None

        return cleaned

    def _clean_task_snapshot(self, tasks: list[dict], current: dict[int, dict]) -> list[dict]:
        cleaned: list[dict] = []
        seen_ids: set[int] = set()
        now = datetime.now(timezone.utc).isoformat()
        for raw in tasks:
            if not isinstance(raw, dict):
                raise ValueError("Task rows must be objects.")
            description = self._clean_db_text(
                raw.get("description"),
                "Task description",
                max_len=2000,
            )
            if not description.strip():
                raise ValueError("Task description cannot be empty.")
            list_name = self._clean_optional_db_text(
                raw.get("list", "Daily"),
                "Task list",
                max_len=120,
            ).strip() or "Daily"
            completed = self._clean_task_bool(raw.get("completed", False), "Task completed")

            task_id = raw.get("id")
            existing = None
            if task_id not in (None, ""):
                try:
                    task_id = int(task_id)
                except (TypeError, ValueError):
                    raise ValueError("Task ID must be a number.")
                if task_id <= 0:
                    raise ValueError("Task ID must be positive.")
                if task_id in seen_ids:
                    raise ValueError("Task IDs must be unique.")
                seen_ids.add(task_id)
                existing = current.get(task_id)
            else:
                task_id = None

            was_completed = bool(existing.get("completed")) if existing else False
            created_at = existing.get("created_at") if existing else None
            completed_at = existing.get("completed_at") if existing else None
            if not created_at:
                created_at = now
            if completed and not was_completed:
                completed_at = now
            elif not completed:
                completed_at = None

            cleaned.append({
                "id": task_id,
                "description": description,
                "list": list_name,
                "completed": 1 if completed else 0,
                "created_at": created_at,
                "completed_at": completed_at,
            })
        return cleaned

    def _task_snapshots_equal(self, before: list[dict], after: list[dict]) -> bool:
        def comparable(rows: list[dict]) -> list[dict]:
            items = [
                {
                    "id": row.get("id"),
                    "description": row.get("description") or "",
                    "list": row.get("list") or "Daily",
                    "completed": 1 if bool(row.get("completed")) else 0,
                }
                for row in rows
            ]
            return sorted(items, key=lambda row: (row["id"] is None, row["id"] or 0))
        return comparable(before) == comparable(after)

    def _clean_task_bool(self, value: Any, label: str) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise ValueError(f"{label} must be true or false.")

    @staticmethod
    def _short_text(value: str, limit: int) -> str:
        text = " ".join(str(value or "").split())
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 1)].rstrip() + "…"

    def _restore_table_before_image(self, conn: sqlite3.Connection,
                                    table: str, before: Any) -> int:
        allowed_tables = {"memories", "journal_entries", "resident_lanterns", "identity", "tasks", "schedules"}
        if table not in allowed_tables:
            raise ValueError(f"Unsupported undo table: {table}")
        if before is None:
            return 0

        rows = before if isinstance(before, list) else [before]
        table_columns = self._table_columns(conn, table)
        restored = 0
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Undo row is malformed.")
            if not row:
                continue
            columns = [column for column in row.keys() if column in table_columns]
            if not columns:
                continue
            placeholders = ", ".join("?" for _ in columns)
            names = ", ".join(f'"{column}"' for column in columns)
            values = [row[column] for column in columns]
            conn.execute(
                f"INSERT OR REPLACE INTO {table} ({names}) VALUES ({placeholders})",
                values,
            )
            restored += 1
        return restored

    def _delete_table_rows_for_undo(self, conn: sqlite3.Connection,
                                    table: str, where: dict[str, Any]) -> int:
        allowed_tables = {"memories", "journal_entries", "resident_lanterns", "identity", "tasks", "schedules"}
        if table not in allowed_tables:
            raise ValueError(f"Unsupported undo table: {table}")
        if not isinstance(where, dict) or not where:
            return 0
        if where == {"__all__": True} and table in {"tasks", "schedules"}:
            cur = conn.execute(f"DELETE FROM {table}")
            return cur.rowcount
        if "__all__" in where:
            raise ValueError("Whole-table undo is not supported for this table.")
        table_columns = self._table_columns(conn, table)
        conditions = []
        values = []
        for column, value in where.items():
            if column not in table_columns:
                raise ValueError(f"Unsupported undo column: {column}")
            conditions.append(f'"{column}" = ?')
            values.append(value)
        cur = conn.execute(
            f"DELETE FROM {table} WHERE {' AND '.join(conditions)}",
            values,
        )
        return cur.rowcount

    def _empty_memory_page(self, persona: str, view: str, kind: str, page: int,
                           page_size: int, db_path: Path, scope: str = "all") -> dict:
        return {
            "ok": True,
            "persona": persona,
            "view": view,
            "kind": kind,
            "scope": scope,
            "page": page,
            "page_size": page_size,
            "total": 0,
            "has_more": False,
            "items": [],
            "db_path": _safe_rel(db_path, self.root),
            "shared": self._memory_journal_db_is_shared(persona),
        }

    def _empty_journal_page(self, persona: str, view: str, entry_type: str,
                            page: int, page_size: int, db_path: Path) -> dict:
        return {
            "ok": True,
            "persona": persona,
            "view": view,
            "entry_type": entry_type,
            "page": page,
            "page_size": page_size,
            "total": 0,
            "has_more": False,
            "items": [],
            "db_path": _safe_rel(db_path, self.root),
            "shared": self._memory_journal_db_is_shared(persona),
        }

    def _table_columns(self, conn: sqlite3.Connection, table: str) -> set[str]:
        try:
            rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        except sqlite3.Error:
            return set()
        return {row[1] for row in rows}

    def _memory_select_sql(self, columns: set[str]) -> str:
        required = [
            "id", "text", "tags", "type", "importance", "retrieval_count",
            "last_accessed", "supersedes", "journal_file", "date",
        ]
        optional = ["status", "confidence", "source", "last_confirmed", "time_sensitive", "valid_until", "resident_id"]
        parts = [name if name in columns else f"NULL AS {name}" for name in required + optional]
        return ", ".join(parts)

    def _journal_select_sql(self, columns: set[str]) -> str:
        fields = [
            "id", "author", "title", "entry_type", "content",
            "why_it_mattered", "search_summary", "summary_needs_review",
            "tags", "importance", "pinned", "resolved", "date",
        ]
        parts = [name if name in columns else f"NULL AS {name}" for name in fields]
        return ", ".join(parts)

    def _core_anchor_select_sql(self, columns: set[str]) -> str:
        fields = ["id", "title", "sections", "created_at", "last_updated"]
        parts = [name if name in columns else f"NULL AS {name}" for name in fields]
        return ", ".join(parts)

    def _memory_view_where(self, view: str, kind: str, columns: set[str],
                           resident_id: str | None = None) -> tuple[str, tuple]:
        filters = []
        params: list[Any] = []
        if view == "archived":
            if "status" not in columns:
                return "WHERE 0", ()
            filters.append("status = 'archived'")
        elif "status" in columns:
            filters.append("(status IS NULL OR status != 'archived')")

        if kind != "all":
            if "type" not in columns:
                return "WHERE 0", ()
            if kind == "fact":
                # "Facts" = every real memory. Imported/MCP memories use richer
                # types (personal, milestone, achievement, ...); only journal
                # mirrors and session logs are excluded.
                filters.append("(type IS NULL OR type NOT IN ('journal', 'session_log'))")
            else:
                filters.append(f"type = '{kind}'")

        if resident_id:
            if "resident_id" not in columns:
                return "WHERE 0", ()
            filters.append("LOWER(TRIM(resident_id)) = ?")
            params.append(resident_id)

        if "supersedes" in columns:
            filters.append(
                "id NOT IN "
                "(SELECT supersedes FROM memories WHERE supersedes IS NOT NULL)"
            )
        return (f"WHERE {' AND '.join(filters)}" if filters else ""), tuple(params)

    def _journal_where(self, view: str, entry_type: str,
                       columns: set[str]) -> tuple[str, tuple]:
        filters = []
        params: list[Any] = []
        if view == "active" and "resolved" in columns:
            filters.append("(resolved IS NULL OR resolved = 0)")
        elif view == "resolved":
            if "resolved" not in columns:
                return "WHERE 0", ()
            filters.append("resolved = 1")
        if entry_type != "all":
            if "entry_type" not in columns:
                return "WHERE 0", ()
            filters.append("entry_type = ?")
            params.append(entry_type)
        return (f"WHERE {' AND '.join(filters)}" if filters else ""), tuple(params)

    def _decode_tags(self, value: Any) -> list[str]:
        if not value:
            return []
        if isinstance(value, list):
            return [str(item) for item in value if str(item)]
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return []
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item)]
        return []

    def _memory_history_index(self, rows: list[dict]) -> dict[int, dict]:
        by_id = {row["id"]: row for row in rows}
        superseded_by = {
            row["supersedes"]: row["id"]
            for row in rows
            if row.get("supersedes")
        }
        index = {}
        for row in rows:
            count = 1
            cursor = row.get("supersedes")
            seen = {row["id"]}
            while cursor and cursor in by_id and cursor not in seen:
                seen.add(cursor)
                count += 1
                cursor = by_id[cursor].get("supersedes")
            index[row["id"]] = {
                "version_count": count,
                "supersedes": row.get("supersedes"),
                "replaced_by": superseded_by.get(row["id"]),
            }
        return index

    def _hydrate_memory_detail_rows(self, db_path: Path, rows: list[dict]) -> list[dict]:
        journal_ids = {
            self._journal_entry_id(row.get("journal_file"))
            for row in rows
            if row.get("type") == "journal" and row.get("journal_file")
        }
        journal_ids.discard(None)
        if not journal_ids:
            return rows

        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                if not self._table_columns(conn, "journal_entries"):
                    return rows
                placeholders = ", ".join("?" for _ in journal_ids)
                entries = {
                    row["id"]: dict(row)
                    for row in conn.execute(
                        f"SELECT * FROM journal_entries WHERE id IN ({placeholders})",
                        tuple(journal_ids),
                    ).fetchall()
                }
        except (sqlite3.Error, OSError):
            return rows

        hydrated = []
        for row in rows:
            copy = dict(row)
            entry_id = self._journal_entry_id(copy.get("journal_file"))
            entry = entries.get(entry_id)
            if entry and entry.get("content"):
                copy["text"] = self._format_journal_memory_detail(entry)
                copy["detail_source"] = "journal_entry"
            hydrated.append(copy)
        return hydrated

    def _journal_entry_id(self, journal_file: str | None) -> str | None:
        if not journal_file:
            return None
        return Path(str(journal_file)).stem or None

    def _format_journal_memory_detail(self, entry: dict) -> str:
        parts = []
        title = entry.get("title")
        if title:
            parts.append(str(title).strip())
        content = entry.get("content")
        if content:
            parts.append(str(content).strip())
        why = entry.get("why_it_mattered")
        if why:
            parts.append(f"Why it mattered: {str(why).strip()}")
        return "\n\n".join(part for part in parts if part)

    def _format_journal_entry(self, row: dict, detail: bool) -> dict:
        content = row.get("content") or ""
        why = row.get("why_it_mattered") or ""
        date = row.get("date") or ""
        age_hours = self._hours_since(date)
        resolved = row.get("resolved")
        pinned = row.get("pinned")
        review = row.get("summary_needs_review")
        status = "resolved" if resolved else "active"
        if resolved is None and (row.get("entry_type") or "") not in ("open_thread", "follow_up"):
            status = "reference"
        return {
            "id": row.get("id") or "",
            "author": row.get("author") or "",
            "title": row.get("title") or self._journal_fallback_title(row),
            "entry_type": row.get("entry_type") or "entry",
            "content": content if detail else "",
            "preview": content[:260] + ("..." if len(content) > 260 else ""),
            "why_it_mattered": why if detail else "",
            "why_preview": why[:180] + ("..." if len(why) > 180 else ""),
            "search_summary": row.get("search_summary") if detail else "",
            "summary_needs_review": bool(review) if review is not None else False,
            "tags": self._decode_tags(row.get("tags")),
            "importance": row.get("importance"),
            "pinned": bool(pinned) if pinned is not None else False,
            "resolved": bool(resolved) if resolved is not None else None,
            "status": status,
            "date": date,
            "date_display": str(date)[:10] if date else "unknown",
            "age_label": self._age_label(age_hours),
        }

    def _journal_fallback_title(self, row: dict) -> str:
        entry_type = str(row.get("entry_type") or "entry").replace("_", " ").title()
        content = str(row.get("content") or "").strip()
        first_line = next((line.strip() for line in content.splitlines() if line.strip()), "")
        return first_line[:80] if first_line else entry_type

    def _empty_core_anchor(self, anchor_id: str) -> dict:
        titles = {
            "_self": "Who I Am",
            "_user": "About My Human",
            "_relationship": "Our Relationship",
        }
        return {
            "id": anchor_id,
            "title": titles.get(anchor_id, anchor_id),
            "sections": [],
            "empty": True,
            "created_at": "",
            "created_at_display": "unknown",
            "last_updated": "",
            "last_updated_display": "unknown",
            "age_label": "unknown age",
        }

    def _format_core_anchor(self, row: dict) -> dict:
        raw_sections = row.get("sections") or "{}"
        try:
            sections = json.loads(raw_sections) if isinstance(raw_sections, str) else raw_sections
        except (TypeError, ValueError):
            sections = {}
        if not isinstance(sections, dict):
            sections = {}
        section_items = [
            {
                "key": str(key),
                "label": self._core_section_label(str(key)),
                "value": str(value or ""),
            }
            for key, value in sections.items()
        ]
        updated = row.get("last_updated") or row.get("created_at") or ""
        age_hours = self._hours_since(updated)
        return {
            "id": row.get("id") or "",
            "title": row.get("title") or self._empty_core_anchor(row.get("id") or "")["title"],
            "sections": section_items,
            "empty": not any(item["value"].strip() for item in section_items),
            "created_at": row.get("created_at") or "",
            "created_at_display": self._format_timestamp(row.get("created_at") or ""),
            "last_updated": row.get("last_updated") or "",
            "last_updated_display": self._format_timestamp(row.get("last_updated") or ""),
            "age_label": self._age_label(age_hours),
        }

    def _core_section_label(self, key: str) -> str:
        labels = {
            "what_theyre_like": "What They're Like",
            "how_they_communicate": "How They Communicate",
            "their_preferences": "Their Preferences",
            "who_they_are": "Who They Are",
            "what_im_like": "What I'm Like",
            "what_im_working_on": "What I'm Working On",
            "who_i_am": "Who I Am",
            "my_preferences": "My Preferences",
            "how_i_present_myself": "How I Present Myself",
            "how_we_relate": "How We Relate",
            "our_dynamic": "Our Dynamic",
            "shared_context": "Shared Context",
            "boundaries_or_norms": "Boundaries Or Norms",
            "extra_notes": "Extra Notes",
        }
        return labels.get(key, key.replace("_", " ").title())

    def _format_memory_item(self, row: dict, history: dict[int, dict]) -> dict:
        tags = self._decode_tags(row.get("tags"))
        text = row.get("text") or ""
        date = row.get("date") or ""
        age_hours = self._hours_since(date)
        hist = history.get(row.get("id"), {})
        return {
            "id": row.get("id"),
            "text": text,
            "preview": text[:240] + ("..." if len(text) > 240 else ""),
            "tags": tags,
            "type": row.get("type") or "fact",
            "importance": row.get("importance"),
            "date": date,
            "date_display": str(date)[:10] if date else "unknown",
            "age_label": self._age_label(age_hours),
            "status": row.get("status") or "legacy",
            "confidence": row.get("confidence") or "",
            "source": row.get("source") or "",
            "resident_id": normalize_resident_id(row.get("resident_id")),
            "journal_file": row.get("journal_file") or "",
            "detail_source": row.get("detail_source") or "",
            "retrieval_count": row.get("retrieval_count"),
            "last_accessed": row.get("last_accessed") or "",
            "last_confirmed": row.get("last_confirmed") or "",
            "time_sensitive": bool(row.get("time_sensitive")) if row.get("time_sensitive") is not None else False,
            "valid_until": row.get("valid_until") or "",
            "supersedes": hist.get("supersedes"),
            "replaced_by": hist.get("replaced_by"),
            "version_count": hist.get("version_count", 1),
            "has_history": hist.get("version_count", 1) > 1,
        }

    def _empty_garden_summary(self, persona: str, db_path: Path) -> dict:
        return {
            "ok": True,
            "persona": persona,
            "width": GARDEN_WIDTH,
            "height": GARDEN_HEIGHT,
            "plant_count": 0,
            "wilted_count": 0,
            "needs_water_count": 0,
            "plants": [],
            "grid": [
                [
                    {
                        "x": x,
                        "y": y,
                        "emoji": GARDEN_EMPTY,
                        "empty": True,
                        "tooltip": f"Empty plot ({x}, {y})",
                    }
                    for x in range(GARDEN_WIDTH)
                ]
                for y in range(GARDEN_HEIGHT)
            ],
            "db_path": _safe_rel(db_path, self.root),
        }

    def _format_garden_plant(self, row: dict) -> dict:
        x = int(row.get("x") or 0)
        y = int(row.get("y") or 0)
        growth = self._safe_float(row.get("growth"), 0.0)
        health = self._safe_float(row.get("health"), 1.0)
        stage = self._garden_stage(growth, health)
        can_water = self._garden_can_water(row.get("last_watered"))
        memory_text = row.get("memory_text") or ""
        name = row.get("name") or ""
        emoji = self._garden_emoji(stage, row.get("bloom_emoji"))
        return {
            "x": x,
            "y": y,
            "emoji": emoji,
            "empty": False,
            "name": name,
            "species": row.get("species") or "wildflower",
            "stage": stage,
            "growth": growth,
            "health": health,
            "memory_id": row.get("memory_id"),
            "memory_preview": memory_text[:180] + ("..." if len(memory_text) > 180 else ""),
            "can_water": can_water,
            "tooltip": self._garden_tooltip(x, y, name, stage, row.get("memory_id"), memory_text, can_water),
        }

    def _garden_stage(self, growth: float, health: float) -> str:
        if health < 0.3:
            return "Wilted"
        if growth < 1.0:
            return "Seedling"
        if growth < 1.7:
            return "Sprout"
        if growth < 2.0:
            return "Shimmering"
        return "Bloomed"

    def _garden_emoji(self, stage: str, bloom_emoji: Any) -> str:
        if stage == "Wilted":
            return GARDEN_WILTED
        if stage == "Seedling":
            return GARDEN_SEEDLING
        if stage == "Sprout":
            return GARDEN_SPROUT
        if stage == "Shimmering":
            return GARDEN_SHIMMER
        return str(bloom_emoji or GARDEN_SHIMMER)

    def _garden_can_water(self, last_watered: Any) -> bool:
        if not last_watered:
            return True
        try:
            dt = datetime.fromisoformat(str(last_watered).replace(" ", "T"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - dt).total_seconds() > 8 * 3600
        except (TypeError, ValueError):
            return True

    def _garden_tooltip(self, x: int, y: int, name: str, stage: str,
                        memory_id: Any, memory_text: str, can_water: bool) -> str:
        title = name or f"Plant at ({x}, {y})"
        lines = [title, f"Stage: {stage}"]
        if memory_id:
            lines.append(f"Memory #{memory_id}")
        if memory_text:
            lines.append(memory_text[:300] + ("..." if len(memory_text) > 300 else ""))
        lines.append("Can water now" if can_water else "Recently watered")
        return "\n".join(lines)

    def _safe_float(self, value: Any, fallback: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return fallback

    def _paintings_dir(self, persona: str) -> Path:
        config = self._merged_config_for(persona)
        self._apply_persona_defaults(config, persona)
        paths = config.get("paths", {})
        raw_path = paths.get("paintings")
        if raw_path:
            path = Path(raw_path)
            if not path.is_absolute():
                path = (self.root / path).resolve()
            return path

        persona_path = Path(paths.get("persona") or self.personas_dir / persona / "persona.yaml")
        if not persona_path.is_absolute():
            persona_path = (self.personas_dir / persona / persona_path).resolve()
        if persona_path.suffix in (".yaml", ".yml", ".json"):
            persona_path = persona_path.parent
        return persona_path / "data" / "paintings"

    def _empty_paint_gallery(self, persona: str, paintings_dir: Path) -> dict:
        return {
            "ok": True,
            "persona": persona,
            "total": 0,
            "items": [],
            "paintings_dir": _safe_rel(paintings_dir, self.root),
        }

    def _format_painting_entry(self, persona: str, paintings_dir: Path, entry: dict) -> dict:
        title = str(entry.get("title") or entry.get("id") or "Untitled")
        caption = str(entry.get("caption") or "")
        image_path = self._resolve_painting_file(paintings_dir, entry.get("upscaled_path") or entry.get("true_path"))
        true_path = self._resolve_painting_file(paintings_dir, entry.get("true_path"))
        return {
            "id": str(entry.get("id") or ""),
            "title": title,
            "caption": caption,
            "date": str(entry.get("date") or ""),
            "intent": str(entry.get("intent") or ""),
            "width": entry.get("width") or 16,
            "height": entry.get("height") or 16,
            "colors_used": entry.get("colors_used") if isinstance(entry.get("colors_used"), list) else [],
            "image": self._image_data_uri(image_path),
            "image_path": _safe_rel(image_path, self.root) if image_path else "",
            "true_path": _safe_rel(true_path, self.root) if true_path else "",
            "tooltip": self._painting_tooltip(title, caption, entry),
            "persona": persona,
        }

    def _format_task_summary(self, row: sqlite3.Row) -> dict:
        description = str(row["description"] or "")
        short = description[:96] + ("..." if len(description) > 96 else "")
        return {
            "id": row["id"],
            "description": description,
            "short_description": short,
            "list": row["list"] or "Daily",
            "completed": bool(row["completed"]),
            "created_at": row["created_at"] or "",
        }

    def _resolve_painting_file(self, paintings_dir: Path, value: Any) -> Path | None:
        if not value:
            return None
        path = Path(str(value))
        if not path.is_absolute():
            path = paintings_dir / path
        try:
            resolved = path.resolve()
            resolved.relative_to(paintings_dir.resolve())
        except (OSError, ValueError):
            return None
        if resolved.suffix.lower() != ".png" or not resolved.exists():
            return None
        return resolved

    def _image_data_uri(self, path: Path | None) -> str:
        if not path:
            return ""
        try:
            data = base64.b64encode(path.read_bytes()).decode("ascii")
        except OSError:
            return ""
        return f"data:image/png;base64,{data}"

    def _painting_tooltip(self, title: str, caption: str, entry: dict) -> str:
        lines = [title]
        date = str(entry.get("date") or "")
        if date:
            lines.append(date[:10])
        if caption:
            lines.append(caption)
        intent = str(entry.get("intent") or "")
        if intent:
            lines.append(f"Intent: {intent}")
        return "\n".join(lines)

    def _read_core_anchor_row(self, db_path: Path, anchor_id: str) -> dict | None:
        if not db_path.exists():
            return None
        with closing(_connect_sqlite(db_path)) as conn:
            conn.row_factory = sqlite3.Row
            columns = self._table_columns(conn, "identity")
            if not columns:
                return None
            select_sql = self._core_anchor_select_sql(columns)
            row = conn.execute(
                f"SELECT {select_sql} FROM identity WHERE id = ?",
                (anchor_id,),
            ).fetchone()
            return dict(row) if row else None

    def _read_lantern_row(self, db_path: Path, persona: str) -> dict | None:
        if not db_path.exists():
            return None
        try:
            with closing(_connect_sqlite(db_path)) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM resident_lanterns WHERE resident_id = ?",
                    (persona,),
                ).fetchone()
                return dict(row) if row else None
        except sqlite3.Error:
            return None

    def _hours_since(self, value: str) -> float | None:
        if not value:
            return None
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 3600)
        except (ValueError, TypeError):
            return None

    def _age_label(self, hours: float | None) -> str:
        if hours is None:
            return "unknown age"
        if hours < 1:
            minutes = max(0, int(hours * 60))
            return f"{minutes} min old"
        if hours < 48:
            return f"{int(hours)} hours old"
        return f"{int(hours // 24)} days old"

    def _format_timestamp(self, value: str) -> str:
        if not value:
            return "Unknown"
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            local = dt.astimezone()
            return local.strftime("%Y-%m-%d %H:%M")
        except (ValueError, TypeError):
            return str(value)

    def _base_persona_summary(self) -> dict:
        config = _load_yaml(self.base_config_path)
        return {
            "name": "__base__",
            "display_name": "Base Config",
            "provider": config.get("provider", {}).get("type", "local"),
            "model": config.get("provider", {}).get("model") or config.get("model", {}).get("model_file", ""),
            "is_base": True,
            "running": False,
        }

    def _persona_summary(self, name: str) -> dict:
        loaded = self.load_persona(name)
        summary = loaded["summary"]
        return {
            "name": name,
            "display_name": summary["display_name"],
            "provider": summary["provider_type"],
            "model": summary["model_display"],
            "is_base": False,
            "running": loaded["status"].get("running", False),
            "remote": bool(loaded.get("remote")),
        }

    def _load_identity(self, persona: str | None) -> dict:
        if persona:
            base = self.personas_dir / persona
        else:
            base = self.root
        for filename in ("persona.yaml", "persona.yml", "persona.json"):
            path = base / filename
            if path.exists():
                if path.suffix == ".json":
                    return json.loads(path.read_text(encoding="utf-8"))
                return _load_yaml(path)
        return {}

    def _identity_path(self, persona: str) -> str:
        base = self.root if persona == "__base__" else self.personas_dir / persona
        for filename in ("persona.yaml", "persona.yml", "persona.json"):
            path = base / filename
            if path.exists():
                return _safe_rel(path, self.root)
        return ""

    def _apply_persona_defaults(self, config: dict, name: str) -> None:
        persona_dir = self.personas_dir / name
        data_dir = persona_dir / "data"
        paths = config.setdefault("paths", {})
        paths.setdefault("database", str(data_dir / f"{name}.db"))
        paths.setdefault("telegram_chat_id", str(data_dir / "telegram_chat_id.txt"))

    def _build_summary(self, name: str, config: dict, identity: dict) -> dict:
        provider = config.get("provider", {})
        model_cfg = config.get("model", {})
        server_cfg = config.get("server", {})
        provider_type = provider.get("type", "local")
        provider_model = provider.get("model", "")
        identity_model = identity.get("model", "")
        model_file = model_cfg.get("model_file", "")
        model_display = identity_model or provider_model or Path(model_file).name or "not configured"
        provider_max_context = provider.get("max_context", "")
        local_max_context = model_cfg.get("max_context", "")
        tts_engine = self._tts_engine_summary()
        return {
            "display_name": identity.get("name") or ("Base Config" if name == "__base__" else name.title()),
            "user_name": identity.get("user_name", ""),
            "model_display": model_display,
            "provider_model": provider_model,
            "provider_type": provider_type,
            "base_url": provider.get("base_url", ""),
            "cache_ttl": provider.get("cache_ttl", "5m"),
            "cache_automatic": bool(provider.get("cache_automatic", False)),
            "cache_diagnostics": bool(provider.get("cache_diagnostics", False)),
            "max_context": provider_max_context,
            "provider_max_context": provider_max_context,
            "local_max_context": local_max_context,
            "model_file": model_cfg.get("model_file", ""),
            "mmproj_file": model_cfg.get("mmproj_file", ""),
            "server": {
                "llama_cpp_dir": server_cfg.get("llama_cpp_dir", ""),
                "models_dir": server_cfg.get("models_dir", ""),
                "host": server_cfg.get("host", "127.0.0.1"),
                "port": server_cfg.get("port", 8012),
                "gpu_layers": server_cfg.get("gpu_layers", -1),
                "flash_attention": server_cfg.get("flash_attention", True),
                "parallel": server_cfg.get("parallel", 1),
            },
            "max_response_tokens": model_cfg.get("max_response_tokens", ""),
            "temperature": model_cfg.get("temperature", config.get("model", {}).get("temperature", 0.7)),
            "frequency_penalty": model_cfg.get("frequency_penalty", ""),
            "presence_penalty": model_cfg.get("presence_penalty", ""),
            "top_p": model_cfg.get("top_p", ""),
            "top_k": model_cfg.get("top_k", ""),
            "reasoning": model_cfg.get("reasoning", False),
            "reasoning_effort": model_cfg.get("reasoning_effort", ""),
            "show_reasoning": model_cfg.get("show_reasoning", False),
            "max_tool_rounds": model_cfg.get("max_tool_rounds", ""),
            "context_budget": config.get("context_budget", {}),
            "heartbeat": config.get("heartbeat", {}),
            "tts": config.get("tts", {}),
            "tts_engine": tts_engine,
        }

    def _tts_engine_summary(self) -> dict:
        return {
            "engine": "Qwen3-TTS",
            "design_model": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "clone_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "backend_note": "Uses faster-qwen3-tts when installed; otherwise falls back to upstream qwen_tts.",
        }

    def _list_skills(self, config: dict) -> list[dict]:
        skills_dir = self.root / "skills"
        configured = config.get("skills", {})
        names = set(configured.keys())
        if skills_dir.exists():
            names.update(
                p.stem for p in skills_dir.glob("*.py")
                if p.stem not in ("__init__", "base")
            )
        result = []
        for name in sorted(names):
            enabled = configured.get(name, {}).get("enabled", True)
            result.append({
                "name": name,
                "label": name.replace("_", " ").title(),
                "enabled": bool(enabled),
                "icon": SKILL_ICONS.get(name, name[:2].title()),
            })
        return result

    def _list_channels(self, config: dict) -> list[dict]:
        channels = config.get("channels", {})
        return [
            {
                "name": name,
                "label": name.replace("_", " ").title(),
                "enabled": bool(value.get("enabled", True)) if isinstance(value, dict) else bool(value),
            }
            for name, value in sorted(channels.items())
        ]

    def _read_status_file(self, persona: str) -> dict:
        if not persona or persona == "__base__":
            return {}
        path = self.personas_dir / persona / "data" / "status.json"
        try:
            status = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

        updated = status.get("updated_at")
        status["stale"] = False
        if updated:
            try:
                dt = datetime.fromisoformat(updated)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                status["stale"] = (
                    datetime.now(timezone.utc) - dt
                ).total_seconds() > STATUS_STALE_AFTER_SECONDS
            except ValueError:
                status["stale"] = True
        return status

    def _avatar_data_uri(self, persona: str) -> str:
        if not persona or persona == "__base__":
            return ""
        base = self.personas_dir / persona
        for ext, mime in ((".png", "image/png"), (".jpg", "image/jpeg"), (".jpeg", "image/jpeg")):
            path = base / f"avatar{ext}"
            if path.exists():
                data = base64.b64encode(path.read_bytes()).decode("ascii")
                return f"data:{mime};base64,{data}"
        return ""
