"""
Pulse - Proactive Local AI Companion Daemon

Gives your AI companion a heartbeat. Run this to start the daemon:
    python pulse.py
    python pulse.py --config custom_config.yaml

The daemon will:
1. Start llama-server with the configured model
2. Run heartbeat ticks on a schedule (default: every 30 min)
3. Execute scheduled tasks when they're due
4. Post to LoR and send desktop notifications
5. (If enabled) Run a Telegram bot for bidirectional chat

Ctrl+C to stop gracefully.
"""

import asyncio
import argparse
import json
import logging
import os
import re
import signal
import sqlite3
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

from core import yaml_loader
from core.engine import PulseEngine
from core.server import LlamaServer
from channels.toast import ToastChannel

# Configure logging — console + rotating file
_log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_log_datefmt = "%H:%M:%S"

logging.basicConfig(
    level=logging.INFO,
    format=_log_format,
    datefmt=_log_datefmt,
    stream=sys.stdout,
)

# File handler — set up after persona is resolved (see _setup_persona_logging)
from logging.handlers import RotatingFileHandler
_log_dir = Path(__file__).parent / "logs"
_log_dir.mkdir(exist_ok=True)

# Start with a shared pulse.log for pre-persona startup messages
_file_handler = RotatingFileHandler(
    _log_dir / "pulse.log", maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
)
_file_handler.setFormatter(logging.Formatter(_log_format, datefmt=_log_datefmt))
_file_handler.setLevel(logging.INFO)
logging.getLogger().addHandler(_file_handler)


def _setup_persona_logging(persona_name: str):
    """Switch file logging to a per-persona log file (e.g. logs/nova.log)."""
    global _file_handler
    root = logging.getLogger()
    root.removeHandler(_file_handler)
    _file_handler.close()

    _file_handler = RotatingFileHandler(
        _log_dir / f"{persona_name}.log",
        maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    _file_handler.setFormatter(logging.Formatter(_log_format, datefmt=_log_datefmt))
    _file_handler.setLevel(logging.INFO)
    root.addHandler(_file_handler)
    logger.info(f"Logging to logs/{persona_name}.log")

logger = logging.getLogger("pulse")

PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "bedrock": "AWS_BEARER_TOKEN_BEDROCK",
}

# Silence noisy HTTP request logs (httpx logs every Telegram poll)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)  # huggingface_hub's client (model downloads)


def load_config(path: str) -> dict:
    """Load configuration from YAML file. Duplicate top-level keys are an error."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml_loader.safe_load(f)
    except FileNotFoundError:
        logger.error(f"Config file not found: {path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        logger.error(f"Invalid YAML in config: {e}")
        sys.exit(1)


def deep_merge(base: dict, overlay: dict) -> dict:
    """Recursively merge overlay into base. Overlay values win on conflict.

    Dicts merge recursively; everything else (strings, lists, numbers)
    is replaced outright by the overlay value.
    """
    merged = base.copy()
    for key, value in overlay.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_persona(config: dict, persona_name: str | None, pulse_root: Path) -> dict:
    """Load and merge a persona's config overlay if one is active.

    Resolution order:
    1. --persona CLI flag (explicit)
    2. active_persona key in base config (default)
    3. None — no persona, use base config as-is

    Returns the merged config.
    """
    name = persona_name or config.get("active_persona")
    if not name:
        return config

    persona_dir = pulse_root / "personas" / name
    if not persona_dir.is_dir():
        logger.error(f"Persona directory not found: {persona_dir}")
        sys.exit(1)

    logger.info(f"Active persona: {name} ({persona_dir})")

    # Load persona's .env if it exists (persona-specific API keys, etc.)
    persona_env = persona_dir / ".env"
    if persona_env.exists():
        load_dotenv(persona_env, override=True)
        logger.info(f"  Loaded persona .env: {persona_env}")

    # Load and merge persona config overlay
    persona_config_path = persona_dir / "config.yaml"
    persona_config = {}
    if persona_config_path.exists():
        persona_config = load_config(str(persona_config_path))
        config = deep_merge(config, persona_config)
        logger.info(f"  Merged persona config: {persona_config_path}")

    # Auto-default data paths to persona directory.
    # Any path not explicitly set in the persona's config.yaml gets
    # pointed to personas/<name>/data/ — zero config for new personas.
    persona_data = persona_dir / "data"
    persona_paths = persona_config.get("paths", {})
    default_paths = {
        "memories": str(persona_data / "memories"),
        "journal": str(persona_data / "journal"),
        "tasks": str(persona_data / "tasks.json"),
        "dev_journal": str(persona_data / "dev_journal.json"),
        "schedules": str(persona_data / "schedules.json"),
        "conversation": str(persona_data / "conversation.json"),
        "conversation_archive": str(persona_data / "conversation_archive.jsonl"),
        "telegram_chat_id": str(persona_data / "telegram_chat_id.txt"),
        "telegram_outbox": str(persona_data / "telegram_outbox.json"),
        "action_log": str(persona_data / "action_log.json"),
        "usage": str(persona_data / "usage.json"),
        "paintings": str(persona_data / "paintings"),
        "garden": str(persona_data / "garden"),
        "status": str(persona_data / "status.json"),
        "shutdown_requested": str(persona_data / "shutdown_requested"),
    }
    config.setdefault("paths", {})
    for key, default in default_paths.items():
        if key not in persona_paths:
            config["paths"][key] = default

    # Auto-set persona identity path (.yaml preferred over .json)
    persona_yaml = persona_dir / "persona.yaml"
    persona_json = persona_dir / "persona.json"
    persona_identity = persona_yaml if persona_yaml.exists() else persona_json
    if persona_identity.exists():
        config["paths"]["persona"] = str(persona_identity)
        logger.info(f"  Using persona identity: {persona_identity}")

    # Store persona metadata for skills/context that need it
    config["_persona_name"] = name
    config["_persona_dir"] = str(persona_dir)

    # Database path — per-persona SQLite file
    config["paths"]["database"] = str(persona_data / f"{name}.db")

    # Shared database — if memories path points outside persona data dir,
    # a shared.db lives alongside the shared memory files (Claude personas).
    memories_path = Path(config["paths"].get("memories", ""))
    if memories_path.is_absolute() and not str(memories_path).startswith(str(persona_data)):
        shared_db = memories_path / "shared.db"
        if shared_db.exists():
            config["paths"]["shared_database"] = str(shared_db)
            logger.info(f"  Shared database: {shared_db}")

    return config


def apply_host_overlay(config: dict, pulse_root: Path) -> dict:
    """Merge the optional machine-level host.yaml over the resolved config.

    host.yaml (git-ignored, next to pulse.py) says what *this machine* can't do,
    regardless of persona — e.g. a headless server disabling toast and TTS.
    No file → config unchanged.
    """
    host_path = pulse_root / "host.yaml"
    if not host_path.exists():
        return config
    host_config = load_config(str(host_path)) or {}
    logger.info(f"Merged host overlay: {host_path}")
    return deep_merge(config, host_config)


def check_not_remote(config: dict, local_anyway: bool = False) -> None:
    """Refuse to run a persona that lives on a remote host (designs/remote_host.md §5.3).

    personas/<p>/remote.json marks the PC copy as a backup of a persona that
    runs on the home server. Starting the backup would poll the same Telegram
    bot as the real one, and the two would keep knocking each other off.
    The box never has the marker, so this is a no-op there.
    """
    persona_dir = config.get("_persona_dir")
    if not persona_dir or local_anyway:
        return
    marker = Path(persona_dir) / "remote.json"
    if not marker.is_file():
        return
    host = "the remote host"
    try:
        host = json.loads(marker.read_text(encoding="utf-8")).get("host") or host
    except (OSError, ValueError):
        pass
    name = config.get("_persona_name")
    logger.error(f"{name} lives on {host}; this folder is only a backup copy.")
    logger.error(f"Start {name} there instead: remote.bat start {name}")
    logger.error("(To run this copy here anyway, pass --local-anyway. Stop the remote one first.)")
    sys.exit(2)


_WINDOWS_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


def check_paths_portable(config: dict) -> None:
    """Refuse to start on Linux/macOS when configured paths are Windows drive paths.

    Catches persona configs copied from a Windows PC without their paths
    rewritten — otherwise Pulse would quietly create a fresh empty
    "D:/Claude/memories" folder relative to the working directory.
    """
    if os.name == "nt":
        return
    bad = {
        key: value for key, value in (config.get("paths") or {}).items()
        if isinstance(value, str) and _WINDOWS_DRIVE_PATH.match(value)
    }
    if bad:
        for key, value in bad.items():
            logger.error(f"  paths.{key} is a Windows path on this machine: {value}")
        logger.error("Rewrite these paths in the persona's config.yaml, then start again.")
        sys.exit(1)


async def main(config_path: str, persona_name: str | None = None, local_anyway: bool = False):
    """Initialize and run the Pulse daemon."""
    logger.info("=" * 50)
    logger.info("  Pulse - Proactive Local AI Companion")
    logger.info("=" * 50)

    # Load .env secrets, then config
    load_dotenv()
    config = load_config(config_path)
    logger.info(f"Config loaded from: {config_path}")

    # Inject pulse root directory for dev skill and engine
    pulse_root = Path(__file__).parent.resolve()
    config["_pulse_root"] = str(pulse_root)

    # Resolve persona overlay (merges persona config over base)
    config = resolve_persona(config, persona_name, pulse_root)
    check_not_remote(config, local_anyway)
    config = apply_host_overlay(config, pulse_root)
    check_paths_portable(config)

    from core.runtime_status import RuntimeStatus
    runtime_status = RuntimeStatus(config)
    runtime_status.clear_shutdown_request()
    runtime_status.write("starting", True)
    config["_runtime_status"] = runtime_status

    # Switch to per-persona log file now that we know who we are
    active_persona = config.get("_persona_name")
    if active_persona:
        _setup_persona_logging(active_persona)

    # Inject secrets from environment (after persona .env may have loaded)
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if tg_token:
        config.setdefault("channels", {}).setdefault("telegram", {})["bot_token"] = tg_token

    # Open per-persona database (SQLite)
    db = None
    shared_db = None
    db_path = config.get("paths", {}).get("database")
    if db_path:
        from core.db import PulseDatabase
        from core.legacy_archive import (
            ensure_legacy_archive_tables,
            migrate_legacy_database,
        )
        db = PulseDatabase(Path(db_path))
        config["_db"] = db
        ensure_legacy_archive_tables(db.conn)
        db.conn.commit()
        legacy_path_value = str(config.get("paths", {}).get("legacy_db") or "").strip()
        legacy_path = Path(legacy_path_value) if legacy_path_value else Path(db_path).with_name("legacy.db")
        if not legacy_path.is_absolute():
            legacy_path = (pulse_root / legacy_path).resolve()
        try:
            migration = migrate_legacy_database(
                db.conn,
                legacy_path if legacy_path.is_file() else None,
            )
            db.conn.commit()
            if migration.get("migrated"):
                logger.info(
                    "Migrated standalone legacy archive into persona DB: "
                    f"{migration['session_count']} sessions, "
                    f"{migration['message_count']} messages"
                )
        except (OSError, sqlite3.Error) as exc:
            db.conn.rollback()
            logger.warning(f"Could not migrate standalone conversation archive: {exc}")

        # Shared database for Claude personas (memories/journals)
        shared_db_path = config.get("paths", {}).get("shared_database")
        if shared_db_path:
            shared_db = PulseDatabase(Path(shared_db_path))
            config["_shared_db"] = shared_db
        else:
            config["_shared_db"] = db  # local personas: shared == persona DB

    # Load embedding model BEFORE llama-server — PyTorch's c10.dll can conflict
    # with CUDA DLLs on Windows if loaded after another CUDA process starts.
    # The model is tiny (22MB, CPU-only) and used for memory/journal search.
    # Always local regardless of provider — embeddings power memory dedup & search.
    from core.context import load_embedding_model
    load_embedding_model()

    # Resolve LLM provider
    provider_config = config.get("provider", {})
    provider_type = provider_config.get("type", "local")
    server = None
    endpoint = None
    api_key = ""

    if provider_type == "local":
        # Local llama.cpp — start and manage the server process
        server = LlamaServer(config)
        runtime_status.write("starting_llm_server", True)
        try:
            server_started = await server.start()
        except Exception as e:
            logger.exception(f"Unexpected error while starting llama-server: {e}")
            runtime_status.write_stopped(last_error=f"llama-server startup error: {e}")
            sys.exit(1)
        if not server_started:
            logger.error("Failed to start llama-server. Exiting.")
            runtime_status.write_stopped(last_error="Failed to start llama-server")
            sys.exit(1)
        endpoint = server.endpoint
    else:
        # Cloud API — resolve endpoint and key, no server needed
        api_key_env = provider_config.get("api_key_env", "") or PROVIDER_KEY_ENV.get(provider_type, "")
        api_key = os.getenv(api_key_env, "") if api_key_env else ""
        if not api_key:
            logger.error(
                f"Provider '{provider_type}' requires an API key. "
                f"Set {api_key_env or 'provider.api_key_env'} in .env"
            )
            runtime_status.write_stopped(last_error=f"Missing API key: {api_key_env or 'provider.api_key_env'}")
            sys.exit(1)

        # Default base URLs per provider (override with provider.base_url)
        default_urls = {
            "openai": "https://api.openai.com/v1",
            "openrouter": "https://openrouter.ai/api/v1",
            "anthropic": "https://api.anthropic.com/v1",
        }
        endpoint = (
            provider_config.get("base_url")
            or default_urls.get(provider_type, "")
        )
        if not endpoint:
            logger.error(
                f"No base_url for provider '{provider_type}'. "
                "Set provider.base_url in config.yaml"
            )
            runtime_status.write_stopped(last_error=f"No base_url for provider '{provider_type}'")
            sys.exit(1)

        model_name = provider_config.get("model", "")
        logger.info(f"Using cloud provider: {provider_type}")
        logger.info(f"  Endpoint: {endpoint}")
        logger.info(f"  Model: {model_name or '(default)'}")

    # Initialize channels
    channels = {}

    channel_config = config.get("channels", {})

    if channel_config.get("toast", {}).get("enabled", True):
        toast = ToastChannel(config)
        await toast.initialize()
        channels["toast"] = toast

    # Telegram — only if enabled and token provided
    telegram_channel = None
    tg_config = channel_config.get("telegram", {})
    if tg_config.get("enabled", False) and tg_config.get("bot_token", ""):
        try:
            from channels.telegram import TelegramChannel
            telegram_channel = TelegramChannel(config)
            # Retry up to 3 times — Telegram API can timeout on first try
            for attempt in range(1, 4):
                try:
                    await telegram_channel.initialize()
                    channels["telegram"] = telegram_channel
                    break
                except Exception as e:
                    if attempt < 3:
                        logger.warning(f"Telegram init attempt {attempt}/3 failed ({e}), retrying in 5s...")
                        await asyncio.sleep(5)
                    else:
                        logger.error(f"Telegram init failed after 3 attempts: {e}")
        except ImportError:
            logger.warning(
                "Telegram enabled but python-telegram-bot not installed.\n"
                "  pip install python-telegram-bot"
            )

    logger.info(f"Active channels: {', '.join(channels.keys()) or 'none'}")

    # Initialize skill registry (tool-calling for conversations)
    skill_registry = None
    try:
        from skills import SkillRegistry
        skill_registry = SkillRegistry(config)
    except Exception as e:
        logger.warning(f"Failed to load skill registry: {e}")

    if skill_registry:
        try:
            memory_skill = skill_registry.get_skill("memory")
            if memory_skill and hasattr(memory_skill, "recompute_missing_embeddings"):
                memory_skill.recompute_missing_embeddings(reason="startup")
        except Exception as e:
            logger.warning(f"Failed to repair missing memory embeddings: {e}")

    # Create engine (with skill registry and provider details)
    engine = PulseEngine(config, channels, skill_registry=skill_registry,
                         llm_endpoint=endpoint, api_key=api_key)

    # Inject the scheduler into the schedule skill (it needs engine's ScheduleManager)
    if skill_registry:
        schedule_skill = skill_registry.get_skill("schedule")
        if schedule_skill:
            schedule_skill.set_scheduler(engine.scheduler)

    # Connect Telegram to engine for bidirectional messaging
    if telegram_channel:
        telegram_channel.set_engine(engine)

    # The Pulse app (chat page and API). It needs the engine from the start.
    if channel_config.get("app", {}).get("enabled", False):
        try:
            from channels.app import AppChannel
            app_channel = AppChannel(config)
            app_channel.set_engine(engine)
            await app_channel.initialize()
            channels["app"] = app_channel
        except ImportError as e:
            logger.warning(f"The Pulse app needs starlette and uvicorn ({e}): pip install -r requirements.txt")
        except Exception as e:
            logger.error(f"The Pulse app couldn't start: {e}")

    # Handle graceful shutdown
    def signal_handler(sig, frame):
        logger.info("\nShutdown signal received...")
        engine.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        await engine.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        runtime_status.write("stopping", True)
        # Shutdown channels first
        for name, channel in channels.items():
            await channel.shutdown()
        # Free TTS model VRAM before llama-server finishes winding down,
        # so the LLM has extra headroom for in-flight inference. Then give
        # every other skill with a shutdown() hook (e.g. the MCP bridge's
        # server subprocesses) a chance to clean up.
        if engine.skill_registry:
            tts_skill = engine.skill_registry.get_skill("tts")
            if tts_skill and hasattr(tts_skill, "shutdown"):
                try:
                    tts_skill.shutdown()
                except Exception as e:
                    logger.warning(f"TTS shutdown failed: {e}")
            for skill_name, skill in engine.skill_registry.skills.items():
                if skill_name == "tts" or not hasattr(skill, "shutdown"):
                    continue
                try:
                    skill.shutdown()
                except Exception as e:
                    logger.warning(f"Skill '{skill_name}' shutdown failed: {e}")
        # Stop the server if we started one (waits for in-flight inference)
        if server:
            await server.stop()
        # Close databases
        if shared_db and shared_db is not db:
            shared_db.close()
        if db:
            db.close()
        runtime_status.shutdown_requested(consume=True)
        runtime_status.write_stopped()
        logger.info("Pulse stopped. Companion is sleeping.")


def pick_persona(pulse_root: Path) -> str | None:
    """Interactive persona picker — shown when no persona is specified."""
    personas_dir = pulse_root / "personas"
    if not personas_dir.is_dir():
        return None

    # Find persona directories (skip _template and hidden dirs)
    personas = []
    for d in sorted(personas_dir.iterdir()):
        if d.is_dir() and not d.name.startswith(("_", ".")):
            # Try to read the persona's display name (.yaml preferred)
            display_name = d.name
            persona_yaml = d / "persona.yaml"
            persona_json = d / "persona.json"
            persona_file = persona_yaml if persona_yaml.exists() else persona_json
            if persona_file.exists():
                try:
                    if persona_file.suffix in (".yaml", ".yml"):
                        import yaml
                        with open(persona_file, "r", encoding="utf-8") as f:
                            display_name = yaml.safe_load(f).get("name", d.name)
                    else:
                        import json
                        with open(persona_file, "r", encoding="utf-8") as f:
                            display_name = json.load(f).get("name", d.name)
                except Exception:
                    pass
            if (d / "remote.json").is_file():
                continue  # lives on the remote host: start it with remote.bat
            personas.append((d.name, display_name))

    if not personas:
        return None

    if len(personas) == 1:
        # Only one persona — use it automatically
        name, display = personas[0]
        print(f"  Found persona: {display} ({name})")
        return name

    print("  Available personas:\n")
    for i, (name, display) in enumerate(personas, 1):
        label = f"{display} ({name})" if display != name else name
        print(f"    {i}. {label}")
    print(f"    0. No persona (use base config)\n")

    while True:
        try:
            choice = input("  Pick a persona [1]: ").strip()
            if choice == "":
                return personas[0][0]  # default to first
            num = int(choice)
            if num == 0:
                return None
            if 1 <= num <= len(personas):
                return personas[num - 1][0]
        except (ValueError, EOFError):
            pass
        print(f"  Please enter 0-{len(personas)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pulse - AI companion heartbeat daemon")
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to config file (default: config.yaml)"
    )
    parser.add_argument(
        "--persona", "-p",
        default=None,
        help="Persona to activate (e.g. 'nova'). Overrides active_persona in config."
    )
    parser.add_argument(
        "--local-anyway",
        action="store_true",
        help="Run a persona here even though it's marked as living on a remote host (remote.json).",
    )
    args = parser.parse_args()

    persona = args.persona
    if persona is None:
        # Check if active_persona is set in config before prompting
        config_check = load_config(args.config)
        if not config_check.get("active_persona"):
            print()
            picked = pick_persona(Path(__file__).parent.resolve())
            if picked:
                persona = picked
                print()

    asyncio.run(main(args.config, persona_name=persona, local_anyway=args.local_anyway))
