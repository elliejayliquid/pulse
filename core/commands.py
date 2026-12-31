"""What the slash commands do, shared by every channel.

Each takes the engine and returns the text to show. Channels keep what is
theirs: reading the command, typing indicators, sending pictures.
"""

import asyncio
import logging

from core.llm_errors import classify_llm_error, describe_llm_error

logger = logging.getLogger(__name__)

NOT_CONNECTED = "Engine not connected yet."
HEARTBEAT_BUSY = "A heartbeat is already running — hang on a moment."

AWAY_MODE_HELP = {
    "always": "heartbeats keep their usual rhythm while you're away",
    "taper": "each unanswered heartbeat waits twice as long as the last",
    "once": "one heartbeat after you go quiet, then none until you write",
}


def _away_mode_text(engine) -> str:
    """'once (set by /heartbeat; config: always)' style summary for /status."""
    mode = engine.away_mode
    if engine._away_mode_override:
        return f"{mode} (set by /heartbeat; config: {engine._away_mode_config})"
    return mode


def heartbeat_line(engine) -> str:
    """One line on when the next heartbeat comes."""
    if getattr(engine, "_manual_quiet", False):
        return "paused (quiet mode)"
    if engine.heartbeat_waiting_for_human():
        return "waiting for your next message"
    line = f"every {engine.interval // 60}m"
    if engine._unanswered_heartbeats and engine.away_mode == "taper":
        line += f", tapering ({engine._unanswered_heartbeats} unanswered)"
    return line


def status(engine) -> str:
    if not engine:
        return NOT_CONNECTED
    active_schedules = engine.scheduler.list_active()
    quiet = getattr(engine, "_manual_quiet", False)
    lines = [
        "Pulse Status:",
        f"  Heartbeat: {heartbeat_line(engine)}",
        f"  Away mode: {_away_mode_text(engine)}",
        f"  Quiet mode: {'on — /quiet to resume' if quiet else 'off'}",
        f"  LLM server: {'connected' if engine.llm._available else 'disconnected'}",
        f"  Active schedules: {len(active_schedules)}",
    ]
    for s in active_schedules[:5]:
        lines.append(f"    - {s['task']} ({s.get('schedule_type', '?')})")
    return "\n".join(lines)


def heartbeat_setting(engine, word: str) -> str | None:
    """/heartbeat with a word after it: show or change the away mode.

    Returns None for a bare /heartbeat, which means "run one now".
    """
    if not engine:
        return NOT_CONNECTED
    word = word.strip().lower()
    if not word:
        return None
    if word in ("always", "taper", "once", "default", "reset"):
        mode = engine.set_away_mode(None if word in ("default", "reset") else word)
        suffix = " (until /heartbeat default)" if engine._away_mode_override else " (from config)"
        return f"Away mode: {mode}{suffix} — {AWAY_MODE_HELP[mode]}."
    if word in ("mode", "status", "help"):
        return (
            f"Away mode: {_away_mode_text(engine)} — {AWAY_MODE_HELP[engine.away_mode]}.\n\n"
            "/heartbeat — run one heartbeat now\n"
            "/heartbeat once | taper | always — change the away mode (kept across restarts)\n"
            "/heartbeat default — back to the config setting"
        )
    return (
        "I know: /heartbeat (run one now), /heartbeat once | taper | always, "
        "/heartbeat default, /heartbeat mode."
    )


async def heartbeat_now(engine) -> str | None:
    """Run one heartbeat. None when the companion sent a message, which has
    already arrived by itself; otherwise what to tell the human."""
    if engine._heartbeat_in_progress:
        return HEARTBEAT_BUSY
    try:
        response = await engine.run_heartbeat_tick(manual=True)
    except RuntimeError:
        return HEARTBEAT_BUSY
    except Exception as e:
        logger.error(f"/heartbeat failed: {e}", exc_info=True)
        return f"Heartbeat failed: {e}"
    if response is None and engine._heartbeat_skipped:
        return "Couldn't run the heartbeat — the model isn't reachable right now."
    if response is None or response.action != "notify":
        return f"{engine.context.ai_name} spent this heartbeat quietly — no message this time."
    return None


def quiet(engine) -> str:
    """Sticky toggle for manual quiet mode (no heartbeats), saved by the engine."""
    if not engine:
        return "Engine not connected."
    if engine.set_manual_quiet(not engine._manual_quiet):
        return (
            "Quiet mode on — no proactive messages, even while we chat. "
            "Send /quiet again to turn it back off (check /status anytime)."
        )
    return "Quiet mode off — heartbeats resumed!"


def ping(engine) -> str:
    """Alive check, no LLM needed."""
    history_len = 0
    llm_ok = False
    if engine:
        history_len = len(engine.context._load_conversation())
        llm_ok = engine.llm._available is not False
    return (
        f"pong! Bot alive.\n"
        f"  Conversation history: {history_len} messages\n"
        f"  LLM last known: {'ok' if llm_ok else 'down'}"
    )


def _skill(engine, name: str):
    return engine.skill_registry.get_skill(name)


def tasks(engine) -> str:
    """The task list, pending first."""
    if not engine or not engine.skill_registry:
        return NOT_CONNECTED
    skill = _skill(engine, "tasks")
    if not skill:
        return "Tasks skill not loaded."
    items = skill._read_tasks().get("tasks", [])
    if not items:
        return "No tasks yet!"
    lines = ["📋 Tasks:"]
    lines += [f"  ☐ {t['id']}. {t['description']}" for t in items if not t["completed"]]
    lines += [f"  ✅ {t['id']}. {t['description']}" for t in items if t["completed"]]
    return "\n".join(lines)


def tasks_clear(engine) -> str:
    """Remove completed tasks."""
    if not engine or not engine.skill_registry:
        return NOT_CONNECTED
    skill = _skill(engine, "tasks")
    if not skill:
        return "Tasks skill not loaded."
    data = skill._read_tasks()
    before = len(data.get("tasks", []))
    data["tasks"] = [t for t in data["tasks"] if not t["completed"]]
    cleared = before - len(data["tasks"])
    skill._write_tasks(data)
    if cleared:
        return f"Cleared {cleared} completed task{'s' if cleared != 1 else ''}."
    return "Nothing to clear — no completed tasks."


def remind(engine, text: str, created_by: str) -> str:
    """Quick reminder: "<what> in <time>", or in an hour if no time is given."""
    if not engine:
        return NOT_CONNECTED
    text = text.strip()
    if not text:
        return "Usage: /remind <what to remember> in <time>\nExample: /remind check deployment in 2 hours"
    if " in " in text:
        task, when = (part.strip() for part in text.rsplit(" in ", 1))
        when = "in " + when
    else:
        task, when = text, "in 1 hours"
    entry = engine.scheduler.add(task=f"Remind user: {task}", created_by=created_by, when=when)
    if entry.pop("_was_deduped", False):
        existing_when = entry.get("run_at_local") or entry.get("cron") or entry.get("run_at", "?")
        return (
            f"⚠️ Reminder rejected — a similar one already exists.\n"
            f"Existing: \"{entry.get('task', '')}\"\n"
            f"Fires at: {existing_when}\n"
            f"ID: {entry['id']}"
        )
    return f"Got it! I'll remind you: \"{task}\"\nSchedule ID: {entry['id']}"


async def garden(engine) -> tuple[str | None, str, str]:
    """(picture path or None, its caption, the garden as text).

    With no picture the caption explains that and the text follows it.
    """
    if not engine or not engine.skill_registry:
        return None, NOT_CONNECTED, ""
    skill = _skill(engine, "garden")
    if not skill:
        return None, "Garden skill not loaded.", ""
    # Viewing queues the PNG snapshot
    result = await asyncio.to_thread(skill.execute, "garden_view", {"show": True})
    grid = result.split("\n\n(A PNG snapshot")[0]  # that note is for the companion
    # The garden is the resident's own work — credit them by name
    resident = getattr(getattr(engine, "context", None), "ai_name", "") or "Your companion"
    if skill.pending_images:
        return skill.pending_images.pop(0), f"Here's {resident}'s garden 🌿", grid
    return None, f"Couldn't draw {resident}'s garden right now, but here's the view:", grid


def timeout(engine, word: str) -> str:
    """Show the active timeout, or lift it with "clear"."""
    if not engine:
        return NOT_CONNECTED
    if word.strip().lower() == "clear":
        if engine._lift_timeout(note="admin_override", lifted_by="admin_override"):
            return "✅ Timeout cleared."
        return "No active timeout to clear."
    active = engine._check_timeout_state()
    if not active:
        return "No active timeout."
    msg = engine._format_timeout_message(active)
    history = engine.db.get_timeout_history(limit=5) if engine.db else []
    return f"Current Status:\n{msg}\n\n(Total timeouts with this user: {len(history)})"


def llm_failure_text(engine, fallback: str) -> str:
    """Reply text for a failed LLM call: a plain fix-it note for credits/key/
    model-access problems, otherwise the fallback with the raw error."""
    error = getattr(engine.llm, "last_error", "") if engine else ""
    kind = classify_llm_error(error)
    if kind:
        ptype = engine.config.get("provider", {}).get("type")
        return describe_llm_error(kind, ptype, engine.context.ai_name)
    return f"({fallback}: {error})" if error else f"({fallback})"
