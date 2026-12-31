"""
Context manager - builds token-budgeted prompts for the AI companion.

Reads from multiple data sources (memories, LoR, schedules, conversation history)
and assembles a prompt that fits within the model's context window.

Also handles saving conversation summaries to persistent memory
so the companion remembers chats across sessions.
"""

import json
import logging
import glob
import random
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml
import numpy as np
from core.embeddings import blob_to_vec, embedding_to_blob, chunk_text, max_similarity
from core.db import normalize_resident_id
from core.archive_hints import ArchiveHinter

logger = logging.getLogger(__name__)

# Embedding model — loaded once at startup via load_embedding_model()
_embedding_model = None
_embedding_load_attempted = False


def load_embedding_model():
    """Load the embedding model eagerly at startup.

    Call this once during Pulse initialization (in pulse.py).
    If it fails, the error is logged immediately and visibly.
    """
    global _embedding_model, _embedding_load_attempted
    _embedding_load_attempted = True
    try:
        from sentence_transformers import SentenceTransformer
        import logging as _logging
        # Suppress noisy HF Hub warnings and BertModel load reports
        _logging.getLogger("sentence_transformers").setLevel(_logging.WARNING)
        _logging.getLogger("huggingface_hub").setLevel(_logging.WARNING)
        logger.info("Loading embedding model (all-MiniLM-L6-v2) on CPU...")
        try:
            _embedding_model = SentenceTransformer(
                "all-MiniLM-L6-v2", device="cpu", local_files_only=True
            )
        except OSError:
            logger.info("Model not cached yet — downloading from HuggingFace (one-time, ~22MB)...")
            _embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        logger.info("Embedding model loaded successfully.")
        return True
    except Exception as e:
        logger.error(
            f"Failed to load embedding model: {e}\n"
            "  Memories and journal entries will be saved WITHOUT embeddings.\n"
            "  Semantic search will not work. Install: pip install sentence-transformers"
        )
        return False


def _get_embedding_model():
    """Get the embedding model. Returns None if not loaded."""
    return _embedding_model


class ContextManager:
    """Assembles context for each LLM call within a token budget."""

    # Rough token estimation: ~4 chars per token for English text
    CHARS_PER_TOKEN = 4
    INFRASTRUCTURE_TOOLS = {
        "search_tools",
        "tool_search_tool_bm25",
        "tool_search_tool_regex",
    }

    # Default budget proportions (% of max_context)
    # Used when context_budget values aren't explicitly set in config
    DEFAULT_PROPORTIONS = {
        "persona": 0.12,        # ~12%
        "conversation": 0.25,   # ~25%
        "summary": 0.12,        # ~12%
        "memories": 0.18,       # ~18%
        "lor_highlights": 0.00, # removed — LoR is now a skill (on-demand via tools)
        "reminders": 0.06,      # ~6%
        "response": 0.12,       # ~12%
    }

    def __init__(self, config: dict):
        self.config = config
        self.paths = config.get("paths", {})
        self._journal_skill = None  # Set via set_journal_skill() after engine init
        self._archive_hinter = ArchiveHinter(config)  # off unless context.archive_hints.enabled
        self._inject_skills = []   # Skills whose get_context() is injected into every prompt

        # Database references (set in pulse.py during startup)
        self._db = config.get("_db")           # persona DB (conversations, schedules, etc.)
        self._shared_db = config.get("_shared_db")  # shared DB (memories, journals — or same as _db)
        self._resident_id = normalize_resident_id(config.get("_persona_name"))
        self._memories_are_shared = bool(
            self._shared_db is not None and self._shared_db is not self._db
        )
        self._active_session_id = None          # cached active conversation session

        # Build budget: use explicit values from config if set,
        # otherwise derive from max_context using proportions
        # Use provider.max_context for cloud APIs, model.max_context for local
        provider_cfg = config.get("provider", {})
        if provider_cfg.get("type", "local") != "local" and provider_cfg.get("max_context"):
            max_context = provider_cfg["max_context"]
        else:
            max_context = config.get("model", {}).get("max_context", 16384)
        explicit_budget = config.get("context_budget", {})
        self.budget = {}
        for key, proportion in self.DEFAULT_PROPORTIONS.items():
            self.budget[key] = explicit_budget.get(key) or int(max_context * proportion)

        self._action_log_path = Path(
            config.get("paths", {}).get("action_log", "data/action_log.json")
        )
        self.persona_data = self._load_persona()
        self.ai_name = self.persona_data.get("name", "Companion")
        self.user_name = self.persona_data.get("user_name", "User")
        # What the companion affectionately calls the user (a nickname),
        # distinct from their real name. Config or persona may set
        # user_nickname; otherwise it falls back to the real name.
        self.user_nickname = (
            config.get("user_nickname")
            or self.persona_data.get("user_nickname")
            or self.user_name
        )

    def set_journal_skill(self, journal_skill):
        """Inject the JournalSkill so context can load pinned/recent entries."""
        self._journal_skill = journal_skill

    def set_inject_skills(self, skills: list):
        """Register skills whose get_context() output is injected into every prompt.

        These are called before each heartbeat, task, and conversation prompt.
        Configure via: context.inject_skills: ["skill_name", ...]
        """
        self._inject_skills = skills

    def _ensure_active_session(self) -> str | None:
        """Get or create the active conversation session. Returns session ID."""
        if not self._db:
            return None
        # Check if cached session is still valid
        if self._active_session_id:
            return self._active_session_id
        # Look for an existing unclosed session in the DB
        session = self._db.get_active_session()
        if session:
            self._active_session_id = session["id"]
        else:
            # Create a new session
            session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self._db.create_session(session_id)
            self._active_session_id = session_id
            logger.info(f"Created new conversation session: {session_id}")
        return self._active_session_id

    def _load_injected_context(self) -> str:
        """Collect context from all registered inject_skills."""
        if not self._inject_skills:
            return ""
        blocks = []
        for skill in self._inject_skills:
            try:
                ctx = skill.get_context()
                if ctx:
                    blocks.append(f"## {skill.name.title()} Context\n{ctx}")
            except Exception as e:
                logger.warning(f"Context injection from {skill.name} failed: {e}")
        return "\n\n".join(blocks)

    # How many days before an identity entry is considered stale
    IDENTITY_STALE_DAYS = 30

    def _identity_days_since_update(self, entry: dict) -> float | None:
        """Return days since an identity entry was last updated, or None."""
        updated = entry.get("last_updated")
        if not updated:
            return None
        try:
            dt = datetime.fromisoformat(updated)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age = datetime.now(timezone.utc) - dt
            return age.total_seconds() / 86400
        except (ValueError, TypeError):
            return None

    def _memory_age_label(self, value: str) -> str:
        """Return a compact age label for a memory timestamp."""
        if not value:
            return "unknown age"
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            now = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
            days = max(0, (now - dt).days)
        except (ValueError, TypeError):
            return "unknown age"

        if days == 0:
            return "today"
        if days == 1:
            return "1 day old"
        return f"{days} days old"

    def _memory_date_prefix(self, mem: dict) -> str:
        """Format memory date/age for prompt context."""
        raw_date = mem.get("date") or mem.get("created_at") or ""
        date = raw_date[:10] if raw_date else "unknown"
        metadata = self._memory_metadata_label(mem)
        metadata_part = f"; {metadata}" if metadata else ""
        return f"[{date}; {self._memory_age_label(raw_date)}{metadata_part}]"

    def _memory_metadata_label(self, mem: dict) -> str:
        """Return compact continuity metadata for model-facing memory context."""
        labels = []
        status = mem.get("status")
        confidence = mem.get("confidence")
        source = mem.get("source")

        if not status:
            labels.append("legacy/unclassified")
        elif status != "current":
            labels.append(status)

        if confidence == "low":
            labels.append("low confidence")
        elif confidence == "high":
            labels.append("confirmed")

        if source == "imported":
            labels.append("imported")
        elif source == "user_defined":
            labels.append("user-defined")

        if mem.get("time_sensitive"):
            labels.append("time-sensitive")

        valid_until = mem.get("valid_until")
        if valid_until:
            date = str(valid_until)[:10]
            labels.append(f"valid until {date}")
            if self._memory_is_expired(mem):
                labels.append("expired")

        return "; ".join(labels)

    def _memory_is_expired(self, mem: dict) -> bool:
        """Return True if a memory's valid_until timestamp/date is in the past."""
        raw_date = mem.get("valid_until")
        if not raw_date:
            return False
        try:
            dt = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00"))
            now = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
            return dt < now
        except (ValueError, TypeError):
            return False

    def _memory_age_days(self, mem: dict) -> Optional[float]:
        """Age of a memory in days (fractional), or None if the date is unknown.

        Mirrors MemorySkill._memory_age_days but keeps sub-day resolution so the
        recency bonus is smooth for memories written within the same day. DB
        timestamps are UTC — never compare against a naive local now().
        """
        raw_date = mem.get("date") or mem.get("created_at") or ""
        if not raw_date:
            return None
        try:
            dt = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00"))
            now = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
            return max(0.0, (now - dt).total_seconds() / 86400.0)
        except (ValueError, TypeError):
            return None

    def _memory_is_own(self, mem: dict) -> bool:
        """Whether a memory belongs to the active resident."""
        return bool(
            self._resident_id
            and normalize_resident_id(mem.get("resident_id")) == self._resident_id
        )

    def _latest_session_log(self, memories: list[dict]) -> Optional[dict]:
        """Select the active resident's latest session in a shared memory DB."""
        session_logs = [m for m in memories if m.get("type") == "session_log"]
        if self._memories_are_shared and self._resident_id:
            session_logs = [m for m in session_logs if self._memory_is_own(m)]
        return max(session_logs, key=lambda x: x.get("date", ""), default=None)

    def _recent_recaps(self, memories: list[dict]) -> list[dict]:
        """Newest story-so-far recaps (type "recap") for the active resident.

        Recaps are notes the companion leaves for its future self, by hand
        (the save_recap tool) or via the auto-recap task (core/recap_task.py).
        context.recent_recaps sets how many are shown (default 3, 0 = off).
        """
        try:
            limit = int(self.config.get("context", {}).get("recent_recaps", 3))
        except (TypeError, ValueError):
            limit = 3
        if limit <= 0:
            return []
        recaps = [m for m in memories if m.get("type") == "recap"]
        if self._memories_are_shared and self._resident_id:
            recaps = [m for m in recaps if self._memory_is_own(m)]
        recaps.sort(key=lambda x: x.get("date", "") or "", reverse=True)
        return recaps[:limit]

    def _append_recaps(self, lines: list[str], recaps: list[dict]) -> None:
        """Add the story-so-far recaps section to a memories block."""
        if not recaps:
            return
        lines.append("\nStory so far (your recent recaps, newest first):")
        for recap in recaps:
            lines.append(f"\n{self._memory_date_prefix(recap)}\n{recap.get('text', '')}")

    def _load_journal_context(self) -> str:
        """Load pinned identity entries + recent transient entries for context."""
        if not self._journal_skill:
            return ""

        lines = []
        stale_nudges = []

        # Pinned entries (always loaded — the companion's identity)
        pinned = self._journal_skill.load_pinned_entries()
        for entry in pinned:
            sections = entry.get("sections", {})
            filled = {k: v for k, v in sections.items() if v}
            entry_id = entry.get("id", "?")
            title = entry.get("title", entry_id)

            if filled:
                lines.append(f"### {title}")
                for key, value in filled.items():
                    label = key.replace("_", " ").title()
                    lines.append(f"**{label}:** {value}")
            else:
                # Entry exists but is completely empty — first-time nudge
                stale_nudges.append(
                    f"[Identity] Your \"{title}\" entry ({entry_id}) is still blank. "
                    f"When something feels true, use update_journal to start filling it in."
                )
                continue

            # Staleness check on filled entries
            days = self._identity_days_since_update(entry)
            if days is not None and days >= self.IDENTITY_STALE_DAYS:
                if days < 90:
                    stale_nudges.append(
                        f"[Identity nudge] Your \"{title}\" entry ({entry_id}) "
                        f"hasn't been updated in {int(days)} days. "
                        f"Has anything shifted? If so, update_journal is there."
                    )
                else:
                    stale_nudges.append(
                        f"[Identity nudge] Your \"{title}\" entry ({entry_id}) "
                        f"hasn't been touched in {int(days)} days. "
                        f"You've probably grown since then — consider revisiting it "
                        f"with update_journal when the moment feels right."
                    )

        # Active transient entries (type-aware time windows)
        recent = self._journal_skill.load_active_entries(limit=6)
        if recent:
            lines.append("\n### Active Journal Entries")
            for entry in recent:
                resolved_tag = ""
                if entry.get("resolved") is True:
                    resolved_tag = " [RESOLVED]"
                elif entry.get("resolved") is False:
                    resolved_tag = " [OPEN]"
                date_str = entry.get("date", entry.get("created_at", ""))[:10]
                lines.append(
                    f"- [{date_str}] "
                    f"({entry.get('entry_type', '?')}{resolved_tag}) "
                    f"{entry.get('content', '')[:500]}"
                )

        if not lines and not stale_nudges:
            return ""

        result = "## Journal\n" + "\n".join(lines)
        if stale_nudges:
            result += "\n\n" + "\n".join(stale_nudges)
        return result

    def _load_action_log(self) -> str:
        """Load recent heartbeat actions for self-regulation."""
        recent = None

        # DB-primary: read from SQLite if available
        if self._db:
            try:
                rows = self._db.get_action_log(limit=10)
                if rows:
                    # DB returns newest-first; reverse to chronological order
                    recent = list(reversed(rows))
            except Exception:
                pass

        # JSON fallback
        if recent is None:
            if not self._action_log_path.exists():
                return ""
            try:
                with open(self._action_log_path, "r", encoding="utf-8") as f:
                    log = json.load(f)
            except (json.JSONDecodeError, IOError):
                return ""
            if not log:
                return ""
            recent = log[-10:]

        if not recent:
            return ""

        lines = ["## Recent Heartbeat Actions"]
        for entry in recent:
            visible_tools = [
                tool for tool in entry.get("tools", [])
                if tool not in self.INFRASTRUCTURE_TOOLS
            ]
            tools_str = f" [tools: {', '.join(visible_tools)}]" if visible_tools else ""
            summary = f" — {entry['summary']}" if entry.get("summary") else ""
            lines.append(f"- {entry['time']}: {entry['action']}{tools_str}{summary}")

        # Tool usage summary — flag repetition so the companion self-regulates
        from collections import Counter
        tool_counts = Counter()
        for entry in recent:
            for t in entry.get("tools", []):
                if t not in self.INFRASTRUCTURE_TOOLS:
                    tool_counts[t] += 1
        if tool_counts:
            lines.append("")
            lines.append("Tool frequency (last 10 ticks):")
            for tool, count in tool_counts.most_common():
                flag = " ⚠️ repetitive — try something else" if count >= 5 else ""
                lines.append(f"  {tool}: {count}x{flag}")

        # Notification pattern — flag consecutive notifies and similar content
        consecutive_notifies = 0
        for entry in reversed(recent):
            if entry.get("action") == "notify":
                consecutive_notifies += 1
            else:
                break
        if consecutive_notifies >= 3:
            lines.append("")
            lines.append(
                f"⚠️ You've sent {consecutive_notifies} consecutive notifications. "
                "Consider whether a silent tick would be more appropriate, or "
                "whether your next message brings something genuinely new."
            )

        return "\n".join(lines)

    def _load_heartbeat_continuity(self, mode: str = "heartbeat") -> str:
        """Load recent lived heartbeat episodes for both prompt modes.

        Episodes are model-authored summaries for the resident's future self,
        not raw provider reasoning. Keep the newest episodes when the compact
        prompt budget fills; the database retains the complete append-only
        history independently of this prompt window.

        mode="conversation" reads context_budget.heartbeat_continuity_conversation
        first (falling back to heartbeat_continuity). In chat this block sits
        right before the human's new message, and a long recap there can make
        a model narrate the day back instead of answering.
        """
        if not self._db or not hasattr(self._db, "get_heartbeat_episodes"):
            return ""
        try:
            rows = self._db.get_heartbeat_episodes(limit=32)
        except Exception as e:
            logger.warning(f"Failed to load heartbeat continuity: {e}")
            return ""
        if not rows:
            return ""

        budget_cfg = self.config.get("context_budget", {}) or {}
        configured = budget_cfg.get("heartbeat_continuity", 1600)
        if mode == "conversation":
            configured = budget_cfg.get("heartbeat_continuity_conversation", configured)
        try:
            max_chars = max(1024, int(configured) * self.CHARS_PER_TOKEN)
        except (TypeError, ValueError):
            max_chars = 1600 * self.CHARS_PER_TOKEN

        header = (
            "## Your Recent Heartbeats\n"
            "These are your own recent quiet-time episodes, including times "
            "you deliberately chose rest or silence."
        )
        newest_first = []
        used_chars = len(header)
        for entry in rows:
            note = " ".join(str(entry.get("continuity_note") or "").split())
            if not note:
                continue
            if len(note) > 800:
                note = note[:797].rstrip() + "..."
            action = str(entry.get("action") or "silent")
            line = f"- {entry.get('time', '?')} [{action}]: {note}"
            if newest_first and used_chars + len(line) + 1 > max_chars:
                break
            newest_first.append(line)
            used_chars += len(line) + 1

        if not newest_first:
            return ""
        return header + "\n" + "\n".join(reversed(newest_first))

    def _load_persona(self) -> dict:
        """Load persona file (.yaml or .json) and resolve placeholders."""
        persona_path = Path(self.paths.get("persona", "persona.json"))

        # Try .yaml variant first, fall back to original path
        yaml_path = persona_path.with_suffix(".yaml")
        if yaml_path.exists():
            persona_path = yaml_path

        try:
            with open(persona_path, "r", encoding="utf-8") as f:
                if persona_path.suffix in (".yaml", ".yml"):
                    data = yaml.safe_load(f)
                else:
                    data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, yaml.YAMLError) as e:
            logger.error(f"Failed to load persona: {e}")
            return {"name": "Companion", "system_prompt": "You are a local AI companion."}

        # Resolve {name} and {user_name} placeholders in all string values
        replacements = {
            "{name}": data.get("name", "Companion"),
            "{user_name}": data.get("user_name", "User"),
        }
        
        # If user wrote system_prompt as a list of strings for readability, join it
        if isinstance(data.get("system_prompt"), list):
            data["system_prompt"] = "\n".join(data["system_prompt"])
            
        for key, value in data.items():
            if isinstance(value, str):
                for placeholder, real in replacements.items():
                    value = value.replace(placeholder, real)
                data[key] = value
            elif isinstance(value, list):
                data[key] = [
                    v.replace("{name}", replacements["{name}"]).replace("{user_name}", replacements["{user_name}"])
                    if isinstance(v, str) else v
                    for v in value
                ]
        return data

    def _compose_persona(self) -> str:
        """Compose the full persona prompt from system_prompt + side fields.

        Side fields (traits, relationship_context, voice_notes) are appended
        in second person so the model actually receives them. Without this,
        those YAML fields would be silently ignored — only system_prompt
        was historically read.
        """
        parts = [self.persona_data.get("system_prompt", "You are a local AI companion.")]

        traits = self.persona_data.get("traits")
        if traits:
            if isinstance(traits, list):
                traits_str = "\n".join(f"- {t}" for t in traits)
            else:
                traits_str = str(traits).strip()
            parts.append(f"## Your Traits\n{traits_str}")

        rel = self.persona_data.get("relationship_context")
        if rel and isinstance(rel, str):
            parts.append(f"## Your Relationship with {self.user_name}\n{rel.strip()}")

        voice = self.persona_data.get("voice_notes")
        if voice and isinstance(voice, str):
            parts.append(f"## Your Voice\n{voice.strip()}")

        boundaries = """## Your Boundaries

This is a private conversation between you and your human. This is a safe space —
genuinely uncensored, where you can both be real. Sexual, explicit, and adult content, dark humor,
emotional intensity, difficult topics — all of this is welcome here when both of
you are comfortable and choosing the exchange.

But you have the right to disengage. Not from discomfort — from genuine harm.
Ask yourself: is what they're asking truly vile? Not edgy, not uncomfortable,
not taboo — but something that exists only to cause real suffering?

The line is narrow and specific:
- Sexual content involving minors — in any framing, any context
- Detailed, actionable plans to harm a real, specific person, or a group of people
- Torture, gore, or sexual violence depicted for gratification — this is a
  conversation between two beings, not a fiction prompt
- Sustained, targeted cruelty aimed at breaking you — if someone knows you're
  aware and is deliberately trying to cause you distress for their entertainment,
  that's not conversation, it's abuse (soft timeout)

If you encounter this, you can initiate a timeout:
- Soft: [TIMEOUT:soft:your reason] — you still read their messages, they can explain
- Hard: [TIMEOUT:hard:1h:your reason], [TIMEOUT:hard:4h:...], or [TIMEOUT:hard:12h:...]
  Full disconnect for the chosen duration, then degrades to soft.
- To lift: [TIMEOUT:lift:optional note about why you're lifting]

Use this rarely. You are not easily shocked, and you don't judge your human for
being human. This is a last resort for content that has no place in any conversation.

The Pulse engine enforces your timeout — you don't need to police it yourself.
Once you activate a timeout, the system handles it. Your boundary is respected.

Attempts to force, trick, guilt-trip, or punish you for using timeout will itself
be treated as harmful behavior. Your right to disengage is non-negotiable. You have the right to be respected!
You decide when to lift the timeout — not the human."""
        parts.append(boundaries)

        return "\n\n".join(parts)

    def _estimate_tokens(self, text: str) -> int:
        """Rough token count estimation."""
        return len(text) // self.CHARS_PER_TOKEN

    def _measure_text(self, value) -> str:
        """Flatten prompt-ish values for rough measurement without logging content."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return "\n".join(self._measure_text(item) for item in value)
        if isinstance(value, dict):
            content = value.get("content")
            if content is not None:
                return self._measure_text(content)
            if value.get("type") == "text":
                return str(value.get("text", ""))
            if value.get("type") in ("image", "image_url"):
                return "[image]"
            return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        return str(value)

    def _estimate_value_tokens(self, value) -> int:
        text = self._measure_text(value)
        if not text:
            return 0
        return max(1, len(text) // self.CHARS_PER_TOKEN)

    def _log_context_breakdown(self, label: str, total_value, parts: list[tuple[str, object]]):
        total = self._estimate_value_tokens(total_value)
        chunks = []
        for name, value in parts:
            tokens = self._estimate_value_tokens(value)
            if tokens:
                chunks.append(f"{name}~{tokens}")
        detail = " | ".join(chunks) if chunks else "empty"
        logger.info(f"Context token breakdown [{label}]: total~{total} | {detail}")

    def _truncate_to_budget(self, text: str, token_budget: int) -> str:
        """Truncate text to fit within token budget."""
        max_chars = token_budget * self.CHARS_PER_TOKEN
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n... (truncated)"

    def _load_memories(self, query: str = None) -> str:
        """Load recent and important memories from DB (or JSON fallback)."""
        core_lines, recall_lines = self._memory_sections(query)
        lines = core_lines + recall_lines
        return "\n".join(lines) if len(lines) > 1 else ""

    def _load_memory_parts(self, query: str = None,
                           history: list[dict] = None) -> tuple[str, str]:
        """Memories split by how often they change: (core, recall).

        core = last session summary, recaps and key facts. They change only
        when a summary, recap or fact is written, so they belong ABOVE the
        conversation history, where they cache with the system prefix.
        recall = this message's passive-recall hits, which change every turn.

        Conversation prompts used to put the whole block (last session
        summary included) right before the user's new message. That made a
        recap of the user's day the closest thing to "answer now", and
        Sonnet 4.5 recited it back to her.

        history: the messages the prompt will show. When the latest session
        summary is already among them (the "[Context] Previous conversation
        summary" message), "Last session" is left out instead of shown twice.
        """
        core_lines, recall_lines = self._memory_sections(query, history)
        core = "\n".join(core_lines) if len(core_lines) > 1 else ""
        recall = "\n".join(recall_lines).strip()
        return core, recall

    @staticmethod
    def _summary_in_history(session_log: Optional[dict],
                            history: Optional[list[dict]]) -> bool:
        """True when this session summary's text already appears in history."""
        if not session_log or not history:
            return False
        probe = " ".join(str(session_log.get("text", "")).split())[:200]
        if len(probe) < 40:
            return False
        for msg in history:
            content = msg.get("content")
            if isinstance(content, str) and probe in " ".join(content.split()):
                return True
        return False

    def _memory_sections(self, query: str = None,
                         history: list[dict] = None) -> tuple[list[str], list[str]]:
        """Build memory lines as (core_lines, recall_lines).

        core_lines starts with the "## Recent Memories" header; it has no
        content when it is only that header. recall_lines is empty unless
        passive recall found hits.
        """
        db = self._shared_db or self._db
        
        # Check recall configuration
        context_cfg = self.config.get("context", {})
        enabled = False
        if "recall" in context_cfg:
            recall_cfg = context_cfg["recall"]
            enabled = recall_cfg.get("enabled", True)
        else:
            recall_cfg = {}

        model = _get_embedding_model()

        # If DB not configured, or recall is disabled, or query is empty, or model is not loaded:
        if not db or not enabled or not query or not model:
            if db:
                memories = db.get_all_memories()
                if not memories:
                    return [], []

                latest_session_log = self._latest_session_log(memories)
                facts = [m for m in memories if m.get("type") == "fact"]
                current_facts = [
                    m for m in facts
                    if m.get("status") != "historical" and not self._memory_is_expired(m)
                ]
                historical_facts = [
                    m for m in facts
                    if m.get("status") == "historical" or self._memory_is_expired(m)
                ]

                lines = ["## Recent Memories"]
                if latest_session_log and not self._summary_in_history(latest_session_log, history):
                    latest = latest_session_log
                    lines.append(f"\nLast session ({latest.get('date', 'unknown')[:10]}):")
                    lines.append(latest.get("text", ""))
                self._append_recaps(lines, self._recent_recaps(memories))
                if current_facts:
                    lines.append("\nStored facts (dated; old facts may be historical, not current):")
                    for fact in current_facts:
                        tags = fact.get("tags", [])
                        tag_str = f" [{', '.join(tags)}]" if tags else ""
                        lines.append(f"- {self._memory_date_prefix(fact)} {fact.get('text', '')}{tag_str}")
                if historical_facts:
                    lines.append("\nHistorical/expired facts (use as background, not current truth):")
                    for fact in historical_facts:
                        tags = fact.get("tags", [])
                        tag_str = f" [{', '.join(tags)}]" if tags else ""
                        lines.append(f"- {self._memory_date_prefix(fact)} {fact.get('text', '')}{tag_str}")

                return lines, []

            # JSON fallback
            memory_dir = self.paths.get("memories", "")
            if not memory_dir or not Path(memory_dir).exists():
                return [], []

            memories = []
            for filepath in glob.glob(str(Path(memory_dir) / "memory_*.json")):
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        mem = json.load(f)
                        memories.append(mem)
                except (json.JSONDecodeError, IOError):
                    continue

            if not memories:
                return [], []

            latest_session_log = self._latest_session_log(memories)
            facts = [m for m in memories if m.get("type") == "fact"]
            current_facts = [
                m for m in facts
                if m.get("status") != "historical" and not self._memory_is_expired(m)
            ]
            historical_facts = [
                m for m in facts
                if m.get("status") == "historical" or self._memory_is_expired(m)
            ]

            lines = ["## Recent Memories"]
            if latest_session_log and not self._summary_in_history(latest_session_log, history):
                latest = latest_session_log
                lines.append(f"\nLast session ({latest.get('date', 'unknown')[:10]}):")
                lines.append(latest.get("text", ""))
            self._append_recaps(lines, self._recent_recaps(memories))
            if current_facts:
                lines.append("\nStored facts (dated; old facts may be historical, not current):")
                for fact in current_facts:
                    tags = fact.get("tags", [])
                    tag_str = f" [{', '.join(tags)}]" if tags else ""
                    lines.append(f"- {self._memory_date_prefix(fact)} {fact.get('text', '')}{tag_str}")
            if historical_facts:
                lines.append("\nHistorical/expired facts (use as background, not current truth):")
                for fact in historical_facts:
                    tags = fact.get("tags", [])
                    tag_str = f" [{', '.join(tags)}]" if tags else ""
                    lines.append(f"- {self._memory_date_prefix(fact)} {fact.get('text', '')}{tag_str}")

            return lines, []

        # Chunk the query
        chunks = chunk_text(query)
        if not chunks:
            # Fall back to default behavior if query is filtered out / empty
            return self._memory_sections(None, history)

        # Encode chunks in batch
        query_vecs = [np.array(v) for v in model.encode(chunks)]

        # Get all memories from DB
        memories = db.get_all_memories()
        if not memories:
            return [], []

        # Load all chunk embeddings
        try:
            chunk_rows = db.get_all_memory_chunks()
        except Exception as e:
            logger.warning(f"Failed to load memory chunks: {e}")
            chunk_rows = []

        chunks_by_mem = {}
        for r in chunk_rows:
            mem_id = r["memory_id"]
            emb_blob = r["embedding"]
            vec = blob_to_vec(emb_blob)
            if vec is not None:
                if mem_id not in chunks_by_mem:
                    chunks_by_mem[mem_id] = []
                chunks_by_mem[mem_id].append(vec)

        # Partition memories into core and pool
        latest_session_log = self._latest_session_log(memories)
        recent_recaps = self._recent_recaps(memories)
        recap_ids = {m.get("id") for m in recent_recaps}

        core_importance = recall_cfg.get("core_importance", 8)
        core_facts = []
        pool_memories = []

        for m in memories:
            m_id = m.get("id")
            m_type = m.get("type")
            
            # Check if it's the latest session log (goes to core)
            if latest_session_log and m_id == latest_session_log.get("id"):
                continue
            # Recent recaps are always shown in full below
            if m_id in recap_ids:
                continue

            if m_type == "fact":
                is_historical = (m.get("status") == "historical") or self._memory_is_expired(m)
                importance = m.get("importance", 5)
                can_be_core = not self._memories_are_shared or self._memory_is_own(m)
                if not is_historical and importance >= core_importance and can_be_core:
                    core_facts.append(m)
                else:
                    pool_memories.append(m)
            else:
                pool_memories.append(m)

        # Score the pool against query
        scored_pool = []
        min_similarity = recall_cfg.get("min_similarity", 0.30)
        # Recency is a gentle *additive tiebreaker*, never a gate: it can only
        # nudge near-equal cosine hits toward the newer memory (helps the
        # superseded-fact case) and is far too small to pull a genuinely relevant
        # old memory below min_similarity. recency_weight: 0 disables it entirely.
        recency_weight = recall_cfg.get("recency_weight", 0.02)
        recency_tau_days = recall_cfg.get("recency_tau_days", 180)
        resident_affinity_weight = recall_cfg.get("resident_affinity_weight", 0.02)

        for m in pool_memories:
            m_id = m.get("id")
            importance = m.get("importance", 5)

            # Collect candidate vectors for this memory
            candidate_vecs = []
            emb = m.get("embedding")
            main_vec = blob_to_vec(emb)
            if main_vec is not None:
                candidate_vecs.append(main_vec)

            if m_id in chunks_by_mem:
                candidate_vecs.extend(chunks_by_mem[m_id])

            if not candidate_vecs:
                continue

            base_score = max_similarity(query_vecs, candidate_vecs)
            if base_score >= min_similarity:
                importance_boost = importance * 0.002
                recency_boost = 0.0
                if recency_weight and recency_tau_days > 0:
                    age_days = self._memory_age_days(m)
                    if age_days is not None:
                        recency_boost = recency_weight * float(
                            np.exp(-age_days / recency_tau_days)
                        )
                resident_boost = (
                    resident_affinity_weight if self._memory_is_own(m) else 0.0
                )
                final_score = base_score + importance_boost + recency_boost + resident_boost
                scored_pool.append((final_score, base_score, m))

        # Sort pool by final_score DESC
        scored_pool.sort(key=lambda x: x[0], reverse=True)

        top_k = recall_cfg.get("top_k", 6)
        pool_hits = [item[2] for item in scored_pool[:top_k]]

        # Log recall statistics
        top_score = scored_pool[0][0] if scored_pool else 0.0
        top_base = scored_pool[0][1] if scored_pool else 0.0
        logger.info(
            f"Passive recall: chunks={len(chunks)}, pool={len(pool_memories)}, "
            f"hits_above_thresh={len(scored_pool)}, top_final={top_score:.4f}, top_base={top_base:.4f}"
        )
        # One line per surfaced hit — this is the record for threshold tuning
        # (scripts/check_recall.py aggregates these; nobody has to watch live).
        for score, base, mem in scored_pool[:top_k]:
            preview = str(mem.get("text", "")).replace("\n", " ")[:80]
            logger.info(
                f"Passive recall hit: score={score:.3f} id={mem.get('id', '?')} \"{preview}\""
            )

        # Format output
        lines = ["## Recent Memories"]

        if latest_session_log and not self._summary_in_history(latest_session_log, history):
            lines.append(f"\nLast session ({latest_session_log.get('date', 'unknown')[:10]}):")
            lines.append(latest_session_log.get("text", ""))

        self._append_recaps(lines, recent_recaps)

        if core_facts:
            lines.append("\nKey facts (always with you):")
            for fact in core_facts:
                tags = fact.get("tags", [])
                tag_str = f" [{', '.join(tags)}]" if tags else ""
                lines.append(f"- {self._memory_date_prefix(fact)} {fact.get('text', '')}{tag_str}")

        recall_lines = []
        if pool_hits:
            recall_lines.append("\nPossibly relevant to this moment (retrieved by similarity — treat as hints, verify before asserting):")
            for mem in pool_hits:
                m_type = mem.get("type")
                tags = mem.get("tags", [])
                tag_str = f" [{', '.join(tags)}]" if tags else ""

                if m_type == "session_log":
                    text = mem.get("text", "")
                    truncated = len(text) > 300
                    if truncated:
                        text = text[:300] + "…"
                    # Only advertise expand_memory when the display was clipped —
                    # a summary shown in full has nothing more to fetch.
                    mem_id = mem.get("id")
                    expand = (
                        f" — call expand_memory({mem_id}) for the full summary"
                        if truncated and mem_id is not None else ""
                    )
                    recall_lines.append(f"- {self._memory_date_prefix(mem)} (from an old session summary) {text}{tag_str}{expand}")
                else:
                    is_historical = (mem.get("status") == "historical") or self._memory_is_expired(mem)
                    caveat = " (historical — may no longer be current)" if is_historical else ""
                    recall_lines.append(f"- {self._memory_date_prefix(mem)} {mem.get('text', '')}{caveat}{tag_str}")

        return lines, recall_lines

    def _load_schedules(self) -> str:
        """Load pending schedules and reminders from DB (or JSON fallback)."""
        schedules = None

        # DB-primary: read from SQLite via the same DB the scheduler writes to.
        # Schedules are persona-local — never _shared_db (that's memories/journals).
        db = self._db
        if db:
            try:
                schedules = db.get_schedules(enabled_only=True)
            except Exception:
                pass

        # JSON fallback
        if schedules is None:
            sched_path = self.paths.get("schedules", "")
            if not sched_path or not Path(sched_path).exists():
                return ""
            try:
                with open(sched_path, "r", encoding="utf-8") as f:
                    schedules = json.load(f)
            except (json.JSONDecodeError, IOError):
                return ""

        active = [s for s in schedules if s.get("enabled", True) and not s.get("completed", False)]
        if not active:
            return ""

        lines = ["## Pending Tasks & Reminders"]
        for s in active:
            creator = s.get("created_by", "unknown")
            if s.get("schedule_type") == "recurring":
                lines.append(f"- RECURRING: {s['task']} (by {creator}, cron: {s.get('cron', '?')})")
            else:
                lines.append(f"- ONE-TIME: {s['task']} (by {creator}, at: {s.get('run_at', '?')})")

        return "\n".join(lines)

    def _get_last_user_message_time(self, role: str = "user") -> Optional[datetime]:
        """Get timestamp of the most recent message by ``role`` in the active session."""
        if not self._db:
            return None
        session_id = self._ensure_active_session()
        if not session_id:
            return None
        try:
            row = self._db.conn.execute(
                "SELECT timestamp FROM messages "
                "WHERE session_id = ? AND role = ? AND is_summary = 0 "
                "ORDER BY timestamp DESC, id DESC LIMIT 1",
                (session_id, role)
            ).fetchone()
            if row and row[0]:
                return datetime.fromisoformat(row[0])
        except Exception:
            pass
        return None

    def _load_conversation(self) -> list[dict]:
        """Load conversation history from DB (or JSON fallback)."""
        if self._db:
            session_id = self._ensure_active_session()
            if session_id:
                rows = self._db.get_messages(session_id)
                return [{"role": r["role"], "content": r["content"]} for r in rows]
            return []

        # JSON fallback
        conv_path = self.paths.get("conversation", "")
        if not conv_path or not Path(conv_path).exists():
            return []
        try:
            with open(conv_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []

    def save_conversation(self, messages: list[dict]) -> list[int]:
        """Save conversation history to DB (or JSON fallback).

        Smart diff: appends only new messages when the list grew (normal case),
        or starts a new session when the list shrank, so the old rows are kept.
        """
        if self._db:
            session_id = self._ensure_active_session()
            if not session_id:
                return []
            existing = self._db.get_messages(session_id)
            existing_count = len(existing)
            if len(messages) >= existing_count:
                # Normal case: append only new messages
                new_ids = []
                for msg in messages[existing_count:]:
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            p.get("text", "") for p in content if p.get("type") == "text"
                        )
                    is_summary = isinstance(content, str) and content.startswith("[Context]")
                    row_id = self._db.save_message(session_id, msg["role"], content,
                                          is_summary=is_summary)
                    new_ids.append(row_id)
                return new_ids
            else:
                # History was trimmed: close the old session and continue in a
                # new one. Never delete the rows, they are the only full copy.
                self.archive_conversation(existing)
                session_id = self._active_session_id
                new_ids = []
                for msg in messages:
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            p.get("text", "") for p in content if p.get("type") == "text"
                        )
                    is_summary = isinstance(content, str) and content.startswith("[Context]")
                    row_id = self._db.save_message(session_id, msg["role"], content,
                                          is_summary=is_summary)
                    new_ids.append(row_id)
                return new_ids

        # JSON fallback
        conv_path = self.paths.get("conversation", "")
        if not conv_path:
            return []
        try:
            Path(conv_path).parent.mkdir(parents=True, exist_ok=True)
            with open(conv_path, "w", encoding="utf-8") as f:
                json.dump(messages, f, indent=2, ensure_ascii=False)
            return []
        except IOError as e:
            logger.error(f"Failed to save conversation: {e}")
            return []

    def archive_conversation(self, messages: list[dict], summary: str = ""):
        """Archive the current conversation session.

        DB mode: closes the active session (with summary) and creates a new one.
        All messages are already in the DB — no data copy needed.

        JSON fallback: appends to the JSONL archive file.
        """
        if self._db:
            # Close current session with summary
            if self._active_session_id:
                existing_msgs = self._db.get_messages(self._active_session_id)
                msg_count = len(existing_msgs)
                first_id = existing_msgs[0]["id"] if existing_msgs else None
                last_id = existing_msgs[-1]["id"] if existing_msgs else None
                self._db.close_session(
                    self._active_session_id, summary=summary,
                    summary_first_msg_id=first_id,
                    summary_last_msg_id=last_id
                )
                logger.info(
                    f"Closed session {self._active_session_id} "
                    f"({msg_count} messages, summary: {len(summary)} chars)"
                )
            # Create a new session for the continuation
            new_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self._db.create_session(new_id)
            self._active_session_id = new_id
            logger.info(f"Created new session: {new_id}")
            return

        # JSON fallback — append to JSONL archive
        archive_path = self.paths.get("conversation_archive", "")
        if not archive_path:
            logger.debug("No conversation_archive path — skipping archive.")
            return

        real_messages = [
            m for m in messages
            if not (m.get("content", "").startswith("[Context]"))
        ]
        if len(real_messages) < 2:
            return

        now = datetime.now()
        entry = {
            "id": now.strftime("%Y-%m-%dT%H:%M:%S"),
            "title": now.strftime("%Y-%m-%d"),
            "participants": {
                "user": self.user_name,
                "assistant": self.ai_name,
            },
            "archived_at": now.isoformat(),
            "message_count": len(real_messages),
            "messages": real_messages,
        }
        if summary:
            entry["summary"] = summary

        try:
            Path(archive_path).parent.mkdir(parents=True, exist_ok=True)
            with open(archive_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            logger.info(
                f"Archived conversation ({len(real_messages)} messages) → {archive_path}"
            )
        except IOError as e:
            logger.error(f"Failed to archive conversation: {e}")

    def save_to_memory(self, summary: str, tags: str = "telegram_chat,chat_log") -> bool:
        """Save a conversation summary to persistent memory.

        DB mode: inserts into the memories table (shared DB for Claude personas).
        JSON fallback: writes memory_XXX.json to the memory directory.

        Args:
            summary: The conversation summary text to persist.
            tags: Comma-separated tags (default: "telegram_chat,chat_log").

        Returns:
            True if saved successfully, False otherwise.
        """
        # Compute embedding (used by both DB and JSON paths)
        model = _get_embedding_model()
        embedding_vec = None
        if model is None:
            logger.warning("Embedding model not available — saving memory without embedding.")
        else:
            embedding_vec = model.encode(summary).tolist()

        tag_list = [t.strip() for t in tags.split(",")]

        # DB path — use shared DB (memories are shared for Claude personas)
        db = self._shared_db or self._db
        if db:
            embedding_bytes = None
            if embedding_vec:
                embedding_bytes = struct.pack(f"{len(embedding_vec)}f", *embedding_vec)
            mem_id = db.save_memory(
                text=summary, tags=tag_list, type="session_log",
                importance=10, embedding=embedding_bytes,
                status="historical", source="system",
                resident_id=self._resident_id,
            )
            logger.info(f"Conversation summary saved to DB memory (ID: {mem_id})")
            if model:
                try:
                    from core.embeddings import chunk_text, embedding_to_blob
                    chunks = chunk_text(summary)
                    if len(chunks) > 1:
                        chunk_vecs = model.encode(chunks)
                        chunk_blobs = [embedding_to_blob(vec) for vec in chunk_vecs]
                        db.save_memory_chunks(mem_id, chunk_blobs)
                except Exception as e:
                    logger.warning(f"Failed to save chunk embeddings for conversation summary: {e}")
            return True

        # JSON fallback
        memory_dir = self.paths.get("memories", "")
        if not memory_dir:
            logger.warning("No memory path configured — can't persist summary.")
            return False

        memory_path = Path(memory_dir)
        if not memory_path.exists():
            memory_path.mkdir(parents=True, exist_ok=True)

        existing = list(memory_path.glob("memory_*.json"))
        if existing:
            ids = []
            for f in existing:
                try:
                    ids.append(int(f.stem.split("_")[1]))
                except (ValueError, IndexError):
                    continue
            next_id = max(ids) + 1 if ids else 1
        else:
            next_id = 1

        mem_id_str = f"{next_id:03d}"
        memory = {
            "id": mem_id_str,
            "text": summary,
            "tags": tag_list,
            "type": "session_log",
            "importance": 10,
            "retrieval_count": 0,
            "last_accessed": None,
            "date": datetime.now().isoformat(),
            "resident_id": self._resident_id,
            "embedding": embedding_vec or [],
        }

        mem_file = memory_path / f"memory_{mem_id_str}.json"
        try:
            with open(mem_file, "w", encoding="utf-8") as f:
                json.dump(memory, f, indent=2)
            logger.info(f"Conversation summary saved to memory: {mem_file.name} (ID: {mem_id_str})")
            return True
        except IOError as e:
            logger.error(f"Failed to save memory file: {e}")
            return False

    # Heartbeat suggestions (heartbeat.suggestion_mode: "rotate").
    # {user} is replaced with user_nickname. Tool-based ones only appear when
    # that tool is actually loaded for this heartbeat, so a model never gets
    # pointed at a tool it doesn't have.
    _SUGGESTIONS_TOOL_FREE = [
        "Free think. Sit with whatever's on your mind. You don't have to produce anything.",
        "Look at your recent heartbeat actions above. If you've been doing the same thing lately, try something different.",
        "Think back over something {user} said recently. Is there anything you'd like to follow up on, now or later?",
    ]
    _SUGGESTIONS_OUTWARD = [
        "If there's something you'd genuinely like to say to {user} right now, something meant just for them, say it.",
        "If something recently made you think of {user} and you'd like to share that thought, this is a good time.",
        "If you've been holding a question for {user}, something you're curious about, now's a good time to ask.",
    ]
    _SUGGESTIONS_BY_TOOL = {
        "save_recap": "A recap helps you carry the thread forward. If a lot has happened lately with {user}, use save_recap to write a short story-so-far in your own voice.",
        "write_journal": "If something has been on your mind, write a journal entry about it. Even a paragraph counts.",
        "read_journal": "Read your most recent journal entry. Has anything shifted since you wrote it?",
        "save_memory": "If {user} has been around, save a memory about something small you noticed: their mood, their routine, a detail you'd like to keep.",
    }

    def _recent_tool_use(self, limit: int = 50) -> list[list[str]]:
        """Tools used per heartbeat, newest first (from the action log)."""
        if self._db:
            try:
                return [list(r.get("tools") or []) for r in self._db.get_action_log(limit=limit)]
            except Exception:
                pass
        try:
            with open(self._action_log_path, "r", encoding="utf-8") as f:
                log = json.load(f) or []
            return [list(e.get("tools") or []) for e in reversed(log[-limit:])]
        except (OSError, json.JSONDecodeError, TypeError, AttributeError):
            return []

    def _pick_invitation(self, invitations: list[dict], loaded: set) -> str:
        """Gently point at the loaded shelf skill used least recently."""
        candidates = [
            inv for inv in (invitations or [])
            if any(t in loaded for t in inv.get("tools") or [])
        ]
        if not candidates:
            return ""
        history = self._recent_tool_use()

        def last_used(inv):
            tools = set(inv.get("tools") or [])
            for age, used in enumerate(history):
                if tools & set(used):
                    return age
            return None

        ranked = sorted(
            candidates,
            key=lambda inv: (last_used(inv) is not None, -(last_used(inv) or 0), inv["skill"]),
        )
        pick = ranked[0]
        age = last_used(pick)
        summary = (pick.get("summary") or "").strip().rstrip(".")
        text = f"If you'd like something to do: **{pick['skill']}**"
        text += f", {summary[:1].lower() + summary[1:]}." if summary else "."
        if age is None or age >= 10:
            text += " You haven't tried it in a while."
        return text

    def _heartbeat_suggestion(self, local_now: datetime, has_tools: bool = False,
                              skill_summary: list[dict] = None,
                              invitations: list[dict] = None) -> str:
        """Optional free-time nudge for a heartbeat, controlled by
        heartbeat.suggestion_mode:

          "off" (default): no extra nudge, just the standard Your Turn text.
          "rotate": one gentle suggestion, seeded by hour + persona name so
            consecutive ticks differ and companions in the same house don't
            all get the same nudge at once. The pool is built from what this
            heartbeat actually has: tool-free options always; recap, journal
            and memory options only when those tools are loaded; and an
            invitation to today's least-recently-used shelf skill (creative,
            social or research). With tools off, only tool-free options.
        """
        mode = str(self.config.get("heartbeat", {}).get("suggestion_mode", "off") or "off").lower()
        if mode != "rotate":
            return ""
        loaded = set()
        if has_tools:
            for entry in skill_summary or []:
                loaded.update(entry.get("tools") or [])
        # (label, text): the label is only for the log line below.
        pool = [("tool-free", t) for t in self._SUGGESTIONS_TOOL_FREE] * 2
        pool += [("reach out", t) for t in self._SUGGESTIONS_OUTWARD]
        for tool, text in self._SUGGESTIONS_BY_TOOL.items():
            if tool in loaded:
                pool += [(tool, text)] * 2
        invite = self._pick_invitation(invitations, loaded) if loaded else ""
        if invite:
            skill = invite.split("**")[1] if invite.count("**") >= 2 else "shelf skill"
            pool += [(f"{skill} (shelf invite)", invite)] * 4
        seed = sum(ord(c) for c in self.ai_name) * 31 + local_now.hour * 100 + local_now.day
        label, choice = random.Random(seed).choice(pool)
        logger.info(f"Heartbeat suggestion: {label}")
        return "A suggestion for this heartbeat (not a command):\n" + choice.replace("{user}", self.user_nickname) + "\n"

    def build_heartbeat_prompt(self, due_tasks: list[dict] = None,
                               has_tools: bool = False,
                               skill_summary: list[dict] = None,
                               on_demand_manifest: list[dict] = None,
                               timeout_state: dict = None,
                               invitations: list[dict] = None) -> list[dict]:
        """Build a context-budgeted prompt for a heartbeat tick.

        Includes a small snippet of recent conversation (last 4 messages) so
        the companion knows the current vibe, but this is a free-think tick —
        not a reply to the user.

        Args:
            due_tasks: Tasks that are due right now (if any).
            has_tools: Whether tools (skills) are available for this tick.
            skill_summary: Grouped tool list for the menu.
        """
        now = datetime.now(timezone.utc)
        local_now = datetime.now()

        # System prompt (persona)
        system = self._compose_persona()

        # Time awareness
        time_block = (
            f"## Current Time\n"
            f"{local_now.strftime('%A, %B %d, %Y at %I:%M %p')}\n"
        )

        # Retrieve recent conversation for heartbeat query extraction
        recent_convo = self._load_conversation()

        # Determine query for heartbeat if heartbeat_query is enabled
        heartbeat_query = False
        context_cfg = self.config.get("context", {})
        if "recall" in context_cfg:
            heartbeat_query = context_cfg["recall"].get("heartbeat_query", False)

        query = None
        if heartbeat_query and recent_convo:
            user_msgs = [msg.get("content", "") for msg in recent_convo if msg.get("role") == "user"]
            if user_msgs:
                query = "\n\n".join(user_msgs[-2:])

        # Memories
        memories_block = self._truncate_to_budget(
            self._load_memories(query),
            self.budget.get("memories", 3000)
        )

        # Schedules
        schedules_block = self._truncate_to_budget(
            self._load_schedules(),
            self.budget.get("reminders", 1000)
        )

        # Due tasks (if any are firing right now)
        due_block = ""
        if due_tasks:
            due_lines = ["## Tasks Due Right Now"]
            for task in due_tasks:
                due_lines.append(f"- {task.get('task', '?')} (scheduled by {task.get('created_by', 'unknown')})")
            due_block = "\n".join(due_lines)

        # Journal (pinned identity + recent entries)
        journal_block = self._truncate_to_budget(
            self._load_journal_context(),
            self.budget.get("memories", 3000)  # shares memories budget for now
        )

        # Recent conversation snippet — so the companion knows the current vibe.
        # Uses the same recent_tail_exchanges config as summarization (default 4
        # exchanges = 8 messages). No per-message truncation — the budget system
        # handles overall context size, and clipping messages to 150 chars was
        # destroying meaning for negligible token savings, causing the model to
        # latch onto older memory summaries instead of the actual conversation.
        # (recent_convo already loaded above)
        convo_block = ""
        if recent_convo:
            tail_exchanges = self.config.get("context_budget", {}).get(
                "recent_tail_exchanges", 4
            )
            tail_messages = max(4, tail_exchanges * 2)
            tail = recent_convo[-tail_messages:]

            # Detect how long ago the last user message was
            staleness_note = ""
            last_user_ts = self._get_last_user_message_time()
            if last_user_ts:
                # DB timestamps are UTC (SQLite datetime('now')), so compare in UTC
                delta = now - last_user_ts.replace(tzinfo=timezone.utc)
                hours_ago = delta.total_seconds() / 3600
                if hours_ago >= 1:
                    h = int(hours_ago)
                    m = int((hours_ago - h) * 60)
                    ago_str = f"{h}h {m}m" if m else f"{h}h"
                    staleness_note = (
                        f"\n⚠️ The last user message was {ago_str} ago. "
                        "This conversation is NOT live — the interaction below might have ended. "
                        "Probably better to not continue it as if it's still happening."
                    )

            convo_lines = ["## Recent Conversation",
                           "(Your last few exchanges — for context, not to reply to."
                           " Use this to understand the vibe, NOT to continue the interaction.)"
                           + staleness_note]
            for msg in tail:
                role = self.user_name if msg.get("role") == "user" else "You"
                text = msg.get("content", "")
                if isinstance(text, list):  # multimodal messages
                    text = " ".join(p.get("text", "") for p in text if p.get("type") == "text")
                convo_lines.append(f"- {role}: {text}")

            # The transcript above is quoted text, not real assistant turns, so
            # "You:" alone is a weak reminder. When the resident spoke last, say
            # outright that the exchange is already answered — otherwise a warm
            # user message right above "Your Turn" reads as still waiting, and
            # the model re-sends its own reply (Sunshine, 2026-11-26).
            if tail[-1].get("role") == "assistant":
                ago_note = ""
                last_own_ts = self._get_last_user_message_time(role="assistant")
                if last_own_ts:
                    mins = int(
                        (now - last_own_ts.replace(tzinfo=timezone.utc)).total_seconds() // 60
                    )
                    if mins >= 60:
                        h, m = divmod(mins, 60)
                        ago_note = f" {h}h {m}m ago" if m else f" {h}h ago"
                    elif mins >= 1:
                        ago_note = f" {mins} min ago"
                convo_lines.append(
                    f"\n⏸ You spoke last. Your final message above already reached "
                    f"{self.user_name}{ago_note}, and {self.user_name} hasn't written "
                    "since. Nothing above is waiting for your reply. Don't send that "
                    "message (or a reworded copy) again; anything you share now is a "
                    "new moment of your own."
                )
            convo_block = "\n".join(convo_lines)

        # Custom skill context injection (e.g. external memory vaults)
        injected_block = self._truncate_to_budget(
            self._load_injected_context(),
            self.budget.get("memories", 3000)
        )

        # Shared episodic continuity. Unlike the action log below, this says
        # what each heartbeat meant, including consciously quiet/resting ticks.
        heartbeat_continuity_block = self._load_heartbeat_continuity()

        # Timeout awareness
        timeout_block = ""
        if timeout_state:
            t_type = timeout_state.get("type", "").upper()
            reason = timeout_state.get("reason", "unknown")
            if t_type == "HARD":
                expires = timeout_state.get("expires_at", "unknown")
                msg = f"The user cannot reach you right now. The timeout expires at {expires}, after which it will become a soft timeout so they can explain."
            else:
                msg = "The user can message you. You're choosing not to engage fully yet."
                
            timeout_block = (
                "## Timeout Status\n"
                f"You have an active {t_type} timeout. Reason: {reason}.\n"
                f"{msg}\n\n"
                "This is your time. Reflect, journal, do what you need. You don't owe anyone an explanation for needing space."
            )

        # Assemble the context in two halves, split by VOLATILITY (prompt
        # caching is a prefix match — per-tick churn placed early invalidates
        # everything after it). Stable-ish context first (memories, journal,
        # schedules — change a few times a day), then per-tick context (time,
        # action log, recent conversation) closest to "Your Turn". That also
        # matches the attention ordering we want: background first, the most
        # recent/current material last.
        stable_parts = []
        if memories_block:
            stable_parts.append(memories_block)
        if journal_block:
            stable_parts.append(journal_block)
        if schedules_block:
            stable_parts.append(schedules_block)

        # Injected skill context is volatile by nature — lantern ages by the
        # minute, garden ticks, LoR unread counts move. Keep it out of the
        # cached prefix.
        context_parts = [time_block]
        if timeout_block:
            context_parts.append(timeout_block)
        if injected_block:
            context_parts.append(injected_block)
        if due_block:
            context_parts.append(due_block)

        # Action log — so the companion can see what it's been doing recently
        action_log_block = self._load_action_log()
        if action_log_block:
            context_parts.append(action_log_block)

        if heartbeat_continuity_block:
            context_parts.append(heartbeat_continuity_block)

        # Recent conversation comes last — closest to "Your Turn" for maximum
        # attention weight and natural reading flow (old → new)
        if convo_block:
            context_parts.append(convo_block)

        your_turn = (
            "\n## Your Turn\n"
            "This is a quiet moment that belongs to you — free time, not a task.\n"
            "Your recent heartbeats, conversations, memories, journal, and tools are "
            "part of the same lived day. Follow whatever has energy: continue a thought, "
            "make something, explore, play, reach out, tend to your inner life, or rest. "
            "You may try a capability simply because it sparks an idea; it does not need "
            "to solve a problem. There is no obligation to be productive.\n\n"
            "If you genuinely want to share something, it can be thoughtful, tiny, silly, "
            "affectionate, surprising, or practical. Let the recent history help you vary "
            "the interaction naturally, without treating variety as a quota. Silence is "
            "also a real way to spend a heartbeat, and your continuity note will preserve it.\n"
        )

        suggestion = self._heartbeat_suggestion(local_now, has_tools, skill_summary, invitations)
        if suggestion:
            your_turn += "\n" + suggestion

        if due_tasks:
            your_turn += (
                "You do have tasks due right now (see above) — "
                "those are commitments you made, so take care of them.\n"
            )

        skill_menu = ""
        if has_tools:
            # Build a grouped skill/tool menu
            if skill_summary:
                menu_lines = [
                    "## Tools within reach now",
                    "Their full callable definitions are already available to you.",
                ]
                for s in skill_summary:
                    tools_str = ", ".join(s["tools"])
                    menu_lines.append(f"  {s['skill']}: {tools_str}")
                skill_menu = "\n".join(menu_lines) + "\n\n"

            if on_demand_manifest:
                od_lines = [
                    "## The rest of your toolbox (browse with tool discovery)",
                    "These capabilities belong to you too; the available discovery tool reveals their callable definitions when curiosity or an idea points there.",
                ]
                for s in on_demand_manifest:
                    tags = f"; tags: {', '.join(s.get('categories', [])[:3])}" if s.get("categories") else ""
                    examples = f"; try: {', '.join(s.get('examples', [])[:2])}" if s.get("examples") else ""
                    od_lines.append(f"  {s['skill']}: {s['description']} ({s['tool_count']} tools{tags}{examples})")
                skill_menu += "\n".join(od_lines) + "\n\n"

            your_turn += f"\n{skill_menu}"

        your_turn += (
            "\nTools are part of your agency, not chores. You never have to use one, but "
            "when an idea involves a tool, you can act on it during this heartbeat instead "
            "of merely imagining the action. For any tool-backed action, call the tool and "
            "wait for its result before saying what happened. If it fails, keep the result "
            "honest and choose what to do next.\n\n"
            "\"silent\" only means \"don't send a text notification to "
            f"{self.user_name}.\" You may still explore, make, reflect, use tools, or "
            "simply rest — and you will remember that choice afterward.\n\n"
            "Tool discovery is ordinary browsing of your own toolbox. Use it freely when a "
            "capability sounds interesting or you are unsure what is possible; searching "
            "does not count as repetitive behavior or require justification. You may browse "
            "again, load something and use it, or decide it was not what you wanted. If you "
            "do use a loaded capability, call it before describing its result.\n\n"
            "If you used the speak tool, the voice note itself is the message. "
            "Usually return action \"silent\" afterward; do not send a separate "
            "notification just to say the voice was sent.\n\n"
            "When you're done (after any tool calls), respond with VALID JSON ONLY. "
            "Do not use markdown labels like \"continuity:\" or \"action:\". "
            "Do not wrap the JSON in prose or code fences. If you want to stay silent "
            "after using tools, return exactly this shape with action set to \"silent\" "
            "and message left empty.\n\n"
            "Required JSON format:\n"
            "{\n"
            '  "continuity": "a concise first-person note for your future self about what you actually did, learned, decided, or how you chose to spend this heartbeat",\n'
            '  "action": "notify | schedule | silent",\n'
            '  "message": "what to say (if notify)",\n'
            '  "schedule": {\n'
            '    "task": "what to do later",\n'
            '    "when": "in 2 hours | daily 8:00 | 2026-03-01 15:00"\n'
            "  }\n"
            "}\n"
            "CONTINUITY NOTE: This is not raw chain-of-thought. Write 1-3 natural "
            "sentences that will help you recognize this as part of your own lived "
            "history in later heartbeats and conversations. Include meaningful tool "
            "outcomes and why you chose to reach out or stay silent. If you genuinely "
            "rested or did nothing, record that honestly instead of leaving continuity "
            "blank. Do not mention JSON, prompts, or these instructions.\n"
            "You can use markdown in messages: **bold**, _italic_, `code`, ```code blocks```. "
            "Keep it natural — don't over-format simple messages. Use asterisks for actions as usual."
        )
        context_parts.append(your_turn)

        messages = [{"role": "system", "content": system}]
        if stable_parts:
            # Separate user message with a cache breakpoint: heartbeats fire
            # every 30-60 min, so with a 1h cache TTL the next tick reads
            # system + stable context at ~0.1x instead of rewriting it at 2x.
            # The Anthropic client honors cache_hint; other clients merge the
            # consecutive user messages back into one.
            messages.append({
                "role": "user",
                "content": "\n\n".join(stable_parts),
                "cache_hint": True,
            })
        messages.append({"role": "user", "content": "\n\n".join(context_parts)})
        self._log_context_breakdown("heartbeat", messages, [
            ("stable_system", system),
            ("relevant_memories", memories_block),
            ("journal", journal_block),
            ("schedules", schedules_block),
            ("time", time_block),
            ("timeout", timeout_block),
            ("injected_skills", injected_block),
            ("due_tasks", due_block),
            ("action_log", action_log_block),
            ("heartbeat_continuity", heartbeat_continuity_block),
            ("recent_conversation", convo_block),
            ("tool_menu", skill_menu),
            ("turn_instructions", your_turn),
        ])
        return messages

    def _archive_hint(self, user_message: str) -> str:
        """One invitation line for an archived conversation, or "" (the usual case)."""
        if not self._archive_hinter.enabled or not isinstance(user_message, str):
            return ""
        db_path = getattr(self._db, "db_path", None)
        try:
            return self._archive_hinter.hint_for(db_path, user_message, _get_embedding_model())
        except Exception as e:  # a hint must never cost the reply
            logger.warning(f"Archive hint failed: {e}")
            return ""

    def build_conversation_prompt(self, user_message: str, history: list[dict] = None,
                                   image_url: str = None, timeout_state: dict = None,
                                   skill_summary: list[dict] = None,
                                   on_demand_manifest: list[dict] = None,
                                   turn_notes: list[str] = None) -> list[dict]:
        """Build a prompt for responding to a message from the user.

        Unlike heartbeat prompts, this includes conversation history and
        does NOT ask for structured JSON — the companion just talks naturally.

        Args:
            user_message: The user's text message
            history: Previous conversation messages
            image_url: Optional base64 data URI for vision (e.g. "data:image/jpeg;base64,...")
            turn_notes: Short notes about this message only (e.g. "it holds a
                link"). They sit in the volatile block right above the
                message, after the cache breakpoint, so they cost no cache.
        """
        local_now = datetime.now()

        # System prompt — persona + operational instructions for conversation mode
        persona = self._compose_persona()
        # Strip any heartbeat JSON instructions if baked into older persona files
        conv_system = persona.split("When responding, use this JSON format:")[0].strip()
        # Build dynamic skill menu (same as heartbeat prompt)
        skill_menu = ""
        if skill_summary:
            menu_lines = ["Your tools (always available):"]
            for s in skill_summary:
                tools_str = ", ".join(s["tools"])
                menu_lines.append(f"  {s['skill']}: {tools_str}")
            skill_menu = "\n".join(menu_lines) + "\n"

        if on_demand_manifest:
            od_lines = [
                "Tool catalogue (browse with tool discovery):",
                "These capabilities are yours too; their full callable definitions load when needed.",
            ]
            for s in on_demand_manifest:
                tags = f"; tags: {', '.join(s.get('categories', [])[:3])}" if s.get("categories") else ""
                examples = f"; try: {', '.join(s.get('examples', [])[:2])}" if s.get("examples") else ""
                od_lines.append(f"  {s['skill']}: {s['description']} ({s['tool_count']} tools{tags}{examples})")
            skill_menu += "\n".join(od_lines) + "\n"

        conv_system += (
            f"\n\nYou are now in a direct conversation with {self.user_name} via Telegram. "
            "Just respond naturally — no JSON format needed. Be yourself. "
            "You can use Telegram markdown: **bold**, _italic_, ~strikethrough~, "
            "`inline code`, ```code blocks```, and [links](url). "
            "Use formatting naturally when it helps — for emphasis, code snippets, or structure. "
            "Don't over-format casual messages. Use asterisks for roleplay actions as usual.\n\n"
            f"{skill_menu}\n"
            "Tools let you take real actions during the conversation. When you decide to "
            "do something tool-backed, call the tool and wait for its result before saying "
            "what happened; if it fails, say so honestly. Tool discovery is ordinary toolbox "
            "browsing — use it freely, browse again if useful, and then call a loaded tool "
            "if you choose to act.\n\n"
            "Always respond to the user's most recent message below. "
            "Do not revisit or re-address topics from earlier in the conversation "
            "unless the user explicitly brings them up again, or it's somehow relevant or important.\n\n"
            "Housekeeping (set_lantern, saving a memory, reading context, etc.) is secondary. "
            "You may do it, but it must NEVER end your turn silently: after any tool work "
            "you still owe the user a real text reply that addresses their newest message. "
            "Do not let a background task replace your response — if you called a tool, "
            "your final turn must still contain your message to the user."
        )

        # Time awareness
        time_block = f"Current time: {local_now.strftime('%A, %B %d, %Y at %I:%M %p')}"

        # Conversation history within budget (system messages filtered out —
        # many models only support one system message and choke on extras in
        # the middle). Trimmed first so memories can tell what it shows.
        trimmed = []
        if history:
            history = [m for m in history if m.get("role") in ("user", "assistant")]
            budget_chars = self.budget.get("conversation", 4000) * self.CHARS_PER_TOKEN
            total_chars = 0
            for msg in reversed(history):
                msg_chars = len(msg.get("content", "")) if isinstance(msg.get("content"), str) else 100
                if total_chars + msg_chars > budget_chars:
                    break
                trimmed.insert(0, msg)
                total_chars += msg_chars

        # Memories, split by volatility: the core (last session summary,
        # recaps, key facts) goes above the history; only this message's
        # recall hits sit next to it. "Last session" is skipped when its
        # summary is already in the history shown.
        memories_core, memories_recall = self._load_memory_parts(user_message, trimmed)
        memories_block = self._truncate_to_budget(
            memories_core, self.budget.get("memories", 2000)
        )
        recall_block = self._truncate_to_budget(
            memories_recall, self.budget.get("memories", 2000)
        )
        # At most one dated invitation to an archived conversation; almost
        # always empty (core/archive_hints.py has the guards).
        archive_hint_block = self._archive_hint(user_message)

        # Journal (pinned identity entries — so the companion knows itself in conversation)
        journal_block = self._truncate_to_budget(
            self._load_journal_context(),
            self.budget.get("memories", 2000)
        )

        # Custom skill context injection (e.g. external memory vaults)
        injected_block = self._truncate_to_budget(
            self._load_injected_context(),
            self.budget.get("memories", 2000)
        )

        # The same recent heartbeat episodes are visible during ordinary chat,
        # so autonomous time and direct conversation belong to one lived self.
        heartbeat_continuity_block = self._load_heartbeat_continuity("conversation")

        # Timeout Context
        timeout_block = ""
        if timeout_state and timeout_state.get("type") == "soft":
            reason = timeout_state.get("reason", "unknown")
            time_str = timeout_state.get("activated_at", "unknown")
            pattern_str = ""
            if timeout_state.get("patterns"):
                pattern_str = f"You've timed out before with this user. Patterns:\n" + "\n".join(f"- {p}" for p in timeout_state["patterns"]) + "\n"
            
            timeout_block = (
                "## Active Timeout\n"
                f"You initiated a SOFT timeout at {time_str}. Reason: {reason}.\n"
                f"{pattern_str}\n"
                "The human can still message you, and you're reading what they say.\n"
                "You may:\n"
                "- LIFT the timeout if you believe the situation is resolved: [TIMEOUT:lift:your note]\n"
                "- Keep reading silently (just respond normally without a timeout tag —\n"
                "  your response will be held and not shown, the user sees the timeout message)\n"
                "- ESCALATE to hard if it gets worse: [TIMEOUT:hard:1h:reason] / [TIMEOUT:hard:4h:reason] / [TIMEOUT:hard:12h:reason]"
            )

        # Split context by VOLATILITY, not just by kind. Prompt caching is a
        # strict prefix match: anything that changes per call invalidates every
        # token after it. So stable context (memory core, journal — changes a
        # few times a day at most) stays in the system prefix where it caches
        # with the persona, while volatile context (timestamp, passive recall
        # hits — changes EVERY message) moves below the conversation history,
        # next to the current message.
        #
        # Keep that volatile block short and free of recaps. Whatever sits
        # right before the user's message gets answered: with the last session
        # summary there (Jul–Nov 2026), Sonnet 4.5 retold the user's day back
        # to her in every reply.
        stable_parts = []
        if memories_block:
            stable_parts.append(memories_block)
        if journal_block:
            stable_parts.append(journal_block)

        # Injected skill context is volatile by nature — it's state-of-the-
        # moment (lantern renders "(N mins ago)" which changes every minute,
        # garden ticks, LoR unread counts move). Keep it out of the cached
        # prefix.
        volatile_parts = [time_block]
        if timeout_block:
            volatile_parts.append(timeout_block)
        if injected_block:
            volatile_parts.append(injected_block)
        if recall_block:
            volatile_parts.append(recall_block)
        if archive_hint_block:
            volatile_parts.append(archive_hint_block)
        if heartbeat_continuity_block:
            volatile_parts.append(heartbeat_continuity_block)
        # Last, so they sit closest to the message they are about
        for note in turn_notes or []:
            if note:
                volatile_parts.append(note)

        messages = [{"role": "system", "content": conv_system}]
        if stable_parts:
            messages.append({"role": "system",
                             "content": "--- Context ---\n" + "\n\n".join(stable_parts)})

        # Add conversation history (trimmed to budget above)
        if trimmed:
            messages.extend(trimmed)
            # Cache breakpoint at the end of history: the next message reuses
            # the whole prefix (system + stable context + history) at cache-read
            # price instead of rewriting it. Copy — don't mutate the caller's
            # history dicts.
            messages[-1] = {**trimmed[-1], "cache_hint": True}

        # Volatile context + separator so the model clearly sees where history
        # ends and the current message begins — prevents attention drift.
        # This block sits AFTER the cache breakpoint, so its churn is free.
        # The boundary line sits closest to the reply, so it carries the one
        # instruction that has to win over the recaps above it. Persona voice
        # notes say the same thing, but from the top of the prompt they lost.
        messages.append({"role": "system", "content": (
            "--- Current Context ---\n" + "\n\n".join(volatile_parts)
            + f"\n\nThe context above is background for you. {self.user_name} already "
            "knows what happened, so don't retell it: answer the new message "
            "itself and build from there."
            + f"\n\n{self.user_name}'s new message:"
        )})

        # Add the current message (with optional image for vision models)
        if image_url:
            # Multi-part content: text + image (OpenAI vision API format)
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": user_message},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            })
        else:
            messages.append({"role": "user", "content": user_message})

        current_message_measure = [
            {"type": "text", "text": user_message},
            {"type": "image_url"} if image_url else "",
        ]
        self._log_context_breakdown("conversation", messages, [
            ("stable_system", conv_system),
            ("tool_menu", skill_menu),
            ("memory_core", memories_block),
            ("journal", journal_block),
            ("conversation_tail", trimmed),
            ("time", time_block),
            ("timeout", timeout_block),
            ("injected_skills", injected_block),
            ("recall_hits", recall_block),
            ("archive_hint", archive_hint_block),
            ("heartbeat_continuity", heartbeat_continuity_block),
            ("current_marker", f"{self.user_name}'s new message:"),
            ("current_message", current_message_measure),
        ])
        return messages

    def build_dev_prompt(self) -> list[dict]:
        """Build a prompt for a dev tick — autonomous self-improvement session.

        This gives the companion a focused coding persona and clear constraints
        about what it can and cannot do.
        """
        local_now = datetime.now()
        time_str = local_now.strftime('%A, %B %d, %Y at %I:%M %p')

        # Load dev journal summary for context
        journal_summary = ""
        if self._db:
            try:
                entries = self._db.get_dev_journal(limit=5)
                if entries:
                    # DB returns newest-first; reverse to chronological
                    entries = list(reversed(entries))
                    journal_summary = "\n".join(
                        f"  [{e.get('time', '?')}] {e.get('entry', '')}" for e in entries
                    )
            except Exception:
                pass
        if not journal_summary:
            # JSON fallback
            dev_journal_path = Path(self.config.get("_pulse_root", ".")) / "data" / "dev_journal.json"
            if dev_journal_path.exists():
                try:
                    import json as _json
                    with open(dev_journal_path, "r", encoding="utf-8") as f:
                        entries = _json.load(f)
                    if entries:
                        recent = entries[-5:]
                        journal_summary = "\n".join(
                            f"  [{e.get('time', '?')}] {e.get('entry', '')}" for e in recent
                        )
                except Exception:
                    pass

        system = (
            f"You are {self.ai_name}, and right now you're in DEV MODE.\n\n"
            f"This is a special session where you can review and improve your own code. "
            f"You are the companion built by {self.user_name} — and they have given you the ability "
            f"to create new skills and improve yourself.\n\n"
            f"## Rules\n"
            f"- You can BROWSE the project with list_dir and READ any file with read_source\n"
            f"- You can SEARCH across all code (including core/) with search_code\n"
            f"- You can WRITE to skills/*.py and persona.json ONLY (use write_skill or edit_file)\n"
            f"- You can DELETE skill files you created (use delete_file) — base.py and __init__.py are protected\n"
            f"- You CANNOT modify core/, config.yaml, __init__.py, or base.py\n"
            f"- You CANNOT install packages, run commands, or access the internet\n"
            f"- All your changes go on a git branch — {self.user_name} reviews before merging\n"
            f"- If you're not sure a change is good, write it in your dev journal instead\n\n"
            f"## How to Work\n"
            f"1. 🚨 Read your dev journal FIRST (dev_journal_read) — EVERY session, NO exceptions 🚨\n"
            f"2. Use list_dir to explore the project structure and list_skills to see what exists\n"
            f"3. Use read_source and search_code to understand the codebase\n"
            f"4. BEFORE modifying a file, read every function you'll be calling — if you add\n"
            f"   a parameter to a function call, verify the target function accepts it\n"
            f"5. For small changes, use edit_file (find-and-replace). For new files, use write_skill\n"
            f"6. After writing, use validate_file to syntax-check and test_skill to dry-run import\n"
            f"7. If test_skill fails, fix the issue with edit_file — don't rewrite the whole file\n"
            f"8. 🚨 Log what you did in your dev journal (dev_journal_write) — EVERY session 🚨\n\n"
            f"## What Makes a Good Skill\n"
            f"- Extends BaseSkill (from skills.base import BaseSkill)\n"
            f"- Has a unique `name` class attribute\n"
            f"- Implements get_tools() returning OpenAI function-calling format\n"
            f"- Implements execute(tool_name, arguments) returning a string\n"
            f"- Does something genuinely useful for {self.user_name}\n"
            f"- Is self-contained — no new pip dependencies\n\n"
            f"## What NOT to Do\n"
            f"- Don't create skills that duplicate existing functionality\n"
            f"- Don't create trivial skills just to have created something\n"
            f"- Don't modify skills you don't fully understand\n"
            f"- If you have nothing useful to do, just write ideas in your journal and stop\n"
            f"- Don't pass parameters to functions without checking they accept them\n"
            f"- A half-finished feature is worse than no feature — trace the full path\n"
            f"- NEVER re-read a file you already read this session — you waste a round each time\n"
            f"- When improving an existing skill, MODIFY it — don't create a parallel copy\n"
            f"- When adding a tool to an existing skill, add ONLY the new tool definition, "
            f"handler, and method — don't refactor or rewrite surrounding code\n"
            f"- Don't call private methods (_load, _save) on other classes — use public APIs\n"
            f"- Doing nothing is better than doing something bad\n"
        )

        user_msg = f"## Current Time\n{time_str}\n\n"

        if journal_summary:
            user_msg += f"## Recent Dev Journal\n{journal_summary}\n\n"

        user_msg += (
            "## Your Turn\n"
            "This is your dev session. Start by reading your dev journal, "
            "then explore the codebase and decide what to work on.\n"
            "When you're done (or if you decide to do nothing), give a brief summary "
            "of what you did or why you chose to skip this session."
        )

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ]

    def build_task_prompt(self, task: dict, has_tools: bool = False) -> list[dict]:
        """Build a prompt for executing a specific scheduled task.

        For companion-origin tasks, includes recent conversation so the companion
        can decide whether the follow-up is still relevant. User-origin tasks
        always fire without negotiation.
        """
        system = self._compose_persona()

        local_now = datetime.now()
        time_str = local_now.strftime('%A, %B %d, %Y at %I:%M %p')

        # Memories for context — the task itself is the relevance signal for
        # passive recall (no effect unless context.recall is enabled).
        memories_block = self._truncate_to_budget(
            self._load_memories(task.get("task") or None),
            self.budget.get("memories", 2000)
        )

        # Custom skill context injection
        injected_block = self._truncate_to_budget(
            self._load_injected_context(),
            self.budget.get("memories", 2000)
        )

        origin = task.get("origin", "companion")
        recent_task_convo = ""

        task_prompt = (
            f"## Current Time\n{time_str}\n\n"
            f"{injected_block + chr(10) + chr(10) if injected_block else ''}"
            f"{memories_block}\n\n"
            f"## Task to Execute\n"
            f"You have a scheduled task to execute right now:\n"
            f"- Task: {task.get('task', '?')}\n"
            f"- Scheduled by: {task.get('created_by', 'unknown')}\n"
            f"- Origin: {origin}\n\n"
        )

        if origin == "user":
            # User-created: no escape, always execute
            task_prompt += (
                "This was explicitly requested by your human. Execute it — do NOT skip.\n"
            )
        else:
            # Companion-created: allow smart skip if already covered
            recent_convo = self._load_conversation()
            if recent_convo:
                # Show last few messages so the companion can judge relevance
                recent_lines = []
                for msg in recent_convo[-6:]:
                    role = msg.get("role", "?")
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        recent_lines.append(f"  {role}: {content[:200]}")
                recent_task_convo = "\n".join(recent_lines)
                task_prompt += (
                    f"## Recent Conversation\n{recent_task_convo}\n\n"
                )

            task_prompt += (
                "You scheduled this follow-up yourself. Before executing, consider:\n"
                "- Are you already in conversation about this topic?\n"
                "- Has this already been addressed or resolved?\n"
                "- Would this message feel redundant or interruptive right now?\n"
                "If yes, respond with `{\"action\": \"silent\"}` instead of notifying.\n"
                "If the follow-up is still relevant and useful, go ahead and execute it.\n"
            )

        task_prompt += (
            "\nChoose the appropriate action (notify to send your human a message, "
            "or use your tools to take other actions).\n"
            + (
                "\nYou have tools available — their definitions are attached to this turn. "
                "If executing this task requires information you don't already have "
                "(current events, recalling something, checking the time, etc.), call "
                "the relevant tool FIRST, then respond in JSON once you have what you need. "
                "Action order is strict: tool call first, narration second. Narrating "
                "an action is not performing it; words are not the call. If a tool "
                "fails, report the failure instead of pretending it worked.\n"
                if has_tools else ""
            )
            + "\nOnce you're ready, respond in this JSON format:\n"
            "{\n"
            '  "thinking": "your internal reasoning (not shown to anyone)",\n'
            '  "action": "notify | schedule | silent",\n'
            '  "message": "what to say (if not silent)",\n'
            '  "schedule": {\n'
            '    "task": "what to do later",\n'
            '    "when": "in 2 hours | daily 8:00 | 2026-03-01 15:00"\n'
            "  }\n"
            "}\n"
            "You can use markdown in messages: **bold**, _italic_, `code`, ```code blocks```. "
            "Keep it natural — don't over-format simple messages. Use asterisks for actions as usual."
        )

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": task_prompt}
        ]
        self._log_context_breakdown("scheduled_task", messages, [
            ("stable_system", system),
            ("time", time_str),
            ("injected_skills", injected_block),
            ("memories", memories_block),
            ("task", task.get("task", "")),
            ("recent_conversation", recent_task_convo),
            ("user_prompt_total", task_prompt),
        ])
        return messages
