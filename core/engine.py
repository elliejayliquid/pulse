"""
Pulse Engine - the heartbeat loop.

This is the main orchestrator. It:
1. Runs a heartbeat timer (free-think ticks)
2. Checks for due scheduled tasks
3. Builds context and prompts the companion via llama-server
4. Dispatches actions to channels (toast, Telegram, etc.)
"""

import asyncio
import json
import logging
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from core.failures import failure_log_path, record_failure
from core.llm import LLMClient, PulseResponse
from core.llm_errors import classify_llm_error, describe_llm_error
try:
    from core.llm_anthropic import AnthropicClient
except ImportError:
    AnthropicClient = None
from core.llm_openai import OpenAIResponsesClient
from core.chat_log import ChatLog
from core.context import ContextManager
from core.scheduler import ScheduleManager
from core.recap_task import RecapTask
from core.archive_enrichment import run_one_idle_enrichment
from core.archive_summaries import run_one_tier2_step, tier2_settings
from core.turns import TurnLock

logger = logging.getLogger(__name__)

# heartbeat.away_mode values (see PulseEngine.__init__)
AWAY_MODES = ("always", "taper", "once")
HEARTBEAT_STATE_FILE = "heartbeat_state.json"
# Taper doubles the wait per unanswered heartbeat, capped so a long absence
# still gets an occasional heartbeat instead of drifting off to days.
TAPER_MAX_DOUBLINGS = 5            # 30 min interval -> at most 16 h
TAPER_MAX_SECONDS = 24 * 3600


# Told to the companion next to the message itself, after the cached part of
# the prompt, because the human may switch between channels at any time.
_SOURCE_NOTES = {
    "app": "(This message came through the Pulse app rather than Telegram. Regular Markdown works there.)",
}


def _text(text: str | None) -> dict | None:
    return {"type": "text", "text": text} if text and text.strip() else None


def _tools(names: list[str]) -> dict | None:
    return {"type": "tools", "names": list(dict.fromkeys(names))} if names else None


class PulseEngine:
    """Main engine that drives the heartbeat loop."""

    def __init__(self, config: dict, channels: dict, skill_registry=None,
                 llm_endpoint: str = None, api_key: str = ""):
        """
        Args:
            config: Parsed config.yaml
            channels: Dict of channel_name -> Channel instance
            skill_registry: Optional SkillRegistry for tool-calling in conversations
            llm_endpoint: OpenAI-compatible API endpoint (from LlamaServer or cloud)
            api_key: API key for cloud providers (empty for local)
        """
        self.config = config
        self.channels = channels
        self.skill_registry = skill_registry
        self.db = config.get("_db")
        self.runtime_status = config.get("_runtime_status")

        # What the human sees, for the app (core/chat_log.py)
        self.chat_log = None
        self.media_store = None  # set by the app channel: keeps pictures and voice notes for it
        if self.db:
            self.chat_log = ChatLog(self.db, config.get("_persona_name"))
            self.chat_log.backfill()

        # Initialize core components
        model_config = config.get("model", {})
        provider_config = config.get("provider", {})
        provider_type = provider_config.get("type", "local")
        server_config = config.get("server", {})
        endpoint = llm_endpoint or f"http://{server_config.get('host', '127.0.0.1')}:{server_config.get('port', 8012)}/v1"

        # Model name: from provider config for API, from model config for local
        if provider_type != "local" and provider_config.get("model"):
            model_name = provider_config["model"]
        else:
            model_name = model_config.get("model_file", "default")

        # Token usage tracker (only meaningful for cloud APIs, but always safe)
        from core.usage import UsageTracker
        usage_tracker = UsageTracker(config)

        # top_k is an optional sampler (local llama.cpp / OpenRouter / Anthropic).
        # OpenAI's API rejects it, so it's only forwarded to the clients that
        # accept it. None unless explicitly configured.
        top_k = model_config.get("top_k")

        def make_client(model: str):
            """This provider's client class, on the given model."""
            if provider_type in ("anthropic", "bedrock"):
                if AnthropicClient is None:
                    raise RuntimeError(
                        f"{provider_type.title()} provider selected, but the anthropic package is not installed."
                    )
                return AnthropicClient(
                    endpoint=endpoint,
                    model_name=model,
                    temperature=model_config.get("temperature", 0.7),
                    max_tokens=model_config.get("max_response_tokens", 1024),
                    top_p=model_config.get("top_p", 1.0),
                    top_k=top_k,
                    api_key=api_key,
                    usage_tracker=usage_tracker,
                    cache_ttl=provider_config.get("cache_ttl", "5m"),
                    cache_automatic=provider_config.get("cache_automatic", False),
                    cache_diagnostics=provider_config.get("cache_diagnostics", False),
                    native_tool_search=provider_config.get("native_tool_search", True),
                    provider_type=provider_type,
                )
            elif provider_type == "openai":
                return OpenAIResponsesClient(
                    endpoint=endpoint,
                    model_name=model,
                    temperature=model_config.get("temperature", 0.7),
                    max_tokens=model_config.get("max_response_tokens", 1024),
                    top_p=model_config.get("top_p", 1.0),
                    frequency_penalty=model_config.get("frequency_penalty", 0.0),
                    presence_penalty=model_config.get("presence_penalty", 0.0),
                    api_key=api_key,
                    usage_tracker=usage_tracker,
                    reasoning=model_config.get("reasoning", False),
                    reasoning_effort=model_config.get("reasoning_effort", ""),
                )
            else:
                return LLMClient(
                    endpoint=endpoint,
                    model_name=model,
                    temperature=model_config.get("temperature", 0.7),
                    max_tokens=model_config.get("max_response_tokens", 1024),
                    frequency_penalty=model_config.get("frequency_penalty", 0.0),
                    presence_penalty=model_config.get("presence_penalty", 0.0),
                    top_p=model_config.get("top_p", 1.0),
                    top_k=top_k,
                    api_key=api_key,
                    usage_tracker=usage_tracker,
                    reasoning=model_config.get("reasoning", False),
                    reasoning_effort=model_config.get("reasoning_effort", ""),
                    provider_type=provider_type,
                    provider_routing=provider_config.get("routing"),
                    cache_ttl=provider_config.get("cache_ttl", "5m"),
                )
        self.llm = make_client(model_name)
        self.llm._provider_name = provider_type

        # Optional summarizer LLM, for context-compression calls only.
        # provider.summarization_model runs _summarize_conversation on a cheaper
        # model of the same provider (same client class, different model name).
        # Compression is mechanical ("You are a summarizer"), not identity-
        # bearing, so this saves cost without changing who the persona is.
        # Everything else stays on self.llm. A byline is added inside
        # _summarize_conversation so future readers know which model wrote it.
        # Local llama-server serves one model per endpoint, so it can't apply
        # there: that's logged and the persona's own model is used.
        summarizer_model = (provider_config.get("summarization_model") or "").strip()
        self.summarizer_llm = self.llm
        if summarizer_model and summarizer_model != model_name:
            if provider_type == "local":
                logger.info(
                    "provider.summarization_model is ignored for the local provider "
                    "(llama-server serves one model per endpoint); summaries use "
                    f"the persona's own model ({model_name})."
                )
            else:
                self.summarizer_llm = make_client(summarizer_model)
                self.summarizer_llm._provider_name = provider_type
                logger.info(f"Summarizer LLM: routing _summarize_conversation to {summarizer_model} (persona stays on {model_name})")

        self.max_tool_rounds = model_config.get("max_tool_rounds", 5)
        self.default_tool_loop_mode = model_config.get("tool_loop_mode", "capped")
        # Some models (e.g. reasoning-only OpenRouter routes) reject the tools
        # param entirely — offering it 404s. provider.supports_tools: false
        # makes this persona run in plain-chat mode (no tool calls).
        self.tools_enabled = provider_config.get("supports_tools", True)
        if not self.tools_enabled:
            logger.info("Tools disabled (provider.supports_tools=false) — plain-chat mode")
        self.context = ContextManager(config)
        self.scheduler = ScheduleManager(config)

        # Wire journal skill into context manager (if available)
        if skill_registry:
            journal_skill = skill_registry.get_skill("journal")
            if journal_skill:
                self.context.set_journal_skill(journal_skill)

            # Wire context-injectable skills (config: context.inject_skills)
            inject_names = config.get("context", {}).get("inject_skills", [])
            if inject_names:
                inject_skills = []
                for name in inject_names:
                    skill = skill_registry.get_skill(name)
                    if skill:
                        inject_skills.append(skill)
                        logger.info(f"Context injection: {name}")
                    else:
                        logger.warning(f"Context inject_skills: '{name}' not found, skipping")
                if inject_skills:
                    self.context.set_inject_skills(inject_skills)

        heartbeat_config = config.get("heartbeat", {})
        self._heartbeat_randomize = heartbeat_config.get("randomize", False)
        self._heartbeat_min = heartbeat_config.get("interval_min_minutes", 20) * 60
        self._heartbeat_max = heartbeat_config.get("interval_max_minutes", 45) * 60
        fixed_interval = heartbeat_config.get("interval_minutes", 120) * 60
        self.interval = self._roll_heartbeat_interval(fixed_interval)
        self.quiet_start = heartbeat_config.get("quiet_hours_start", 23)
        self.quiet_end = heartbeat_config.get("quiet_hours_end", 8)
        self.startup_checkin = heartbeat_config.get("startup_checkin", True)
        self._heartbeat_debug = heartbeat_config.get("debug", False)
        # Away mode: what heartbeats do while the human is quiet.
        #   always: fire every interval (default, the classic behaviour)
        #   taper:  each unanswered heartbeat waits twice as long as the last
        #   once:   one heartbeat, then none until the human writes again
        # /heartbeat <mode> overrides it until /heartbeat default. A human
        # message (or a manual /heartbeat) resets the unanswered count.
        raw_away = str(heartbeat_config.get("away_mode", "always") or "always").strip().lower()
        if raw_away not in AWAY_MODES:
            logger.warning(f"heartbeat.away_mode '{raw_away}' is not one of {AWAY_MODES}; using 'always'")
            raw_away = "always"
        self._away_mode_config = raw_away
        self._away_mode_override: str | None = None
        self._unanswered_heartbeats = 0
        self._manual_quiet = False  # /quiet sticky toggle — only /quiet clears it
        # The /heartbeat override, the unanswered count and /quiet survive
        # restarts (deploys, a libc update bouncing the unit at 6am): they live
        # in data/heartbeat_state.json and are loaded back here.
        state_path = config.get("paths", {}).get("heartbeat_state")
        persona_dir = config.get("_persona_dir")
        if not state_path and persona_dir:
            state_path = str(Path(persona_dir) / "data" / HEARTBEAT_STATE_FILE)
        self._heartbeat_state_path = Path(state_path) if state_path else None
        self._load_heartbeat_state()
        self._heartbeat_in_progress = False
        self._heartbeat_skipped = False

        # Dev tick — autonomous self-improvement
        dev_config = config.get("dev_tick", {})
        self.dev_tick_enabled = dev_config.get("enabled", False)
        self.dev_tick_interval = dev_config.get("interval_minutes", 720) * 60  # default 12h
        self.dev_tick_max_rounds = dev_config.get("max_rounds", 8)
        self.dev_tick_schedule = dev_config.get("schedule_time", "")  # e.g. "20:00"
        self._pulse_root = str(Path(config.get("_pulse_root", ".")).resolve())

        # Auto-recap — writes a story-so-far summary after a session wraps up.
        # A safety net for when the companion doesn't call save_recap itself.
        # Off unless auto_recap.enabled is set.
        recap_config = config.get("auto_recap", {}) or {}
        self.auto_recap_enabled = bool(recap_config.get("enabled", False))
        self.recap_task = RecapTask(
            self,
            inactivity_minutes=recap_config.get("inactivity_minutes", 120),
            cooldown_hours=recap_config.get("cooldown_hours", 4),
            min_messages=recap_config.get("min_messages", 4),
        )

        self._running = False
        self._stop_event = asyncio.Event()

        # Activity tracking — heartbeat only fires after silence
        self._last_activity = 0.0   # timestamp of last message exchange
        # Last real message from the user. Heartbeats don't touch it (they do
        # reset _last_activity), so auto-recap can measure quiet time from it.
        self._last_conversation_at = 0.0
        self._started_at = 0.0
        self._next_heartbeat_target = None
        self._last_tick_at = None
        self._last_tick_action = None
        self._last_tick_summary = None
        self._last_error = None
        self._tts_ready = True

        enrichment_config = config.get("enrichment", {})
        self._enrichment_idle_seconds = max(
            0,
            int(enrichment_config.get("idle_after_seconds", 300) or 300),
        )
        self._last_enrichment_status = None
        self._tier2_status = None


        # Action log — tracks what the companion does each heartbeat
        self._action_log_path = Path(
            config.get("paths", {}).get("action_log", "data/action_log.json")
        )
        self._action_log_max = 20  # keep last 20 actions
        self._last_parse_notice = 0.0  # rate-limits the HB-PARSE / TASK-PARSE notice
        self._llm_error_notice_at: dict[str, float] = {}  # kind → last notice (rate limit)

    def _llm_error_kind(self) -> str | None:
        """What the last failed LLM call needs from the human, if anything."""
        return classify_llm_error(getattr(self.llm, "last_error", ""))

    async def _report_llm_failure(self, where: str) -> str | None:
        """Tell the human plainly when a call failed for a reason only they can fix.

        Out of credits, a rejected key, or no access to the model: the engine
        would otherwise just go quiet ("→ silent (no response)"), heartbeat
        after heartbeat. Sends one notice per kind per hour. where is
        "heartbeat" or "task". Returns the kind, or None for transient errors.
        """
        kind = self._llm_error_kind()
        if not kind:
            return None
        name = self.context.ai_name
        error = getattr(self.llm, "last_error", "") or ""
        record_failure(failure_log_path(self.config), self.config.get("_persona_name", name),
                       f"<{where}: llm {kind}>", error[:300])
        now = time.time()
        if now - self._llm_error_notice_at.get(kind, 0.0) >= 3600:
            self._llm_error_notice_at[kind] = now
            ptype = self.config.get("provider", {}).get("type")
            await self._dispatch(PulseResponse(
                action="notify", message=describe_llm_error(kind, ptype, name)))
        return kind

    async def _report_parse_failure(self, kind: str, tools_used: list[str] | None = None) -> None:
        """Make an unreadable heartbeat / scheduled-task reply visible.

        PulseResponse.from_llm_output already sent nothing raw and logged a
        preview. This adds a failures.jsonl entry, an action-log entry (so the
        companion sees it on its next tick), and a short notice to the user,
        at most once an hour per persona. kind is "heartbeat" or "task".
        """
        what = "heartbeat" if kind == "heartbeat" else "scheduled-task"
        name = self.context.ai_name
        record_failure(failure_log_path(self.config), self.config.get("_persona_name", name),
                       f"<{kind}: parse>", f"{what} reply couldn't be parsed; nothing was sent")
        self._log_action("parse_error", tools_used,
                         f"{what} reply couldn't be read, so nothing was sent (details in the log)")
        now = time.time()
        if now - self._last_parse_notice >= 3600:
            self._last_parse_notice = now
            tag = "HB-PARSE" if kind == "heartbeat" else "TASK-PARSE"
            await self._dispatch(PulseResponse(
                action="notify",
                message=(f"⚠️ {tag}: {name}'s {what} reply couldn't be read, "
                         "so nothing was sent. Details are in the log."),
            ))

    def _available_tools(self) -> list:
        """Full tool list for scheduled tasks, or [] when the model can't do tool calls."""
        if not self.tools_enabled or not self.skill_registry:
            return []
        return self.skill_registry.get_all_tools()

    _URL_RE = re.compile(r"https?://[^\s<>()\[\]]+", re.IGNORECASE)

    def _link_note(self, message: str, tools_on: bool) -> str:
        """A note for a message that carries a link.

        A link in the human's message is only text: nothing opens it. In a
        roleplay voice a companion would write "*clicking the link* *reading*"
        and then describe a page he never saw. This note sits right above
        the message and says plainly what reading takes. It changes no tool
        definitions, so the provider's prompt cache stays warm: fetch_url
        stays where it already is (always loaded, see WebSearchSkill).
        """
        if not message:
            return ""
        urls = list(dict.fromkeys(self._URL_RE.findall(message)))
        if not urls:
            return ""
        shown = ", ".join(u.rstrip(".,!?;:'\"") for u in urls[:3])
        user = self.context.user_name
        can_fetch = bool(
            tools_on and self.skill_registry
            and "web_search" in getattr(self.skill_registry, "skills", {})
        )
        if can_fetch:
            return (
                f"## Link in this message\n"
                f"{user} sent a link: {shown}\n"
                "You haven't seen this page yet. Its content reaches you only "
                "when fetch_url returns it. If you want to talk about what the page says, "
                "fetch it first and speak from what came back. If the fetch fails, "
                f"tell {user} you couldn't open it. Roleplay like *reading* "
                "matches a fetch that actually happened."
            )
        return (
            f"## Link in this message\n"
            f"{user} sent a link: {shown}\n"
            "You can't open links right now, so you only know what the message "
            f"itself says about this page. Tell {user} that, if it matters."
        )

    def _resolve_tool_loop_params(self) -> tuple[str, int]:
        """Resolve tool loop mode and budget based on skills in play.
        
        Priority: persona config override > skill class default > engine default.
        If ANY active skill is 'unlimited', the session is unlimited.
        For 'capped', use the highest budget among active skills.
        """
        mode = self.default_tool_loop_mode
        budget = self.max_tool_rounds
        
        if not self.skill_registry:
            return mode, budget
        
        skills_config = self.config.get("skills", {})
        
        # Check all registered skills (not just used — we don't know what
        # the model will call in advance)
        for skill in self.skill_registry.get_all_skills():
            # Persona config override takes priority
            skill_conf = skills_config.get(skill.name, {})
            skill_mode = skill_conf.get("tool_loop_mode", "") or skill.tool_loop_mode
            skill_budget = skill_conf.get("tool_loop_budget", 0) or skill.tool_loop_budget
            
            if skill_mode == "unlimited":
                mode = "unlimited"
            if skill_budget > budget:
                budget = skill_budget
        
        return mode, budget

    def _roll_heartbeat_interval(self, fixed: int = 0) -> int:
        """Pick the next heartbeat interval in seconds.

        If randomize is enabled, returns a random value between min and max.
        Otherwise returns the fixed interval.
        """
        if self._heartbeat_randomize:
            interval = random.randint(self._heartbeat_min, self._heartbeat_max)
            logger.info(f"Next heartbeat interval: {interval // 60} minutes")
            return interval
        return fixed or self.interval

    def _mark_activity(self) -> None:
        """Reset the silence clock and next heartbeat target."""
        self._last_activity = time.time()
        self._update_next_heartbeat_target()

    # ── Away mode ────────────────────────────────────────────

    @property
    def away_mode(self) -> str:
        """The active away mode: the /heartbeat override, else the config value."""
        return self._away_mode_override or self._away_mode_config

    def set_away_mode(self, mode: str | None) -> str:
        """Override the away mode (None = back to the config value).

        The override is saved, so it outlasts restarts. Returns the mode now
        in effect.
        """
        if mode is not None and mode not in AWAY_MODES:
            raise ValueError(f"away mode must be one of {AWAY_MODES}")
        self._away_mode_override = None if mode == self._away_mode_config else mode
        logger.info(f"Away mode: {self.away_mode}"
                    + (" (override)" if self._away_mode_override else " (config)"))
        self._save_heartbeat_state()
        self._update_next_heartbeat_target()
        return self.away_mode

    def set_manual_quiet(self, on: bool) -> bool:
        """Turn /quiet mode on or off. Saved, so it outlasts restarts."""
        self._manual_quiet = bool(on)
        logger.info(f"Quiet mode {'on' if self._manual_quiet else 'off'}")
        self._save_heartbeat_state()
        return self._manual_quiet

    def _load_heartbeat_state(self) -> None:
        """Restore /heartbeat override, unanswered count and /quiet from disk.

        A missing or unreadable file just means the defaults. An override that
        is no longer valid, or now matches the config, is dropped.
        """
        path = getattr(self, "_heartbeat_state_path", None)
        if not path or not path.is_file():
            return
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning(f"Couldn't read {path.name} ({e}); heartbeat state starts fresh")
            return
        if not isinstance(state, dict):
            return
        override = state.get("away_mode_override")
        if override in AWAY_MODES and override != self._away_mode_config:
            self._away_mode_override = override
        try:
            self._unanswered_heartbeats = max(0, int(state.get("unanswered_heartbeats") or 0))
        except (TypeError, ValueError):
            self._unanswered_heartbeats = 0
        self._manual_quiet = bool(state.get("manual_quiet", False))
        if self._away_mode_override or self._manual_quiet or self._unanswered_heartbeats:
            logger.info(
                f"Restored heartbeat state: away mode {self.away_mode}"
                + (" (override)" if self._away_mode_override else "")
                + f", {self._unanswered_heartbeats} unanswered"
                + (", quiet mode on" if self._manual_quiet else "")
            )

    def _save_heartbeat_state(self) -> None:
        """Atomically write the heartbeat state. Never raises."""
        path = getattr(self, "_heartbeat_state_path", None)
        if not path:
            return
        state = {
            "away_mode_override": self._away_mode_override,
            "unanswered_heartbeats": self._unanswered_heartbeats,
            "manual_quiet": self._manual_quiet,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
            tmp.replace(path)
        except OSError as e:
            logger.warning(f"Couldn't save {path.name}: {e}")

    def _away_interval(self) -> int | None:
        """Seconds of silence before the next automatic heartbeat.

        None means "wait for the human": in 'once' mode after one unanswered
        heartbeat. In 'taper' mode every unanswered heartbeat doubles the wait.
        """
        n = self._unanswered_heartbeats
        mode = self.away_mode
        if mode == "once" and n >= 1:
            return None
        if mode == "taper" and n:
            return min(self.interval * (2 ** min(n, TAPER_MAX_DOUBLINGS)), TAPER_MAX_SECONDS)
        return self.interval

    def _update_next_heartbeat_target(self) -> None:
        wait = self._away_interval()
        self._next_heartbeat_target = (
            self._last_activity + wait if wait is not None and self._last_activity else None
        )

    def _human_is_back(self) -> None:
        """A human message or manual /heartbeat: heartbeats start fresh."""
        if self._unanswered_heartbeats:
            logger.info(f"Human is back after {self._unanswered_heartbeats} unanswered heartbeat(s)")
            self._unanswered_heartbeats = 0
            self._save_heartbeat_state()

    def _startup_checkin_skip_reason(self) -> str | None:
        """Why the startup check-in should stay silent, or None to run it.

        /quiet, or an away mode that is holding back (once: waiting; taper:
        stretched out) with heartbeats still unanswered.
        """
        if self._manual_quiet:
            return "quiet mode"
        if self.away_mode != "always" and self._unanswered_heartbeats > 0:
            return f"away mode '{self.away_mode}', {self._unanswered_heartbeats} unanswered"
        return None

    def heartbeat_waiting_for_human(self) -> bool:
        """True when away mode has paused automatic heartbeats until the human writes."""
        return self._away_interval() is None

    def turn(self) -> TurnLock:
        """Hold this (async with) around anything that talks to the model and
        changes the conversation, including delivering what its skills queued."""
        if "_turn_lock" not in self.__dict__:
            self._turn_lock = TurnLock()
        return self._turn_lock

    async def run_heartbeat_tick(self, manual: bool = False):
        """Run one heartbeat and do the bookkeeping around it.

        Used by the main loop, the startup check-in and /heartbeat. A manual
        tick is the human asking for one: it ignores quiet hours and /quiet,
        resets the unanswered count, and doesn't count as unanswered itself.
        Returns the PulseResponse (or None if skipped). Raises RuntimeError if
        a heartbeat is already running.
        """
        if self._heartbeat_in_progress:
            raise RuntimeError("A heartbeat is already running.")
        self._heartbeat_in_progress = True
        try:
            async with self.turn():
                return await self._heartbeat_turn(manual)
        finally:
            self._heartbeat_in_progress = False

    async def _heartbeat_turn(self, manual: bool):
        """The body of run_heartbeat_tick, once it's this turn's go."""
        if manual:
            self._human_is_back()
        self._mark_activity()  # reset so the loop doesn't fire again meanwhile
        response = await self._do_heartbeat(manual=manual)
        self._last_tick_at = datetime.now(timezone.utc).isoformat()
        self._last_tick_action = response.action if response else "skipped"
        self._last_tick_summary = (response.message or "")[:120] if response else None
        if not manual and not self._heartbeat_skipped:
            self._unanswered_heartbeats += 1
            self._save_heartbeat_state()
            if self.away_mode != "always":
                logger.info(f"Unanswered heartbeats: {self._unanswered_heartbeats} (away mode: {self.away_mode})")
        self.interval = self._roll_heartbeat_interval()
        self._update_next_heartbeat_target()
        if self.heartbeat_waiting_for_human():
            logger.info("Away mode 'once': no more heartbeats until the human writes.")
        return response

    def _iso_from_timestamp(self, timestamp: float | None) -> str | None:
        if not timestamp:
            return None
        return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()

    def _runtime_status_payload(self) -> dict:
        telegram_ch = self.channels.get("telegram")
        scheduled_tasks = 0
        if self.scheduler:
            try:
                scheduled_tasks = self.scheduler.count_active()
            except Exception as e:
                logger.debug(f"Failed to count active schedules for status: {e}")
        return {
            "llm_available": getattr(self.llm, "_available", None),
            "tts_ready": self._tts_ready,
            "channels": list(self.channels.keys()),
            "uptime_seconds": (
                int(time.time() - self._started_at) if self._started_at else None
            ),
            "last_activity_at": self._iso_from_timestamp(self._last_activity),
            "last_tick_at": self._last_tick_at,
            "last_tick_action": self._last_tick_action,
            "last_tick_summary": self._last_tick_summary,
            "last_error": self._last_error,
            "next_heartbeat_in": (
                max(0, int(self._next_heartbeat_target - time.time()))
                if self._next_heartbeat_target else None
            ),
            "away_mode": self.away_mode,
            "unanswered_heartbeats": self._unanswered_heartbeats,
            "heartbeat_waiting_for_human": self.heartbeat_waiting_for_human(),
            "telegram_connected": (
                telegram_ch.is_connected
                if telegram_ch and hasattr(telegram_ch, "is_connected")
                else None
            ),
            "scheduled_tasks": scheduled_tasks,
            "enrichment": self._last_enrichment_status,
            "tier2_summaries": self._tier2_status,
        }

    async def _run_idle_enrichment_once(self, silence_seconds: float) -> dict | None:
        """Process at most one local archive chunk during genuine idle time."""
        if not self.db or silence_seconds < self._enrichment_idle_seconds:
            return None
        # A companion heartbeat takes priority when it is already due. (While
        # away mode waits for the human, no heartbeat is due: enrichment runs.)
        due = self._away_interval()
        if due is not None and silence_seconds >= due:
            return None
        try:
            result = await asyncio.to_thread(
                run_one_idle_enrichment,
                self.db.db_path,
            )
        except Exception as exc:
            logger.warning(f"Idle archive enrichment check failed: {exc}")
            self._last_enrichment_status = {
                "status": "error",
                "error": str(exc)[:200],
            }
            return None

        job = result.get("job") or {}
        if result.get("claimed"):
            self._last_enrichment_status = {
                "job_id": job.get("id"),
                "status": job.get("status"),
                "completed_chunks": job.get("completed_chunks", 0),
                "total_chunks": job.get("total_chunks", 0),
                "updated_at": job.get("updated_at"),
            }
            chunk = result.get("chunk") or {}
            if result.get("completed"):
                logger.info(
                    "Idle archive enrichment completed chunk %s (%s/%s)",
                    chunk.get("chunk_id", ""),
                    job.get("completed_chunks", 0),
                    job.get("total_chunks", 0),
                )
            else:
                logger.warning(
                    "Idle archive enrichment failed chunk %s: %s",
                    chunk.get("chunk_id", ""),
                    result.get("error", "unknown error"),
                )
        elif result.get("reason") == "archive_changed":
            self._last_enrichment_status = {
                "job_id": job.get("id"),
                "status": "outdated",
                "updated_at": job.get("updated_at"),
            }
        else:
            # No local Tier 1 work this tick: Tier 2 summaries may use it.
            await self._run_idle_summaries(silence_seconds)
        return result

    async def _run_idle_summaries(self, silence_seconds: float) -> None:
        """Opt-in Tier 2: archive notes, one summarizer call at a time while idle."""
        settings = tier2_settings(self.config)
        if settings.mode == "off":
            return
        started = time.time()
        while True:
            try:
                step = await asyncio.to_thread(
                    run_one_tier2_step,
                    self.db.db_path,
                    settings,
                    ai_name=self.context.ai_name,
                    user_name=self.context.user_name,
                )
            except Exception as exc:
                logger.warning(f"Tier 2 archive summary step failed: {exc}")
                self._tier2_status = {"status": "error", "error": str(exc)[:200]}
                return
            job = step.get("job") or {}
            self._tier2_status = {
                "job_id": job.get("id"),
                "status": job.get("status"),
                "reason": step.get("reason"),
                "detail": (step.get("detail") or job.get("last_error") or "")[:200],
                "completed_chunks": job.get("completed_chunks", 0),
                "total_chunks": job.get("total_chunks", 0),
                "completed_rollups": job.get("completed_rollups", 0),
                "total_rollups": job.get("total_rollups", 0),
                "tokens_used": job.get("tokens_used", 0),
                "token_cap": settings.token_cap,
            }
            if step.get("reason") in {"chunk", "rollup", "chunk_failed"}:
                logger.info(
                    "Tier 2 archive summary: %s (%s/%s chunks, %s/%s rollups, %s tokens)",
                    step.get("reason"),
                    job.get("completed_chunks", 0), job.get("total_chunks", 0),
                    job.get("completed_rollups", 0), job.get("total_rollups", 0),
                    job.get("tokens_used", 0),
                )
            elif step.get("reason") in {"gated", "token_cap", "overbilled", "summarizer_unavailable",
                                        "summarizer_rejected"}:
                logger.info("Tier 2 archive summaries waiting: %s",
                            self._tier2_status["detail"] or step.get("reason"))
            if not step.get("worked"):
                return
            # Keep going inside this tick's budget, but only while still idle.
            if time.time() - started >= settings.seconds_per_tick:
                return
            if time.time() - self._last_activity < self._enrichment_idle_seconds:
                return

    def _write_runtime_status(self, phase: str = "running", running: bool = True, **extra):
        if not self.runtime_status:
            return
        payload = self._runtime_status_payload()
        payload.update(extra)
        self.runtime_status.write(phase, running, **payload)

    def _log_action(self, action: str, tools_used: list[str] = None, summary: str = ""):
        """Append an entry to the heartbeat action log (ring buffer)."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        # Coerce None → "" so the DB's NOT NULL on summary doesn't fail when
        # callers pass response.message (which is None for silent actions).
        summary = summary or ""

        if self.db:
            try:
                self.db.save_action_log(timestamp, action, tools_used, summary)
                return
            except Exception as e:
                logger.warning(f"Failed to log action to DB: {e}")

        # Legacy JSON fallback
        log = []
        if self._action_log_path.exists():
            try:
                with open(self._action_log_path, "r", encoding="utf-8") as f:
                    log = json.load(f)
            except (json.JSONDecodeError, IOError):
                log = []

        log.append({
            "time": timestamp,
            "action": action,
            "tools": tools_used or [],
            "summary": (summary or "")[:120],
        })

        # Keep only the most recent entries
        log = log[-self._action_log_max:]

        try:
            self._action_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._action_log_path, "w", encoding="utf-8") as f:
                json.dump(log, f, indent=2)
        except IOError as e:
            logger.warning(f"Failed to write action log: {e}")

    def _estimate_payload_tokens(self, payload) -> int:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        if not text:
            return 0
        return max(1, len(text) // 4)

    def _log_tool_payload_breakdown(self, label: str, tools: list[dict] | None):
        if not tools:
            return
        total = self._estimate_payload_tokens(tools)
        rows = []
        for tool in tools:
            if isinstance(tool, dict):
                func = tool.get("function", {})
                name = func.get("name") or tool.get("name", "unknown")
            else:
                name = "unknown"
            rows.append((name, self._estimate_payload_tokens(tool)))
        rows.sort(key=lambda item: item[1], reverse=True)
        visible_limit = 24
        top = ", ".join(f"{name}~{tokens}" for name, tokens in rows[:visible_limit])
        remainder = len(rows) - visible_limit
        if remainder > 0:
            top += f", +{remainder} more"
        logger.info(
            f"Tool schema token breakdown [{label}]: "
            f"{len(tools)} tools, total~{total} | {top}"
        )

    async def _warmup_tts(self, tts_skill):
        try:
            await tts_skill.warmup()
        except Exception:
            pass
        self._tts_ready = True
        self._write_runtime_status(tts_ready=True)

    async def _interruptible_sleep(self, seconds: int):
        """Sleep that can be interrupted instantly by stop()."""
        deadline = time.time() + seconds
        while self._running and time.time() < deadline:
            if self.runtime_status and self.runtime_status.shutdown_requested(consume=True):
                logger.info("Shutdown requested by GUI sentinel.")
                self.stop()
                return
            timeout = min(1.0, max(0.0, deadline - time.time()))
            if timeout <= 0:
                return
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=timeout)
                return
            except asyncio.TimeoutError:
                pass

    def _in_quiet_hours(self) -> bool:
        """Check if we're in quiet hours (clock-based or manual /quiet toggle)."""
        if self._manual_quiet:
            return True
        hour = datetime.now().hour
        if self.quiet_start > self.quiet_end:
            # Wraps around midnight (e.g., 23-8)
            return hour >= self.quiet_start or hour < self.quiet_end
        else:
            return self.quiet_start <= hour < self.quiet_end

    # ── Timeouts ─────────────────────────────────────────────

    def _check_timeout_state(self) -> dict | None:
        """Check active timeout, handle hard->soft degradation."""
        if not self.db:
            return None
        timeout = self.db.get_active_timeout()
        if not timeout:
            return None
            
        if timeout["type"] == "hard" and timeout.get("expires_at"):
            expires = datetime.fromisoformat(timeout["expires_at"])
            if datetime.now() >= expires:
                # Expired -> Degrade to soft
                self.db.degrade_timeout(timeout["id"])
                logger.info(f"Hard timeout {timeout['id']} expired, degraded to soft.")
                timeout["type"] = "soft"
                timeout["degraded_at"] = datetime.now().isoformat()
                timeout["expires_at"] = None
        
        # Load history/patterns for prompt
        patterns = self.db.get_timeout_patterns()
        timeout["patterns"] = patterns
        return timeout

    def _activate_timeout(self, t_type: str, reason: str, duration_minutes: int = None) -> int:
        """Activate a timeout and return id."""
        if not self.db:
            return -1
        # Check if escalating
        active = self.db.get_active_timeout()
        escalated_from = active["id"] if active else None
        if active:
            self.db.lift_timeout(active["id"], lifted_by="system_escalation")
        
        tid = self.db.save_timeout(t_type, reason, pattern=None, 
                                   duration_minutes=duration_minutes,
                                   escalated_from=escalated_from)
        logger.info(f"Activated {t_type} timeout (id: {tid}). Reason: {reason}")
        return tid

    def _lift_timeout(self, note: str = '', lifted_by: str = 'model') -> bool:
        """Lift active timeout."""
        if not self.db:
            return False
        active = self.db.get_active_timeout()
        if active:
            res = self.db.lift_timeout(active["id"], lifted_by=lifted_by, note=note)
            if res:
                logger.info(f"Lifted timeout {active['id']} (by: {lifted_by}). Note: {note}")
            return res
        return False

    def _parse_timeout_tag(self, text: str) -> tuple[str, dict | None]:
        """Extract [TIMEOUT:...] tags and return cleaned text + tag info."""
        if not text:
            return text, None
            
        # Match [TIMEOUT:lift] or [TIMEOUT:lift:note]
        lift_match = re.search(r'\[TIMEOUT:lift(?::([^\]]*))?\]', text)
        if lift_match:
            note = lift_match.group(1) or ""
            cleaned = re.sub(r'\[TIMEOUT:lift(?::[^\]]*)?\]', '', text).strip()
            return cleaned, {"action": "lift", "note": note.strip()}
            
        # Match [TIMEOUT:soft:reason]
        soft_match = re.search(r'\[TIMEOUT:soft:([^\]]+)\]', text)
        if soft_match:
            reason = soft_match.group(1)
            cleaned = re.sub(r'\[TIMEOUT:soft:[^\]]+\]', '', text).strip()
            return cleaned, {"action": "activate", "type": "soft", "reason": reason.strip()}
            
        # Match [TIMEOUT:hard:Xh:reason]
        hard_match = re.search(r'\[TIMEOUT:hard:(\d+)h:([^\]]+)\]', text)
        if hard_match:
            hours = int(hard_match.group(1))
            reason = hard_match.group(2)
            # Clamp to allowed tiers (1, 4, 12), capped by config
            max_hours = self.config.get("timeout", {}).get("hard_max_hours", 12)
            valid_tiers = [1, 4, 12]
            # Find closest valid tier not exceeding max_hours
            allowed = [t for t in valid_tiers if t <= max_hours]
            if not allowed:
                allowed = [1]
            hours = min(allowed, key=lambda x: abs(x - hours))
            
            cleaned = re.sub(r'\[TIMEOUT:hard:\d+h:[^\]]+\]', '', text).strip()
            return cleaned, {"action": "activate", "type": "hard", "duration_minutes": hours * 60, "reason": reason.strip()}
            
        return text, None

    def _format_timeout_message(self, timeout_info: dict, is_new: bool = True) -> str:
        """Build user-facing timeout notification."""
        t_type = timeout_info.get("type", "soft")
        reason = timeout_info.get("reason", "No reason provided.")
        verb = "activated" if is_new else "active"
        if t_type == "hard":
            expires = timeout_info.get("expires_at", "")
            if expires:
                dt = datetime.fromisoformat(expires)
                hours_left = max(1, int((dt - datetime.now()).total_seconds() / 3600))
                duration_str = f" — {hours_left} hour{'s' if hours_left != 1 else ''}"
            else:
                duration_str = ""
            msg = f"🔇 Timeout (hard) {verb}{duration_str}\n{reason}\n\nI need to step away. After the timeout expires, I'll be able\nto read your messages again."
        else:
            msg = f"⏸️ Timeout (soft) {verb}\n{reason}\n\nYou can still send messages — I'm reading them."
        return msg

    async def _flush_pending_skill_output(self, deliver: bool = True):
        """Send or clear pending output from skills after non-conversation use.

        Heartbeat and scheduled tasks can trigger tools like speak or web_search,
        but their output goes through _dispatch (text only), not the Telegram
        message handler.  Without flushing, pending voices accumulate in the
        queue and leak into the next user message — the user gets a stale
        heartbeat voice mixed into a conversation reply.

        Voice messages are sent directly to the chat.  Web search sources/images
        are cleared (they don't make sense standalone without conversation context).
        deliver=False only clears: an app reply already has them in the chat log.
        """
        if not self.skill_registry:
            return

        telegram = self.channels.get("telegram") if deliver else None

        # TTS — send any queued voice messages
        tts_skill = self.skill_registry.get_skill("tts")
        if tts_skill and tts_skill.pending_voices:
            queued = tts_skill.pending_voices
            tts_skill.pending_voices = []
            if telegram and hasattr(telegram, "send_voice_file"):
                for ogg_path, _text in queued:
                    await telegram.send_voice_file(ogg_path)
            else:
                # No telegram channel — clean up temp files
                for ogg_path, _text in queued:
                    try:
                        ogg_path.unlink()
                    except Exception:
                        pass

        # Paint — send any finished artwork and clear history info
        paint_skill = self.skill_registry.get_skill("paint")
        if paint_skill:
            if paint_skill.pending_images:
                queued = list(paint_skill.pending_images)
                paint_skill.pending_images.clear()
                if telegram and hasattr(telegram, "send_photo"):
                    for img_path in queued:
                        await telegram.send_photo(img_path)
            if getattr(paint_skill, "pending_paint_info", None):
                paint_skill.pending_paint_info.clear()

        # Garden — send any snapshots
        garden_skill = self.skill_registry.get_skill("garden")
        if garden_skill and garden_skill.pending_images:
            queued = list(garden_skill.pending_images)
            garden_skill.pending_images.clear()
            if telegram and hasattr(telegram, "send_photo"):
                for img_path in queued:
                    await telegram.send_photo(img_path)

        # Stickers — send any queued stickers
        sticker_skill = self.skill_registry.get_skill("sticker")
        if sticker_skill and sticker_skill.pending_stickers:
            queued = list(sticker_skill.pending_stickers)
            sticker_skill.pending_stickers.clear()
            if telegram and hasattr(telegram, "send_sticker"):
                for sticker_id in queued:
                    await telegram.send_sticker(sticker_id)

        # Writing desk — send drafts shared during a heartbeat/task
        docs_skill = self.skill_registry.get_skill("documents")
        if docs_skill and getattr(docs_skill, "pending_files", None):
            if telegram and hasattr(telegram, "flush_desk_files"):
                await telegram.flush_desk_files()
            else:
                docs_skill.pending_files.clear()

        # Web search — clear (not useful standalone)
        web_skill = self.skill_registry.get_skill("web_search")
        if web_skill:
            web_skill.pending_sources.clear()
            web_skill.pending_images.clear()

    def _capture_pending_skill_text(self) -> str | None:
        """Snapshot pending voice/paint text before flush clears the queues.

        Returns a string suitable for conversation history, or None.
        """
        if not self.skill_registry:
            return None
        parts = []

        # TTS — voice transcripts
        tts_skill = self.skill_registry.get_skill("tts")
        if tts_skill and tts_skill.pending_voices:
            for _, text in tts_skill.pending_voices:
                parts.append(f"🔊 {text}")

        # Paint — painting titles/captions
        paint_skill = self.skill_registry.get_skill("paint")
        if paint_skill and getattr(paint_skill, "pending_paint_info", None):
            parts.extend(paint_skill.pending_paint_info)

        # Writing desk — drafts shared with the human
        docs_skill = self.skill_registry.get_skill("documents")
        if docs_skill and hasattr(docs_skill, "pending_history_lines"):
            parts.extend(docs_skill.pending_history_lines())

        return "\n".join(parts) if parts else None

    def _pending_parts(self) -> list[dict]:
        """What skills have queued for the human, as chat log parts."""
        if not self.skill_registry:
            return []

        def queued(skill: str, attr: str) -> list:
            return list(getattr(self.skill_registry.get_skill(skill), attr, None) or [])

        parts = [self._media({"type": "voice", "text": text}, path)
                 for path, text in queued("tts", "pending_voices")]
        sources = queued("web_search", "pending_sources")
        if sources:
            parts.append({"type": "sources", "items": [{"title": s["title"], "url": s["url"]} for s in sources]})
        parts += [{"type": "image", "url": url} for url in queued("web_search", "pending_images")]
        for skill in ("paint", "garden"):
            parts += [self._media({"type": "image", "from": skill}, Path(str(p)))
                      for p in queued(skill, "pending_images")]
        parts += [{"type": "sticker", "id": s} for s in queued("sticker", "pending_stickers")]
        parts += [self._media({"type": "draft", "title": f["title"], "version": f["number"],
                               "filename": f["filename"]}, (f["data"], ".html"))
                  for f in queued("documents", "pending_files")]
        return parts

    def _media(self, part: dict, source) -> dict:
        """part, with a copy of its file kept for the app when it's in use."""
        store = getattr(self, "media_store", None)
        name = store.keep(source) if store else None
        return {**part, "media": name} if name else part

    def _log_event(self, author: str, origin: str, parts: list[dict | None],
                   client_id: str | None = None) -> int | None:
        """Add to the chat log, if there is one. A lone tool list isn't a message."""
        log = getattr(self, "chat_log", None)
        if log and any(p and p["type"] != "tools" for p in parts):
            return log.add(author, origin, parts, client_id=client_id)
        return None

    @staticmethod
    def _normalize_for_repeat(text: str) -> str:
        text = re.sub(r"^\s*\[(?:Heartbeat|Scheduled reminder)\]\s*", "", text or "")
        return re.sub(r"\s+", " ", text).strip().lower()

    def _suppress_repeat_notify(self, response: PulseResponse | None,
                                lookback: int = 3, threshold: float = 0.9) -> bool:
        """Hold back a heartbeat notify that repeats one of the last few
        assistant messages near-verbatim. The heartbeat sees chat history as a
        quoted transcript, and a model can mistake its own delivered reply for
        an answer it still owes (Sunshine re-sent a whole reply on 2026-11-26).

        Turns the response silent and says so in the continuity note, so the
        resident remembers the tick honestly. Returns True if suppressed.
        """
        if not response or response.action != "notify" or not response.message:
            return False
        candidate = self._normalize_for_repeat(response.message)
        if len(candidate) < 20:  # "*hugs*" twice is fine
            return False
        try:
            history = self.context._load_conversation()
        except Exception:
            return False
        recent = [m for m in history if m.get("role") == "assistant"][-lookback:]
        from difflib import SequenceMatcher
        for msg in reversed(recent):
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
            previous = self._normalize_for_repeat(content)
            if not previous:
                continue
            matcher = SequenceMatcher(None, candidate, previous, autojunk=False)
            if matcher.quick_ratio() < threshold:
                continue
            ratio = matcher.ratio()
            if ratio >= threshold:
                logger.warning(
                    f"Suppressing heartbeat notify: {ratio:.0%} identical to a "
                    f"recent assistant message: {response.message[:80]!r}"
                )
                note = (
                    "My notification was held back because it repeated a message "
                    f"I had already sent {self.context.user_name}."
                )
                response.continuity = (
                    f"{response.continuity.strip()} {note}".strip()
                    if getattr(response, "continuity", "") else note
                )
                response.action = "silent"
                response.message = ""
                return True
        return False

    def _save_heartbeat_to_history(self, voice_text: str | None,
                                   response: PulseResponse | None,
                                   prefix: str = "[Heartbeat] ",
                                   shown: list[dict] | None = None) -> list[int]:
        """Save what the companion said during a heartbeat/task to conversation history.

        Without this, the companion forgets what it said aloud (or as a
        notification) and repeats itself on the next tick. shown is what its
        skills sent (_pending_parts, taken before the queues were flushed).
        """
        said = response.message if response and response.action == "notify" else ""
        self._log_event("companion", "heartbeat" if prefix == "[Heartbeat] " else "reminder",
                        (shown or []) + [_text(said)])
        parts = []
        if voice_text:
            parts.append(voice_text)
        if response and response.action == "notify" and response.message:
            parts.append(f"{prefix}{response.message}")
        if not parts:
            return []

        history = self.context._load_conversation()
        history.append({
            "role": "assistant",
            "content": "\n".join(parts)
        })
        return self.context.save_conversation(history)

    async def _save_dev_tick_to_history(self, summary: str) -> list[int]:
        """Save a dev tick outcome so the companion can see its own background work."""
        summary = (summary or "").strip()
        if not summary:
            return []

        async with self.turn():
            history = self.context._load_conversation()
            history.append({
                "role": "assistant",
                "content": f"[Dev tick]\n{summary}",
            })
            self._log_event("companion", "dev_tick", [_text(summary)])
            return self.context.save_conversation(history)

    @staticmethod
    def _heartbeat_continuity_note(response: PulseResponse | None,
                                   tools_used: list[str] | None = None
                                   ) -> tuple[str, str]:
        """Return a compact episode note and its source.

        The preferred note is the model's explicit ``continuity`` field. Never
        fall back to provider reasoning or ``thinking``: those can contain raw
        scratchpad depending on the backend. Older/noncompliant models receive
        a small factual fallback so even a consciously quiet tick is not erased.
        """
        explicit_value = getattr(response, "continuity", "") or ""
        explicit = str(explicit_value).strip()
        if explicit:
            return explicit[:2000], "model"

        meaningful_tools = []
        for tool in tools_used or []:
            if tool in ContextManager.INFRASTRUCTURE_TOOLS:
                continue
            if tool not in meaningful_tools:
                meaningful_tools.append(tool)
        friendly_tools = ", ".join(
            tool.replace("_", " ") for tool in meaningful_tools
        )

        action = getattr(response, "action", "") or "silent"
        message = str(getattr(response, "message", "") or "").strip()
        if friendly_tools:
            if action == "notify":
                note = f"I used {friendly_tools}, then chose to reach out."
            elif action == "schedule":
                note = f"I used {friendly_tools}, then scheduled a follow-up."
            elif response is None:
                # response is None only when the model call itself failed
                note = (
                    f"I used {friendly_tools} during this heartbeat, but an error "
                    "on the model provider's side cut it short before I could finish."
                )
            else:
                note = f"I used {friendly_tools}, then chose to stay quiet."
            return note, "fallback"

        if action == "notify":
            if message:
                return f"I chose to reach out during this heartbeat: {message}"[:2000], "fallback"
            return "I chose to reach out during this heartbeat.", "fallback"
        if action == "schedule":
            return "I used this heartbeat to schedule a future follow-up.", "fallback"
        if response is not None:
            return (
                "I spent this heartbeat quietly and chose not to act or reach out.",
                "fallback",
            )
        return "", ""

    def _save_heartbeat_episode(self, response: PulseResponse | None,
                                tools_used: list[str] | None = None) -> int | None:
        """Persist a lived heartbeat without storing raw model reasoning."""
        if not self.db:
            return None
        note, note_source = self._heartbeat_continuity_note(response, tools_used)
        if not note:
            return None
        action = getattr(response, "action", "") or "silent"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        try:
            return self.db.save_heartbeat_episode(
                timestamp,
                action,
                note,
                tools=tools_used or [],
                note_source=note_source,
            )
        except Exception as e:
            logger.warning(f"Failed to save heartbeat continuity: {e}")
            return None

    @staticmethod
    def _is_voice_delivery_meta(response: PulseResponse | None) -> bool:
        """True when the final heartbeat notification only describes speak()."""
        if not response or response.action != "notify" or not response.message:
            return False
        msg = response.message.strip().lower()
        return (
            msg.startswith("voice message sent")
            or msg.startswith("voice sent")
            or msg.startswith("sent a voice")
            or msg.startswith("i sent a voice")
        )

    async def _dispatch(self, response: PulseResponse, queue_on_failure: bool = False) -> int | None:
        """Route a response to the appropriate channel.

        queue_on_failure (scheduled reminders): if Telegram can't be reached,
        the message goes to the channel's outbox and is delivered late,
        marked as delayed, instead of being lost.
        """
        tg_msg_id = None
        if response.action == "silent":
            logger.info("Companion chose to stay silent.")
            return tg_msg_id

        if response.action == "notify":
            # Send via toast AND Telegram (if available)
            sent = False
            telegram = self.channels.get("telegram")
            if telegram:
                tg_msg_id = await telegram.send(response.message, queue_on_failure=queue_on_failure)
                sent = True
            toast = self.channels.get("toast")
            if toast:
                await toast.send(response.message)
                sent = True
            if sent:
                logger.info(f"Notification sent: {response.message[:50]}...")
            else:
                logger.info(f"[No notification channels] {response.message[:80]}...")

        elif response.action == "schedule":
            if response.schedule_task and response.schedule_when:
                try:
                    entry = self.scheduler.add(
                        task=response.schedule_task,
                        created_by=f"{self.context.ai_name.lower()}-self",
                        when=response.schedule_when
                    )
                    logger.info(f"Self-scheduled: {entry['id']} — {response.schedule_task}")
                except ValueError as e:
                    logger.warning(f"Tried to self-schedule without a valid time: {e}")

        # Handle combined actions (e.g., notify AND schedule)
        if response.schedule_task and response.schedule_when and response.action != "schedule":
            try:
                entry = self.scheduler.add(
                    task=response.schedule_task,
                    created_by=f"{self.context.ai_name.lower()}-self",
                    when=response.schedule_when
                )
                logger.info(f"Also scheduled: {entry['id']} — {response.schedule_task}")
            except ValueError as e:
                logger.warning(f"Tried to schedule without a valid time: {e}")

        return tg_msg_id

    async def handle_message(self, message: str, source: str = "telegram",
                            image_url: str = None,
                            channel_message_id: int = None,
                            logged: bool = False) -> tuple[str, list[str], str, list[int]]:
        """Handle an incoming message and return the companion's response.

        This is for bidirectional chat (Telegram, future voice, etc.).
        Unlike heartbeat ticks, the companion responds naturally without JSON structure.

        All LLM calls run via asyncio.to_thread() so they don't block the
        event loop — this keeps Telegram polling alive during inference.

        Args:
            message: The user's message text
            source: Where the message came from ("telegram", "voice", etc.)
            image_url: Optional base64 data URI for an image (vision models)

        Returns:
            Tuple of (companion's response text, list of tools used, reasoning).
            `reasoning` is the captured chain of thought if the model exposed
            any (via reasoning_content / reasoning fields / <think> tags),
            otherwise an empty string. The channel decides whether to display
            it (gated on per-persona model.show_reasoning config).
            Text is None if LLM unavailable.
        """
        # Count as activity on arrival, even if a heartbeat is still finishing
        self._mark_activity()
        self._last_conversation_at = time.time()
        if not logged:
            self.log_incoming(message, source, image_url)
        async with self.turn():
            return await self._message_turn(message, source, image_url, channel_message_id)

    def log_incoming(self, message: str, source: str, image_url: str | None = None,
                     client_id: str | None = None) -> int | None:
        """Put the human's message in the chat log as it arrives."""
        image = self._media({"type": "image"}, image_url) if image_url else None
        return self._log_event("user", source, [image, _text(message)], client_id)

    async def _message_turn(self, message: str, source: str, image_url: str | None,
                            channel_message_id: int | None) -> tuple[str, list[str], str, list[int]]:
        """The body of handle_message, once it's this turn's go."""
        # Reset heartbeat timer — conversation is active, re-roll interval
        self.interval = self._roll_heartbeat_interval()
        self._human_is_back()
        self._mark_activity()
        self._last_conversation_at = time.time()
        # Manual quiet mode is sticky: it stays on across messages and
        # restarts so the companion can chat without free-think ticks. Only
        # /quiet again turns it back off.

        # Check timeout state
        timeout_state = self._check_timeout_state()
        if timeout_state and timeout_state.get("type") == "hard":
            # Hard timeout — block completely, don't even touch the LLM
            logger.info("Blocked by active hard timeout.")
            notice = self._format_timeout_message(timeout_state, is_new=False)
            self._log_event("system", source, [_text(notice)])
            return notice, [], "", []

        # is_available() is a sync HTTP call — run in thread to not block
        available = await asyncio.to_thread(self.llm.is_available)
        if not available:
            logger.warning(f"LLM server not available — can't respond to {source} message.")
            return None, [], "", []

        # Load conversation history
        history = self.context._load_conversation()

        # Build conversation prompt (with optional image)
        tools_on = bool(self.skill_registry) and self.tools_enabled
        skill_summary = self.skill_registry.get_skill_summary() if tools_on else []
        on_demand_manifest = self.skill_registry.get_on_demand_manifest() if tools_on else []
        link_note = self._link_note(message, tools_on)
        messages = self.context.build_conversation_prompt(
            message, history, image_url=image_url, timeout_state=timeout_state,
            skill_summary=skill_summary, on_demand_manifest=on_demand_manifest,
            turn_notes=[note for note in (link_note, _SOURCE_NOTES.get(source)) if note] or None,
        )
        logger.info(f"Sending {len(messages)} messages to LLM for {source} reply"
                     f"{' (with image)' if image_url else ''}...")

        # Get response — run in thread so we don't block the event loop!
        # If skills are available, use tool-calling mode; otherwise plain chat.
        tools_used = []
        tools = self.skill_registry.get_always_tools() if tools_on else []
        t0 = time.time()
        if tools:
            logger.info(f"Tool-calling mode: {len(tools)} tools available")
            self._log_tool_payload_breakdown(source, tools)
            tool_mode, tool_budget = self._resolve_tool_loop_params()
            reply, tools_used = await asyncio.to_thread(
                self.llm.chat_with_tools, messages, tools, self.skill_registry,
                max_rounds=tool_budget, loop_mode=tool_mode
            )
        else:
            response = await asyncio.to_thread(self.llm.chat, messages)
            reply = response.raw.strip() if response and response.raw else None
        elapsed = time.time() - t0
        logger.info(f"LLM {source} reply took {elapsed:.1f}s (tools: {', '.join(tools_used) if tools_used else 'none'})")

        # Capture the model's reasoning if it exposed any. The LLM client
        # populates `last_reasoning` from <think> tags / reasoning_content
        # / reasoning fields after every call. We pass it back so the
        # channel can decide whether to surface it (gated on per-persona
        # model.show_reasoning config).
        reasoning = getattr(self.llm, "last_reasoning", "") or ""
        if reasoning:
            logger.info(f"Reasoning captured: {len(reasoning)} chars — {reasoning[:120]!r}")

        # Safety net: strip <think> tags that reasoning models may include
        if reply:
            from core.llm import strip_think_tags
            reply = strip_think_tags(reply)
            
            # Parse timeout tags
            reply, tag_info = self._parse_timeout_tag(reply)
            if tag_info:
                if tag_info["action"] == "activate":
                    logger.info(f"Timeout tag detected in reply. Original text: {reply[:200]!r}")
                    duration = tag_info.get("duration_minutes")
                    self._activate_timeout(tag_info["type"], tag_info["reason"], duration_minutes=duration)
                    active = self.db.get_active_timeout()
                    reply = self._format_timeout_message(active) if active else "Timeout activated."
                elif tag_info["action"] == "lift":
                    logger.info(f"Timeout lift tag detected. Note: {tag_info['note']!r}. Remaining reply: {reply[:200]!r}")
                    self._lift_timeout(tag_info["note"])
                    if not reply.strip():
                        reply = f"▶️ Timeout lifted\n{tag_info['note']}"
            elif timeout_state and timeout_state.get("type") == "soft":
                # Soft timeout: model responded without a timeout tag.
                # Suppress the visible reply — user sees the timeout message.
                # The model's actual response is preserved in history (below)
                # so it remembers what it said internally.
                logger.info(f"Soft timeout: suppressing model response. Hidden reply: {reply[:300]!r}")
                self._soft_timeout_hidden_reply = reply
                reply = self._format_timeout_message(timeout_state, is_new=False)

        # Preserve spoken text / paint info in conversation history so the
        # companion remembers what it did.  When both skill output and text
        # exist, prepend the skill output so nothing is lost.
        skill_text = self._capture_pending_skill_text()

        if skill_text and reply:
            history_reply = f"{skill_text}\n{reply}"
        else:
            history_reply = reply or skill_text

        self._log_event("companion", source, self._pending_parts() + [_text(reply), _tools(tools_used)])

        # Persist the user's message to history even when there's no reply to
        # store. Otherwise an empty reply (e.g. wake-up housekeeping) silently
        # discards the incoming message, and the companion loses all memory of
        # it — exactly the "I never received your first message" symptom.
        timestamp = datetime.now().strftime("[%b %d, %I:%M %p]")
        image_note = " [sent an image]" if image_url else ""
        if not history_reply:
            history.append({"role": "user", "content": f"{timestamp} {message}{image_note}"})
            return None, tools_used, reasoning, self.context.save_conversation(history)

        # Update conversation history (store text only — images are too large to persist)
        # Timestamps help the companion understand temporal flow
        history.append({"role": "user", "content": f"{timestamp} {message}{image_note}"})
        history.append({"role": "assistant", "content": history_reply})

        # Auto-summarize when conversation approaches its token budget (~85%).
        # Read the budget from context.budget (auto-derived from max_context as
        # a proportion, or pinned via config.context_budget.conversation).
        conv_budget_tokens = self.context.budget.get("conversation", 4000)
        max_chars = int(conv_budget_tokens * 4 * 0.85)  # 4 chars/token, trigger at 85%
        total_chars = sum(len(m.get("content", "")) if isinstance(m.get("content"), str) else 100
                         for m in history)
        if total_chars > max_chars:
            logger.info(f"Conversation at ~{int(total_chars / (conv_budget_tokens * 4) * 100)}% of budget — summarizing...")
            history = await self._compress_history(history, total_chars, conv_budget_tokens * 4)

        new_db_ids = self.context.save_conversation(history)
        # Even after summarization starts a new session, the user message and
        # assistant reply are preserved at the end of `recent_tail`, so index -2 
        # correctly points to the newly inserted user message row.
        if channel_message_id and len(new_db_ids) >= 2:
            self.db.update_message_channel_id(new_db_ids[-2], channel_message_id)

        log_reply = reply or skill_text or "(voice-only)"
        logger.info(f"Replied to {source}: {log_reply[:50]}...")
        return reply, tools_used, reasoning, new_db_ids

    async def _compress_history(self, history: list[dict], total_chars: int,
                                budget_chars: int) -> list[dict]:
        """Summarize a long conversation and return the history to carry on with.

        Never loses messages: history is only shortened once its session has
        been archived. If the summary fails, everything stays as it is and the
        next message tries again (the prompt builder trims to budget by itself).
        """
        summary = await self._summarize_conversation(history)
        if not summary and total_chars <= budget_chars * 2:
            logger.warning("Summarization failed — keeping the full conversation, will retry next message.")
            return history

        # Archive the full conversation before it's replaced by the summary
        try:
            self.context.archive_conversation(history, summary=summary or "")
        except Exception as e:
            logger.warning(f"Conversation archive failed — keeping the full conversation: {e}")
            return history

        if not summary:
            # Failing for a long time: start a fresh session so the history
            # (and the summarizer's input) can't grow without limit.
            logger.warning("Summarization keeps failing — archived without a summary, keeping last 10 messages.")
            return history[-10:]

        # Save to persistent memory for cross-session continuity
        try:
            self.context.save_to_memory(summary)
        except Exception as e:
            logger.warning(f"Memory persistence failed (non-fatal): {e}")
        # Keep the last N exchanges so the companion doesn't lose the
        # most recent context right after summarization. Configurable
        # via context_budget.recent_tail_exchanges (default: 2 exchanges
        # = 4 messages). Verbose companions may want a larger tail.
        tail_exchanges = self.config.get("context_budget", {}).get(
            "recent_tail_exchanges", 2
        )
        tail_messages = max(2, tail_exchanges * 2)
        return [
            {"role": "user", "content": f"[Context] Previous conversation summary: {summary}"},
            {"role": "assistant", "content": "Got it, I remember. Let's continue."},
        ] + history[-tail_messages:]

    async def _summarize_conversation(self, history: list[dict]) -> str:
        """Summarize the conversation so far (for context compression)."""
        from core.llm import strip_think_tags

        ai_name = self.context.ai_name
        user_name = self.context.user_name

        conversation_text = "\n".join(
            f"{user_name if m['role'] == 'user' else ai_name}: {m['content']}"
            for m in history if m['role'] in ('user', 'assistant')
        )

        # Scale summary length to conversation size. The trigger threshold scales
        # with the budget, so on a large window we'll be summarizing 80+ verbose
        # messages — those need more breathing room than a single dense paragraph.
        msg_count = len([m for m in history if m['role'] in ('user', 'assistant')])
        if msg_count <= 10:
            length_guide = "2-3 sentences"
        elif msg_count <= 30:
            length_guide = "4-6 sentences"
        elif msg_count <= 60:
            length_guide = "a thorough paragraph (8-10 sentences)"
        else:
            length_guide = (
                "2-3 paragraphs (15-20 sentences), preserving distinct moments, "
                "shifts in tone, and emotional beats — not just topics covered"
            )

        summary_prompt = [
            {"role": "system", "content": (
                "You are a summarizer. Do NOT continue the conversation. "
                f"Do NOT respond as {ai_name}. Do NOT use emoji or roleplay. "
                f"Write a plain summary in {length_guide}."
            )},
            {"role": "user", "content": (
                f"Summarize this conversation in {length_guide}. "
                f"Focus on: topics discussed, decisions made, emotional tone, "
                f"and anything {ai_name} should remember for next time.\n\n"
                f"{conversation_text}"
            )}
        ]
        # Summaries are one-shot: use the uncached path where the client has
        # one (a cache entry for the whole old conversation is never read
        # again). provider.summarization_model routes this to a cheaper
        # model; otherwise summarizer_llm is self.llm.
        summarizer = self.summarizer_llm
        summary_chat = getattr(summarizer, "chat_uncached", summarizer.chat)
        response = await asyncio.to_thread(summary_chat, summary_prompt)
        if response and response.raw:
            summary = strip_think_tags(response.raw).strip()
            if summary:
                # Byline: if a different model wrote the summary, prefix it so future
                # readers (memory loads, archived conversations, next-instance context)
                # know that model authored this mechanical compression — NOT the persona.
                if self.summarizer_llm is not self.llm:
                    summary = f"[summarized by {self.summarizer_llm.model_name}]\n\n{summary}"
                logger.info(f"Conversation summarized: {summary[:80]}...")
                return summary
        return None

    async def _check_due_tasks(self) -> bool:
        """Check for and execute any due scheduled tasks.

        Returns True if any tasks were executed, False otherwise.
        This runs frequently (every 60s) so reminders fire on time.
        """
        due_tasks = self.scheduler.get_due_tasks()
        if not due_tasks:
            return False

        available = await asyncio.to_thread(self.llm.is_available)
        if not available:
            logger.warning("LLM server not available — can't execute due tasks.")
            return False

        tools = self._available_tools()

        for task in due_tasks:
            async with self.turn():
                await self._run_due_task(task, tools)

        return True

    async def _run_due_task(self, task: dict, tools: list) -> None:
        """Run one due reminder or recurring task."""
        logger.info(f"Executing due task: {task['task']}")
        messages = self.context.build_task_prompt(task, has_tools=bool(tools))

        response = None
        tg_msg_id = None
        tools_used = []
        if tools:
            self._log_tool_payload_breakdown("scheduled_task", tools)
            tool_mode, tool_budget = self._resolve_tool_loop_params()
            text, tools_used = await asyncio.to_thread(
                self.llm.chat_with_tools, messages, tools, self.skill_registry,
                max_rounds=tool_budget, loop_mode=tool_mode, autonomous=True
            )
            if tools_used:
                logger.info(f"Task tools used: {', '.join(tools_used)}")
            if text:
                response = PulseResponse.from_llm_output(text)
                tg_msg_id = await self._dispatch(response, queue_on_failure=True)
        else:
            response = await asyncio.to_thread(self.llm.chat, messages)
            if response:
                tg_msg_id = await self._dispatch(response, queue_on_failure=True)
        if response and response.parse_failed:
            await self._report_parse_failure("task", tools_used)
        elif response is None:
            await self._report_llm_failure("task")

        # Capture voice text BEFORE flushing (flush clears the queue)
        voice_text = self._capture_pending_skill_text()
        shown = self._pending_parts()

        # Flush pending voices/images so they don't leak into the next
        # user message (same issue as heartbeats — speak tool queues audio
        # but _dispatch only sends text)
        await self._flush_pending_skill_output()

        # Log the notification + voice into conversation history so the
        # companion remembers what it said
        db_ids = self._save_heartbeat_to_history(voice_text, response, prefix="[Scheduled reminder] ", shown=shown)
        if tg_msg_id and db_ids:
            self.db.update_message_channel_id(db_ids[-1], tg_msg_id)

        self.scheduler.mark_completed(task["id"])

    async def _send_heartbeat_debug(self, response, tools_used, elapsed_secs):
        """Send compact heartbeat outcome diagnostics to Telegram."""
        telegram = self.channels.get("telegram")
        if not telegram:
            return

        parts = [f"💭 Heartbeat ({elapsed_secs}s)"]

        if tools_used:
            unique_tools = ", ".join(dict.fromkeys(tools_used))
            parts.append(f"🔧 {unique_tools}")

        continuity_note, _ = self._heartbeat_continuity_note(response, tools_used)
        if continuity_note:
            parts.append(f'🧭 Remembers: "{continuity_note}"')

        if response:
            action = response.action or "silent"
            parts.append(f"→ {action}")
        else:
            kind = self._llm_error_kind()
            reason = {"credits": "out of credits", "auth": "API key rejected",
                      "model_access": "no access to the model"}.get(kind, "no response")
            parts.append(f"→ silent ({reason})")

        await telegram.send("\n".join(parts))

    async def _do_heartbeat(self, manual: bool = False):
        """Execute a single heartbeat tick (free-think).

        If skills are available, the companion can use tools (search memory,
        write journal, etc.) before deciding on an action. The final response
        is still parsed as JSON (PulseResponse) for dispatch. A manual tick
        (/heartbeat) was asked for by the human, so quiet hours don't apply.
        """
        logger.info("--- Heartbeat tick ---" + (" (manual)" if manual else ""))
        response = None
        self._heartbeat_skipped = True

        if not manual and self._in_quiet_hours():
            logger.info("Quiet hours — skipping heartbeat.")
            return None

        available = await asyncio.to_thread(self.llm.is_available)
        if not available:
            logger.warning("LLM server is not available — skipping tick.")
            return None
        self._heartbeat_skipped = False

        # Free-think tick — companion decides what to do
        if self.skill_registry and self.tools_enabled:
            shelf_names = self.skill_registry.get_heartbeat_shelf_names()
            tools = self.skill_registry.get_heartbeat_tools(shelf_names)
            if shelf_names:
                logger.info(f"Heartbeat tool shelf: {', '.join(shelf_names)}")
            skill_summary = self.skill_registry.get_skill_summary(tools)
            on_demand_manifest = self.skill_registry.get_on_demand_manifest(
                exclude_skills=set(shelf_names)
            )
            invitations = self.skill_registry.get_heartbeat_invitations(shelf_names)
        else:
            tools = []
            skill_summary = []
            on_demand_manifest = []
            invitations = []

        messages = self.context.build_heartbeat_prompt(
            has_tools=bool(tools), skill_summary=skill_summary,
            on_demand_manifest=on_demand_manifest,
            timeout_state=self._check_timeout_state(),
            invitations=invitations,
        )

        t0 = time.time()
        tools_used = []
        tg_msg_id = None

        if tools:
            # Tool-calling mode: companion can use tools, then gives JSON decision
            logger.info(f"Heartbeat with {len(tools)} tools available")
            self._log_tool_payload_breakdown("heartbeat", tools)
            tool_mode, tool_budget = self._resolve_tool_loop_params()
            text, tools_used = await asyncio.to_thread(
                self.llm.chat_with_tools, messages, tools, self.skill_registry,
                max_rounds=tool_budget, loop_mode=tool_mode, autonomous=True
            )
            elapsed = time.time() - t0
            if tools_used:
                logger.info(f"Heartbeat tools used: {', '.join(tools_used)}")
            logger.info(f"Heartbeat tick completed in {elapsed:.1f}s")

            # Capture voice text BEFORE flushing (flush clears the queue)
            voice_text = self._capture_pending_skill_text()
            shown = self._pending_parts()

            if text:
                response = PulseResponse.from_llm_output(text)
                if voice_text and self._is_voice_delivery_meta(response):
                    logger.info("Suppressing heartbeat voice-delivery meta notification.")
                    response.action = "silent"
                    response.message = ""
                self._suppress_repeat_notify(response)
                if self._heartbeat_debug:
                    await self._send_heartbeat_debug(
                        response, tools_used, int(elapsed)
                    )
                tg_msg_id = await self._dispatch(response)
                if response.parse_failed:
                    await self._report_parse_failure("heartbeat", tools_used)
                else:
                    self._log_action(response.action, tools_used, response.message)
            else:
                if self._heartbeat_debug:
                    await self._send_heartbeat_debug(
                        None, tools_used, int(elapsed)
                    )
                self._log_action("silent", tools_used)
                await self._report_llm_failure("heartbeat")

            # Flush pending skill output — send voices, clear web search leftovers
            await self._flush_pending_skill_output()

            # Save voice (and notification text) to conversation history so the
            # companion remembers what it said — prevents repeating itself
            db_ids = self._save_heartbeat_to_history(voice_text, response, shown=shown)
            if tg_msg_id and db_ids:
                self.db.update_message_channel_id(db_ids[-1], tg_msg_id)
        else:
            # Plain mode: no tools, just JSON response
            result = await asyncio.to_thread(self.llm.chat, messages)
            elapsed = time.time() - t0
            logger.info(f"Heartbeat tick completed in {elapsed:.1f}s")
            if result:
                response = result
                self._suppress_repeat_notify(response)
                if self._heartbeat_debug:
                    await self._send_heartbeat_debug(
                        response, tools_used, int(elapsed)
                    )
                tg_msg_id = await self._dispatch(response)
                if response.parse_failed:
                    await self._report_parse_failure("heartbeat")
                else:
                    self._log_action(response.action, summary=response.message)
                db_ids = self._save_heartbeat_to_history(None, response)
                if tg_msg_id and db_ids:
                    self.db.update_message_channel_id(db_ids[-1], tg_msg_id)
            else:
                if self._heartbeat_debug:
                    await self._send_heartbeat_debug(
                        None, tools_used, int(elapsed)
                    )
                await self._report_llm_failure("heartbeat")

        # Keep autonomous time and direct conversation in one lived history.
        # Record only after an actual model turn (a response or tool use); quiet
        # hours and unavailable-provider skips return above and are not falsely
        # described as experiences the resident had.
        if response is not None or tools_used:
            self._save_heartbeat_episode(response, tools_used)

        return response

    async def _do_dev_tick(self):
        """Execute a dev tick — autonomous self-improvement session.

        The companion gets agentic tools (read code, search, write skills) and
        works on a git branch. Changes are validated and committed, then the
        human is pinged for review. All writes are sandboxed to skills/ and
        persona.json.
        """
        import subprocess

        logger.info("=== Dev tick starting ===")
        dev_tick_unavailable_summary = (
            "I tried to run an autonomous dev tick, but the LLM server was not available."
        )

        # Dev ticks are silent background work — they bypass quiet hours.
        # Notifications (the approval ping) are sent regardless.

        available = await asyncio.to_thread(self.llm.is_available)
        if not available:
            await self._save_dev_tick_to_history(dev_tick_unavailable_summary)
            logger.warning("LLM server not available — skipping dev tick.")
            return

        # Only use dev tools during dev ticks (not the full skill registry)
        dev_skill = self.skill_registry.get_skill("dev") if self.skill_registry else None
        if not dev_skill:
            await self._save_dev_tick_to_history(
                "I tried to run an autonomous dev tick, but the dev skill was not available."
            )
            logger.warning("Dev skill not available — skipping dev tick.")
            return

        # Create a git branch for isolation
        persona_slug = self.context.ai_name.lower().replace(" ", "-")
        branch_name = f"{persona_slug}/dev-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        try:
            # Check for uncommitted changes first
            status = subprocess.run(
                ["git", "status", "--porcelain", "--", "skills/", "persona.json"],
                capture_output=True, text=True, cwd=self._pulse_root
            )
            if status.stdout.strip():
                await self._save_dev_tick_to_history(
                    "I tried to run an autonomous dev tick, but skipped because "
                    "there were uncommitted changes in skills/ or persona.json."
                )
                logger.warning("Uncommitted changes in skills/ — skipping dev tick to avoid conflicts.")
                return

            subprocess.run(
                ["git", "checkout", "-b", branch_name],
                capture_output=True, text=True, cwd=self._pulse_root, check=True
            )
            logger.info(f"Created dev branch: {branch_name}")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to create dev branch: {e}")
            await self._save_dev_tick_to_history(
                f"I tried to run an autonomous dev tick, but could not create branch `{branch_name}`."
            )
            return

        try:
            # Build dev tools (only the dev skill's tools)
            dev_tools = dev_skill.get_tools()

            # Build a dev-specific skill registry that only has dev tools
            class _DevRegistry:
                """Minimal registry that only routes to the dev skill."""
                def get_all_tools(self):
                    return dev_tools
                def execute(self, tool_name, arguments):
                    return dev_skill.execute(tool_name, arguments)

            dev_registry = _DevRegistry()

            # Build the dev tick prompt
            messages = self.context.build_dev_prompt()

            # Run the agentic loop with dev tools only
            logger.info(f"Dev tick: {len(dev_tools)} tools available, max {self.dev_tick_max_rounds} rounds")
            text, tools_used = await asyncio.to_thread(
                self.llm.chat_with_tools, messages, dev_tools, dev_registry,
                max_rounds=self.dev_tick_max_rounds,
            )

            if tools_used:
                logger.info(f"Dev tick tools used: {', '.join(tools_used)}")

            # Check if any files were actually written
            diff_result = subprocess.run(
                ["git", "diff", "--name-only"],
                capture_output=True, text=True, cwd=self._pulse_root
            )
            changed_files = [f for f in diff_result.stdout.strip().split("\n") if f]

            # Also check for new untracked files in skills/
            untracked = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard", "skills/"],
                capture_output=True, text=True, cwd=self._pulse_root
            )
            new_files = [f for f in untracked.stdout.strip().split("\n") if f]

            all_changed = changed_files + new_files

            if all_changed:
                # Commit changes on the dev branch
                subprocess.run(
                    ["git", "add"] + all_changed,
                    cwd=self._pulse_root, check=True
                )

                commit_msg = f"[{persona_slug}-dev] {text[:100] if text else 'Dev tick changes'}"
                subprocess.run(
                    ["git", "commit", "-m", commit_msg],
                    capture_output=True, text=True, cwd=self._pulse_root, check=True
                )
                logger.info(f"Dev tick committed {len(all_changed)} file(s) on {branch_name}")

                # Notify human for review
                summary = (
                    f"Hey! I did some coding on branch `{branch_name}`.\n"
                    f"Changed files: {', '.join(all_changed)}\n"
                    f"Tools used: {', '.join(dict.fromkeys(tools_used)) if tools_used else 'none'}\n"
                    f"Have a look when you get a chance?"
                )
                if text:
                    summary += f"\n\nMy notes: {text}"

                telegram = self.channels.get("telegram")
                tg_msg_id = None
                if telegram:
                    tg_msg_id = await telegram.send(summary)
                toast = self.channels.get("toast")
                if toast:
                    await toast.send(f"Dev tick: {len(all_changed)} file(s) on {branch_name}")

                db_ids = await self._save_dev_tick_to_history(summary)
                if tg_msg_id and db_ids and self.db:
                    self.db.update_message_channel_id(db_ids[-1], tg_msg_id)
                self._log_action("dev_tick", tools_used, f"branch: {branch_name}, files: {len(all_changed)}")
            else:
                logger.info("Dev tick: no files changed.")
                summary = (
                    "I ran an autonomous dev tick; no files changed.\n"
                    f"Tools used: {', '.join(dict.fromkeys(tools_used)) if tools_used else 'none'}"
                )
                if text:
                    summary += f"\n\nMy notes: {text}"
                await self._save_dev_tick_to_history(summary)
                self._log_action("dev_tick_noop", tools_used, "no changes")

        except Exception as e:
            logger.error(f"Dev tick failed: {e}", exc_info=True)
            await self._save_dev_tick_to_history(
                f"I ran an autonomous dev tick, but it failed: {str(e)[:200]}"
            )
            self._log_action("dev_tick_error", summary=str(e)[:120])
        finally:
            # Always switch back to main, regardless of what happened
            try:
                subprocess.run(
                    ["git", "checkout", "main"],
                    capture_output=True, text=True, cwd=self._pulse_root, check=True
                )
                logger.info("Switched back to main branch.")
            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to switch back to main: {e}")

    async def run(self):
        """Main loop — runs forever until stopped.

        Three loops in one:
        - Fast loop: checks for due scheduled tasks every 60s (so reminders fire on time)
        - Slow loop: free-think heartbeat ticks on the configured interval (e.g., every 30m)
        - Dev loop: autonomous self-improvement ticks (e.g., every 12h)
        """
        self._running = True
        self._stop_event.clear()
        self._started_at = time.time()
        self._last_tick_at = None
        self._last_tick_action = None
        self._last_tick_summary = None
        self._last_error = None
        self._next_heartbeat_target = None
        self._tts_ready = True
        logger.info("Pulse engine starting...")
        self._write_runtime_status("starting", True)
        if self._heartbeat_randomize:
            logger.info(f"Heartbeat interval: {self._heartbeat_min // 60}-{self._heartbeat_max // 60} minutes (randomized)")
        else:
            logger.info(f"Heartbeat interval: {self.interval // 60} minutes")
        logger.info(f"Quiet hours: {self.quiet_start}:00 - {self.quiet_end}:00")

        # Determine TTS startup-preparation state before the first status write.
        # With lazy loading (the default), warmup returns without loading a model.
        tts_skill = None
        if self.skill_registry:
            tts_skill = self.skill_registry.get_skill("tts")
            if tts_skill and hasattr(tts_skill, "warmup"):
                self._tts_ready = False

        # Check LLM server availability
        if self.llm.is_available():
            logger.info("LLM server is reachable!")
            self._write_runtime_status("running", True, llm_available=True)
        else:
            logger.warning("LLM server is not available — will retry on each tick.")
            self._write_runtime_status("running", True, llm_available=False)

        # Prepare TTS in the background. Configured preloading pays the cold-start
        # cost now; the default lazy path simply marks TTS ready for first use.
        # Fire-and-forget — failures fall back to lazy loading.
        if tts_skill:
            asyncio.create_task(self._warmup_tts(tts_skill))

        # Start the silence clock — heartbeat fires after interval_minutes of no activity
        self._mark_activity()

        # Optional startup check-in. Skipped when the restored state says the
        # human asked for silence (/quiet) or away mode is holding back
        # (once: waiting; taper: stretched out) — a restart they didn't ask
        # for shouldn't wake the companion up.
        if self.startup_checkin:
            reason = self._startup_checkin_skip_reason()
            if reason:
                logger.info(f"Skipping startup check-in ({reason}).")
                await self._check_due_tasks()
            else:
                logger.info("Running startup check-in...")
                await self._check_due_tasks()
                await self.run_heartbeat_tick()
        self._write_runtime_status()

        # Main loop — wake up every 60s to check schedules,
        # heartbeat fires only after enough silence (no messages exchanged)
        scheduler_interval = 60  # seconds — check for due tasks every minute
        ticks_since_dev = 0
        # Dev tick scheduling: either at a specific time or on an interval
        dev_ticks = 0
        dev_tick_ran_today = False
        if self.dev_tick_enabled:
            if self.dev_tick_schedule:
                logger.info(f"Dev ticks enabled: daily at {self.dev_tick_schedule}")
            else:
                dev_ticks = self.dev_tick_interval // scheduler_interval
                logger.info(f"Dev ticks enabled: every {self.dev_tick_interval // 60} minutes")

        while self._running:
            await self._interruptible_sleep(scheduler_interval)

            if not self._running:
                break

            if self.runtime_status and self.runtime_status.shutdown_requested(consume=True):
                logger.info("Shutdown requested by GUI sentinel.")
                self.stop()
                break

            self._write_runtime_status()

            if dev_ticks:
                ticks_since_dev += 1

            try:
                self._last_error = None
                # Reminders Telegram couldn't take earlier go out first (late,
                # marked as delayed). A no-op when the outbox is empty.
                telegram = self.channels.get("telegram")
                if telegram and hasattr(telegram, "flush_outbox"):
                    await telegram.flush_outbox()
                # Always check for due tasks (fast — just reads a file)
                await self._check_due_tasks()

                # Auto-recap check — silent background save when sessions wrap.
                # Cheap when conditions aren't met (timestamp + DB read); only
                # fires the LLM call when it's actually time to recap.
                if self.auto_recap_enabled:
                    try:
                        await self.recap_task.maybe_run()
                    except Exception as e:
                        logger.error(f"Auto-recap check failed: {e}", exc_info=True)

                # Heartbeat fires only after enough silence since last activity.
                # Away mode can stretch that wait (taper) or pause it until the
                # human writes (once): _away_interval() is None then.
                silence = time.time() - self._last_activity
                await self._run_idle_enrichment_once(silence)
                silence = time.time() - self._last_activity
                due = self._away_interval()
                if due is not None and silence >= due and not self.turn().busy:
                    await self.run_heartbeat_tick()

                # Dev tick — scheduled time or interval
                if self.dev_tick_enabled:
                    if self.dev_tick_schedule:
                        # Clock-based: fire once when the scheduled minute arrives
                        now = datetime.now()
                        try:
                            h, m = self.dev_tick_schedule.split(":")
                            if now.hour == int(h) and now.minute == int(m):
                                if not dev_tick_ran_today:
                                    dev_tick_ran_today = True
                                    await self._do_dev_tick()
                            else:
                                # Reset the flag once we've moved past the scheduled minute
                                if dev_tick_ran_today and now.hour != int(h):
                                    dev_tick_ran_today = False
                        except ValueError:
                            logger.warning(f"Invalid dev_tick schedule_time: {self.dev_tick_schedule}")
                    elif dev_ticks and ticks_since_dev >= dev_ticks:
                        # Interval-based: fire every N ticks
                        ticks_since_dev = 0
                        await self._do_dev_tick()
            except Exception as e:
                self._last_error = str(e)[:200]
                logger.error(f"Tick failed: {e}", exc_info=True)

    def stop(self):
        """Signal the engine to stop — exits immediately."""
        self._running = False
        self._stop_event.set()  # Wake up from any sleep instantly
        logger.info("Pulse engine stopping...")
