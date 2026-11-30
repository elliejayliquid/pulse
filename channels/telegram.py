"""
Telegram channel - bidirectional chat with the AI companion.

Handles both:
- Outbound: companion sends proactive messages (heartbeat, scheduled tasks)
- Inbound: user chats with companion, gets responses

Uses python-telegram-bot (async version).
"""

import asyncio
import base64
import io
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
import httpx
import telegramify_markdown
from telegram import BotCommand, InputFile, Update, InlineKeyboardButton, InlineKeyboardMarkup, Message
from telegram.constants import ParseMode
from telegram.error import BadRequest, TimedOut
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

# Every slash command, in the order /help and Telegram's "/" menu show them:
# (command, handler method, short menu text, extra /help lines). The handlers,
# /help and the menu are all built from this, so a new command goes here once.
COMMANDS = (
    ("help", "_cmd_help", "List all commands", ()),
    ("status", "_cmd_status", "Heartbeat, away mode, quiet mode, LLM, schedules", ()),
    ("quiet", "_cmd_quiet", "Toggle quiet mode: no proactive messages", (
        "stays on across messages and restarts until you send /quiet again",
    )),
    ("heartbeat", "_cmd_heartbeat", "Run one heartbeat now, or set the away mode", (
        "/heartbeat once | taper | always — away mode, kept across restarts",
        "/heartbeat default — back to the config setting",
        "/heartbeat mode — show the current away mode",
    )),
    ("remind", "_cmd_remind", "Set a quick reminder: /remind <text>", ()),
    ("tasks", "_cmd_tasks", "Show the task list", ()),
    ("tasks_clear", "_cmd_tasks_clear", "Clear the task list", ()),
    ("garden", "_cmd_garden", "Show the garden (garden skill)", ()),
    ("retry", "_cmd_retry", "Regenerate the last response", ()),
    ("resend", "_cmd_resend", "Re-deliver the last reply (no regeneration)", ()),
    ("timeout", "_cmd_timeout", "Check or clear an active timeout", ()),
    ("ping", "_cmd_ping", "Is the bot alive? (no LLM call)", ()),
    ("start", "_cmd_start", "Register this chat", ()),
)

# Inline keyboard with a single 🔊 button — attached to assistant text
# replies when TTS is configured, so the user can tap to convert any
# message to a voice note on demand.
_VOICE_BUTTON_MARKUP = InlineKeyboardMarkup(
    [[InlineKeyboardButton("🔊", callback_data="tts")]]
)

_VOICE_REVIEW_MARKUP = InlineKeyboardMarkup(
    [[InlineKeyboardButton("✅ Send", callback_data="voice_send"),
      InlineKeyboardButton("🗑️ Cancel", callback_data="voice_cancel")]]
)

_VOICE_REVIEW_HINT = "\n\n_Reply to this message to edit_"

from channels.base import Channel

logger = logging.getLogger(__name__)

# Waits between retries of a proactive send (heartbeat note, reminder) that
# provably never reached Telegram. See TelegramChannel._proactive_call.
_PROACTIVE_RETRY_DELAYS = (3, 10, 30)

# A reminder still undelivered after this long is dropped from the outbox
# (logged as an ERROR) rather than arriving a day late.
OUTBOX_MAX_AGE = timedelta(hours=24)


def _exception_chain(error: BaseException):
    """Yield an exception and its explicit causes without looping forever."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _definitely_not_delivered(error: BaseException) -> bool:
    """Return True only when the transport proves no request reached Telegram."""
    safe_transport_failures = (
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.PoolTimeout,
    )
    return any(isinstance(item, safe_transport_failures) for item in _exception_chain(error))


def _connection_reset(error: BaseException) -> bool:
    """Return True when the socket died under the request without a response.

    This is the stale keep-alive race: the server closed a pooled connection
    just as we reused it, so the request hit a dead socket (ReadError /
    WriteError / "server disconnected"). Unlike a timeout, Telegram almost
    never processed such a request, so one retry on a fresh connection is
    worth the small duplicate risk. Seen ~2 of 23 replies on the home server.
    """
    reset_types = (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError)
    return any(isinstance(item, reset_types) for item in _exception_chain(error))


def _delivery_timed_out(error: BaseException) -> bool:
    """Return True for timeouts where Telegram may already have accepted the send."""
    timeout_types = (
        TimedOut,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        TimeoutError,
    )
    return any(isinstance(item, timeout_types) for item in _exception_chain(error))


def _voice_duration_seconds(ogg_path: Path) -> int | None:
    """Best-effort duration hint for Telegram voice uploads."""
    try:
        import soundfile as sf
        info = sf.info(str(ogg_path))
        if info.samplerate and info.frames:
            return max(1, round(info.frames / info.samplerate))
    except Exception as e:
        logger.debug(f"Could not infer voice duration for {ogg_path}: {e}")
    return None


class TelegramChannel(Channel):
    """Bidirectional Telegram bot channel."""

    def __init__(self, config: dict):
        tg_config = config.get("channels", {}).get("telegram", {})
        self.bot_token = tg_config.get("bot_token", "")
        self.chat_id = tg_config.get("chat_id", "")  # User's chat ID (set after first /start)
        # Telegram's "/" command menu (the Menu button left of the input box).
        # Off = clear it at startup: Telegram keeps a set list server-side.
        self._command_menu = bool(tg_config.get("command_menu", True))
        self.app = None
        # Set of message_ids currently being synthesized via the 🔊 button.
        # Prevents concurrent synthesis on the same message (double-taps) while
        # still allowing the user to re-tap *after* a take finishes — design
        # mode produces a different voice each time, so re-rolls are legit.
        self._tts_in_flight: set[int] = set()
        self._engine = None  # Set by engine after init
        self._chat_id_file = config.get("paths", {}).get("telegram_chat_id", "")
        # Durable outbox for reminders that couldn't be delivered (see flush_outbox).
        outbox = config.get("paths", {}).get("telegram_outbox")
        if not outbox and config.get("_persona_dir"):
            outbox = str(Path(config["_persona_dir"]) / "data" / "telegram_outbox.json")
        self._outbox_path = Path(outbox) if outbox else None
        self._transcriber = None
        voice_cfg = config.get("voice", {})
        if voice_cfg.get("enabled", False):
            from core.transcriber import Transcriber
            self._transcriber = Transcriber(config)
        # Read companion name from persona (for user-facing messages)
        self._ai_name = "Companion"
        persona_path = config.get("paths", {}).get("persona", "persona.json")
        try:
            import json
            with open(persona_path, "r", encoding="utf-8") as f:
                self._ai_name = json.load(f).get("name", "Companion")
        except Exception:
            pass
        # Optional: surface the model's chain of thought as an expandable
        # blockquote above the reply. Per-persona via model.show_reasoning.
        # The engine extracts reasoning from <think> tags / reasoning_content
        # / reasoning fields and hands it back through handle_message().
        self._show_reasoning = bool(config.get("model", {}).get("show_reasoning", False))
        # Stash the last user message text (or photo caption/voice transcription)
        # to allow re-processing via the /retry command if an API error occurs.
        self._last_user_message = None
        # Stash the last generated reply so /resend can re-deliver without
        # re-calling the LLM (unlike /retry which regenerates).
        self._last_reply = None
        self._last_reply_reasoning = None
        self._last_reply_tools = []
        # Message accumulator — when Telegram splits a long user message into
        # multiple parts (>4096 chars), we collect them and send as one chunk.
        # Each entry is (parts_list, update, debounce_task).
        self._pending_parts: list[str] = []
        self._pending_update = None
        self._accumulate_task: asyncio.Task | None = None
        self._accumulate_delay = 1.5  # seconds to wait for more parts
        # On shutdown, how long a reply that's already underway may keep going
        # (stay under systemd's TimeoutStopSec on a server)
        self._shutdown_drain_seconds = float(
            config.get("channels", {}).get("telegram", {}).get("shutdown_drain_seconds", 240)
        )
        # Voice review: pending transcriptions awaiting Send/Cancel.
        # Maps bot_message_id -> {"text": str, "user_msg": Message}
        self._pending_transcriptions: dict[int, dict] = {}
        # Incoming documents (PDF, text, code) are saved here; small ones are
        # also injected inline into the conversation.
        from core.documents import inbox_dir
        self._inbox_dir = inbox_dir(config)

    def set_engine(self, engine):
        """Connect the engine so incoming messages can trigger responses."""
        self._engine = engine

    @property
    def is_connected(self) -> bool:
        """True when Telegram polling is active."""
        return bool(self.app and self.app.updater and self.app.updater.running)

    async def initialize(self):
        """Build and start the Telegram bot."""
        if not self.bot_token:
            logger.error("Telegram bot_token not configured!")
            return

        # Try to load saved chat_id
        if self._chat_id_file:
            try:
                from pathlib import Path
                p = Path(self._chat_id_file)
                if p.exists():
                    self.chat_id = p.read_text().strip()
                    logger.info(f"Loaded saved chat_id: {self.chat_id}")
            except Exception:
                pass

        # HTTP timeouts: keep connect short (DNS should resolve fast or fail fast,
        # especially after sleep/wake), but read/write can be longer for actual API calls.
        from telegram.request import HTTPXRequest
        request = HTTPXRequest(
            connect_timeout=5.0,
            read_timeout=30.0,
            write_timeout=30.0,
            pool_timeout=5.0,
        )
        self.app = (
            Application.builder()
            .token(self.bot_token)
            .request(request)
            .concurrent_updates(True)
            .build()
        )

        # Command handlers — one per COMMANDS entry
        for command, method, _menu, _extra in COMMANDS:
            self.app.add_handler(CommandHandler(command, getattr(self, method)))

        # Message handler — all regular text messages
        self.app.add_handler(MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            self._on_message
        ))

        # Photo handler — images (with optional caption)
        self.app.add_handler(MessageHandler(
            filters.PHOTO,
            self._on_photo
        ))

        # Document handler — attached files (PDF, text, code, ...)
        self.app.add_handler(MessageHandler(
            filters.Document.ALL,
            self._on_document
        ))

        # Callback query handler — for inline buttons (e.g. 🔊 voice button)
        self.app.add_handler(CallbackQueryHandler(self._on_callback))

        # Voice handler — transcribe voice messages to text
        if self._transcriber:
            self.app.add_handler(MessageHandler(
                filters.VOICE,
                self._on_voice
            ))
            # Pre-download whisper components so first voice message is fast
            asyncio.create_task(self._prepare_transcriber())
            logger.info("Voice transcription enabled")

        # Error handler — catch network blips gracefully
        self.app.add_error_handler(self._on_error)

        # Suppress python-telegram-bot's own traceback dumps for network errors.
        # We handle these in _on_error with a clean one-liner instead.
        logging.getLogger("telegram.ext.Updater").setLevel(logging.CRITICAL)

        # Start polling in the background (non-blocking)
        await self.app.initialize()
        await self.app.start()
        await self.app.updater.start_polling(
            drop_pending_updates=True,
            # Short polling timeout = faster recovery after sleep/wake network loss.
            # Default is 10s long-polling; 5s means we check connectivity more often.
            poll_interval=1.0,
            timeout=5,
        )

        logger.info("Telegram bot started and polling for messages!")

        await self._sync_command_menu()

    async def _sync_command_menu(self) -> None:
        """Fill Telegram's "/" menu, or clear it when channels.telegram.command_menu
        is off. Clearing is needed because Telegram remembers a list once set:
        an empty list is what removes the Menu button. Cosmetic either way, so a
        failure is logged and the bot carries on. /help works regardless.
        """
        try:
            if self._command_menu:
                await self.app.bot.set_my_commands(
                    [BotCommand(command, menu) for command, _m, menu, _e in COMMANDS]
                )
            else:
                await self.app.bot.delete_my_commands()
                logger.info("Telegram command menu off (channels.telegram.command_menu: false)")
        except Exception as e:
            logger.warning(f"Couldn't update the Telegram command menu: {e}")

    def _escape_action_asterisks(self, text: str) -> str:
        """Escape roleplay action asterisks so they render as literal *text*.

        Companions use *action text* for roleplay (e.g. *leans back and smiles*),
        but standard markdown treats single asterisks as italic.  We escape them
        to preserve the literal asterisks while keeping **bold** formatting.
        """
        import re
        # Protect **bold** by replacing with a placeholder
        text = text.replace('**', '\x00BOLD\x00')
        # Escape remaining single *action* pairs → \*action\*
        text = re.sub(r'\*(.+?)\*', r'\\*\1\\*', text)
        # Restore **bold**
        text = text.replace('\x00BOLD\x00', '**')
        return text

    def _convert_markdown(self, text: str) -> tuple[str, str | None]:
        """Convert standard markdown to Telegram MarkdownV2.

        Returns (converted_text, ParseMode.MARKDOWN_V2) on success,
        or (original_text, None) if conversion fails or the result is
        too long for a single message (to avoid chunk-splitting issues
        with MarkdownV2 formatting tags).
        """
        try:
            import re
            preprocessed = self._escape_action_asterisks(text)
            converted = telegramify_markdown.markdownify(preprocessed)
            # The library collapses blank lines after bullet lists, squishing
            # paragraphs together.  Restore a blank line when a non-bullet,
            # non-blank line directly follows a bullet (⦁) line.
            converted = re.sub(
                r'(⦁[^\n]*\n)([^\s⦁])',
                r'\1\n\2',
                converted,
            )
            return converted, ParseMode.MARKDOWN_V2
        except Exception as e:
            logger.debug(f"Markdown conversion skipped: {e}")
            return text, None

    async def send(self, message: str, queue_on_failure: bool = False, **kwargs) -> int | None:
        """Send a message to the user via Telegram.

        Used by the engine for proactive messages (heartbeat, scheduled tasks).
        Automatically converts markdown to Telegram MarkdownV2 with fallback.
        Network blips are retried while that's provably safe (see
        _proactive_call), so a reminder isn't lost to one failed connect.

        With queue_on_failure (scheduled reminders), a message that still
        didn't get through is put in the durable outbox and delivered late,
        marked as delayed, by flush_outbox() once Telegram is reachable.
        """
        if not self.app or not self.chat_id:
            logger.warning("Telegram: no chat_id yet. User needs to /start the bot first.")
            return None

        status, msg_id, undelivered = await self._deliver(message)
        if status == "sent":
            logger.info(f"Telegram message sent: {message[:50]}...")
        elif status == "failed" and queue_on_failure:
            self._queue_outbox(undelivered)
        return msg_id

    async def _deliver(self, message: str, retry: bool = True) -> tuple[str, int | None, str]:
        """Send one text message (split if long) and say how it went.

        Returns (status, message_id, undelivered_text). status is:
          "sent"      - Telegram accepted every chunk
          "uncertain" - a read/write timeout after the request went out;
                        it may well have arrived, so it's never resent
          "failed"    - a network failure left undelivered_text unsent (only
                        the chunks not yet sent, so a resend can't duplicate
                        the ones that did arrive)
          "rejected"  - Telegram refused it (bad request); resending won't help
        """
        voice_markup = self._voice_markup()
        converted, parse_mode = self._convert_markdown(message)
        # Telegram has a 4096 char limit per message
        if len(converted) > 4000:
            # Skip markdown for long messages to avoid breaking format mid-tag
            chunks = [message[i:i+4000] for i in range(0, len(message), 4000)]
            parse_mode = None
        else:
            chunks = [converted]
        last_idx = len(chunks) - 1
        last_sent = None

        def send_call(text, mode, markup):
            return lambda: self.app.bot.send_message(
                chat_id=self.chat_id,
                text=text,
                parse_mode=mode,
                reply_markup=markup,
                read_timeout=30, write_timeout=30,
                connect_timeout=15, pool_timeout=15,
            )

        sent_chunks = 0
        try:
            for i, chunk in enumerate(chunks):
                markup = voice_markup if i == last_idx else None
                try:
                    last_sent = await self._proactive_call(
                        "message", send_call(chunk, parse_mode, markup), retry=retry)
                except Exception as e:
                    if parse_mode and "parse" in str(e).lower():
                        logger.warning("MarkdownV2 send failed, falling back to plain text")
                        last_sent = await self._proactive_call(
                            "message", send_call(message, None, markup), retry=retry)
                    else:
                        raise
                sent_chunks += 1
        except Exception as e:
            msg_id = last_sent.message_id if last_sent else None
            if _delivery_timed_out(e) and not _definitely_not_delivered(e):
                # A read/write timeout can happen after Telegram accepted the
                # message, and sendMessage has no idempotency key: resending
                # here is how duplicates happen.
                logger.warning(
                    "Telegram message delivery uncertain after timeout; "
                    "not resending to avoid a duplicate."
                )
                return "uncertain", msg_id, ""
            undelivered = message if len(chunks) == 1 else "".join(chunks[sent_chunks:])
            if isinstance(e, BadRequest):
                logger.error(f"Telegram refused the message: {e!r} — {message[:80]!r}")
                return "rejected", msg_id, undelivered
            logger.error(f"Telegram send failed, message not delivered: {e!r} — {message[:80]!r}")
            return "failed", msg_id, undelivered
        return "sent", (last_sent.message_id if last_sent else None), ""

    # --- Outbox: reminders that couldn't be delivered yet ---
    #
    # A JSON list in the persona's data dir, so a queued reminder survives a
    # restart. Only the engine loop touches it (queued from _check_due_tasks,
    # flushed every 60s), and each read-modify-write below is synchronous,
    # so no lock is needed.

    def _load_outbox(self) -> list[dict]:
        if not self._outbox_path or not self._outbox_path.exists():
            return []
        try:
            items = json.loads(self._outbox_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.error(f"Couldn't read the Telegram outbox {self._outbox_path}: {e}")
            return []
        if not isinstance(items, list):
            return []
        return [i for i in items if isinstance(i, dict) and i.get("text")]

    def _save_outbox(self, items: list[dict]) -> None:
        if not self._outbox_path:
            return
        try:
            if not items:
                self._outbox_path.unlink(missing_ok=True)
                return
            self._outbox_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._outbox_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._outbox_path)
        except OSError as e:
            logger.error(f"Couldn't write the Telegram outbox {self._outbox_path}: {e}")

    def _queue_outbox(self, text: str) -> None:
        if not self._outbox_path:
            logger.error(f"No outbox path; undelivered message lost: {text[:80]!r}")
            return
        items = self._load_outbox()
        items.append({
            "id": uuid.uuid4().hex,
            "text": text,
            "queued_at": datetime.now(timezone.utc).isoformat(),
            "attempts": 0,
        })
        self._save_outbox(items)
        logger.warning(
            f"Telegram outbox: queued an undelivered reminder ({len(items)} waiting); "
            f"it will be sent, marked as delayed, once Telegram is reachable."
        )

    @staticmethod
    def _delayed_prefix(queued_at: datetime) -> str:
        local = queued_at.astimezone()
        today = datetime.now().astimezone().date()
        when = local.strftime("%H:%M") if local.date() == today else local.strftime("%a %H:%M")
        return f"⏰ (delayed — meant for {when})\n\n"

    async def flush_outbox(self) -> int:
        """Deliver queued reminders, oldest first. Returns how many went out.

        Called by the engine every 60s. One attempt per item per call (the
        next call is the retry), and it stops at the first network failure
        so a dead connection isn't hammered. "Uncertain" counts as sent.
        Items older than OUTBOX_MAX_AGE are dropped with an ERROR: a day-old
        "take your pill now" does more harm than good.
        """
        if not self.app or not self.chat_id:
            return 0
        items = self._load_outbox()
        if not items:
            return 0
        now = datetime.now(timezone.utc)
        done: set = set()
        attempted: set = set()
        delivered = 0
        for item in items:
            try:
                queued_at = datetime.fromisoformat(item["queued_at"])
            except (KeyError, TypeError, ValueError):
                queued_at = now
            if now - queued_at > OUTBOX_MAX_AGE:
                logger.error(
                    f"Telegram outbox: dropping a reminder undelivered for over "
                    f"{OUTBOX_MAX_AGE.total_seconds() / 3600:.0f}h: {item['text'][:80]!r}"
                )
                done.add(item.get("id"))
                continue
            text = self._delayed_prefix(queued_at) + item["text"]
            status, _, _ = await self._deliver(text, retry=False)
            attempted.add(item.get("id"))
            if status == "failed":
                break
            done.add(item.get("id"))
            if status in ("sent", "uncertain"):
                delivered += 1
                logger.info(f"Telegram outbox: delivered a delayed reminder: {item['text'][:50]}...")
        # Re-read before writing, so anything queued meanwhile is kept.
        remaining = []
        for item in self._load_outbox():
            if item.get("id") in done:
                continue
            if item.get("id") in attempted:
                item["attempts"] = int(item.get("attempts") or 0) + 1
            remaining.append(item)
        self._save_outbox(remaining)
        return delivered

    async def _proactive_call(self, what: str, call, retry: bool = True):
        """Run one proactive Bot API call, retrying only when that's safe.

        Same rules as _reply_with_retry: retry while the request provably
        never reached Telegram (connect error/timeout, pool timeout), retry
        once on a dead pooled connection, and never retry an uncertain
        read/write timeout. Nobody is waiting on a proactive send, and it can
        matter (a medicine reminder), so it waits longer between tries than a
        reply does: about 45s in all, enough to ride out a router hiccup.
        Re-raises the last error so callers can handle parse failures.
        retry=False makes a single attempt (the outbox flush retries itself).
        """
        reset_retried = False
        attempts = len(_PROACTIVE_RETRY_DELAYS) + 1 if retry else 1
        for attempt in range(1, attempts + 1):
            try:
                return await call()
            except Exception as e:
                if attempt < attempts and _definitely_not_delivered(e):
                    delay = _PROACTIVE_RETRY_DELAYS[attempt - 1]
                    logger.warning(
                        f"Telegram {what} attempt {attempt}/{attempts} failed before "
                        f"delivery ({e!r}), retrying in {delay}s..."
                    )
                    await asyncio.sleep(delay)
                    continue
                if attempt < attempts and not reset_retried and _connection_reset(e):
                    # Only once: a second reset means the network itself is
                    # bad, and each retry carries a small duplicate risk.
                    reset_retried = True
                    logger.warning(
                        f"Telegram {what} attempt {attempt}/{attempts} hit a dead "
                        f"connection ({e!r}), retrying once on a fresh one in 1s..."
                    )
                    await asyncio.sleep(1)
                    continue
                raise

    async def send_voice_file(self, ogg_path: Path):
        """Send a voice message directly to the chat (no incoming message to reply to).

        Used by the engine for proactive voice messages (heartbeat, scheduled
        tasks) where there's no user message to attach a reply to.
        """
        if not self.app or not self.chat_id:
            logger.warning("Telegram: no chat_id yet. User needs to /start the bot first.")
            return
        if not ogg_path.exists() or ogg_path.stat().st_size <= 0:
            logger.error(f"Skipping empty/missing voice file: {ogg_path}")
            try:
                ogg_path.unlink()
            except Exception:
                pass
            return
        duration = _voice_duration_seconds(ogg_path)
        for attempt in range(1, 4):
            try:
                duration_kwargs = {"duration": duration} if duration else {}
                with open(ogg_path, "rb") as f:
                    await self.app.bot.send_voice(
                        chat_id=self.chat_id,
                        voice=InputFile(f, filename=ogg_path.name),
                        **duration_kwargs,
                        read_timeout=30,
                        write_timeout=60,
                        connect_timeout=15,
                        pool_timeout=15,
                    )
                size_kb = ogg_path.stat().st_size / 1024
                duration_label = f", {duration}s" if duration else ""
                logger.info(f"Telegram voice message sent: {ogg_path.name} ({size_kb:.0f}KB{duration_label})")
                break
            except Exception as e:
                if attempt < 3:
                    logger.warning(f"Voice send attempt {attempt}/3 failed ({e}), retrying in 3s...")
                    await asyncio.sleep(3)
                else:
                    logger.error(f"Failed to send voice message after 3 attempts: {e}")
        try:
            ogg_path.unlink()
        except Exception:
            pass

    async def _reply_with_retry(self, message, text: str, retries: int = 3,
                                reply_markup=None, markdown: bool = False,
                                retry_delay: float = 3) -> Message | None:
        """Send a reply, retrying only failures known to precede delivery.

        Automatically splits messages that exceed Telegram's 4096-char limit.
        If `reply_markup` is provided, it's attached only to the LAST chunk
        (so the inline button doesn't repeat on every continuation).

        If `markdown` is True, converts the text to Telegram MarkdownV2 for
        rich formatting (bold, italic, code blocks, etc.). On parse failure,
        automatically falls back to sending the original plain text.
        """
        parse_mode = None
        send_text = text
        if markdown:
            converted, pm = self._convert_markdown(text)
            if pm:
                send_text = converted
                parse_mode = pm

        # Split into chunks if needed (same approach as send())
        # If markdown is active and text needs chunking, drop formatting
        # to avoid breaking MarkdownV2 tags mid-chunk.
        if len(send_text) > 4000 and parse_mode:
            send_text = text
            parse_mode = None

        chunks = [send_text[i:i+4000] for i in range(0, len(send_text), 4000)] if len(send_text) > 4000 else [send_text]
        last_idx = len(chunks) - 1
        last_sent = None
        for i, chunk in enumerate(chunks):
            markup = reply_markup if i == last_idx else None
            reset_retried = False
            for attempt in range(1, retries + 1):
                try:
                    last_sent = await message.reply_text(
                        chunk, reply_markup=markup,
                        parse_mode=parse_mode,
                        read_timeout=30, write_timeout=30,
                        connect_timeout=15, pool_timeout=15,
                    )
                    break
                except Exception as e:
                    # MarkdownV2 parse error — fall back to plain text
                    if parse_mode and "parse" in str(e).lower():
                        logger.warning(f"MarkdownV2 parse failed, falling back to plain text: {e}")
                        return await self._reply_with_retry(
                            message, text, retries=retries,
                            reply_markup=reply_markup,
                            retry_delay=retry_delay,
                        )
                    # Telegram has no idempotency key for sendMessage. A timeout
                    # can therefore mean "delivered, but its acknowledgement was
                    # lost". Retrying that request is what produced duplicate
                    # replies in practice, so fail closed and leave /resend as an
                    # explicit recovery action.
                    if _delivery_timed_out(e) and not _definitely_not_delivered(e):
                        logger.warning(
                            "Reply delivery uncertain after timeout; not retrying "
                            "automatically to avoid a duplicate. Use /resend if it "
                            "did not arrive."
                        )
                        await self._notify_undelivered(
                            message, "Telegram didn't confirm my last message — "
                            "if it's missing, /resend")
                        return None
                    if attempt < retries and _definitely_not_delivered(e):
                        logger.warning(
                            f"Reply attempt {attempt}/{retries} failed before delivery "
                            f"({e}), retrying in {retry_delay:g}s..."
                        )
                        await asyncio.sleep(retry_delay)
                        continue
                    if attempt < retries and not reset_retried and _connection_reset(e):
                        # Only once: a second reset means the network itself is
                        # bad, and each retry carries a small duplicate risk.
                        reset_retried = True
                        logger.warning(
                            f"Reply attempt {attempt}/{retries} hit a dead connection "
                            f"({e}), retrying once on a fresh one in 1s..."
                        )
                        await asyncio.sleep(1)
                        continue
                    logger.error(f"Reply failed without a safe retry: {e}")
                    await self._notify_undelivered(
                        message, "my last message didn't go through — /resend")
                    return None
        return last_sent

    async def _notify_undelivered(self, message, text: str) -> None:
        """Tell the user a reply was lost, so a drop isn't just silence.

        A short plain notice, sent once with no retry: duplicating it is
        harmless, and if the network is fully down there's nothing to do.
        """
        try:
            await message.reply_text(f"⚠️ ({text})")
        except Exception as e:
            logger.warning(f"Could not send the undelivered-reply notice: {e}")

    async def _download_photo_with_retry(self, photo, retries: int = 3) -> bytearray:
        """Download a Telegram photo with the same patience as outbound sends."""
        for attempt in range(1, retries + 1):
            try:
                file = await photo.get_file(
                    read_timeout=30,
                    write_timeout=30,
                    connect_timeout=15,
                    pool_timeout=15,
                )
                return await file.download_as_bytearray(
                    read_timeout=60,
                    write_timeout=60,
                    connect_timeout=15,
                    pool_timeout=15,
                )
            except Exception as e:
                if attempt < retries:
                    logger.warning(f"Photo download attempt {attempt}/{retries} failed ({e}), retrying in 3s...")
                    await asyncio.sleep(3)
                else:
                    logger.error(f"Photo download failed after {retries} attempts: {e}")
                    raise

    def _llm_failure_text(self, fallback: str) -> str:
        """Reply text for a failed LLM call: a plain fix-it note for credits/key/
        model-access problems, otherwise the fallback with the raw error."""
        from core.llm_errors import classify_llm_error, describe_llm_error
        engine = self._engine
        error = getattr(engine.llm, "last_error", "") if engine else ""
        kind = classify_llm_error(error)
        if kind:
            ptype = engine.config.get("provider", {}).get("type")
            return describe_llm_error(kind, ptype, engine.context.ai_name)
        return f"({fallback}: {error})" if error else f"({fallback})"

    async def _send_reasoning(self, message, reasoning: str):
        """Send the model's chain of thought as an expandable blockquote.

        Telegram's expandable blockquote (added to Bot API in 2024) renders
        a quoted block with the first few lines visible and a "Show more"
        button — perfect for "here's my thinking, peek if you're curious."

        We escape the reasoning text for HTML and wrap the whole thing in
        `<blockquote expandable>...</blockquote>`. If anything goes wrong
        (parse error, network), we swallow the failure — reasoning is a
        nice-to-have, not worth interrupting the actual reply.
        """
        if not reasoning or not reasoning.strip():
            return
        # HTML escape — only `<`, `>`, `&` matter for Telegram HTML mode.
        body = (
            reasoning.replace("&", "&amp;")
                     .replace("<", "&lt;")
                     .replace(">", "&gt;")
        )
        # Telegram message limit is 4096 chars. Leave room for the wrapper
        # tags and the 🧠 prefix; truncate gracefully if reasoning is huge.
        max_body = 3900
        if len(body) > max_body:
            body = body[:max_body] + "\n…"
        html = f"🧠 <blockquote expandable>{body}</blockquote>"
        try:
            await message.reply_text(html, parse_mode=ParseMode.HTML)
        except Exception as e:
            logger.warning(f"Failed to send reasoning blockquote: {e}")

    def _voice_markup(self):
        """Return the 🔊 inline button markup, or None if TTS isn't configured.

        Used to gate the voice button on the assistant's text replies — no
        point showing a button that wouldn't work.
        """
        if not self._engine or not self._engine.skill_registry:
            return None
        tts_skill = self._engine.skill_registry.get_skill("tts")
        if not tts_skill or not getattr(tts_skill, "is_configured", False):
            return None
        return _VOICE_BUTTON_MARKUP

    def _start_typing_loop(self, chat, action: str = "typing") -> asyncio.Task:
        """Start a background task that re-sends a chat action every ~4s.

        Telegram's chat actions auto-expire after ~5 seconds, so for any
        operation that takes longer (LLM generation, TTS synthesis), we need
        to refresh continuously or the indicator vanishes mid-thought.
        Cancel the returned task in a finally block when the work is done.
        """
        async def _loop():
            try:
                while True:
                    try:
                        await chat.send_action(action)
                    except Exception:
                        pass
                    await asyncio.sleep(4)
            except asyncio.CancelledError:
                pass
        return asyncio.create_task(_loop())

    async def send_photo(self, photo_path: str, caption: str = "", retries: int = 3) -> bool:
        """Send a photo to the user via Telegram (local path or HTTP URL).

        Retries network errors like voice does: after an idle stretch the
        pooled connection can be dead (seen as httpx.ReadError on the first
        upload), and a fresh attempt goes through. The file is re-opened per
        attempt because the upload consumes the handle. Returns True if sent.
        """
        if not self.app or not self.chat_id:
            return False
        from telegram.error import BadRequest, NetworkError
        for attempt in range(1, retries + 1):
            try:
                media_kwargs = dict(read_timeout=30, write_timeout=60, connect_timeout=15, pool_timeout=15)
                if photo_path.startswith("http://") or photo_path.startswith("https://"):
                    await self.app.bot.send_photo(
                        chat_id=self.chat_id,
                        photo=photo_path,
                        caption=caption[:1024] if caption else None,
                        **media_kwargs,
                    )
                else:
                    with open(photo_path, "rb") as f:
                        await self.app.bot.send_photo(
                            chat_id=self.chat_id,
                            photo=InputFile(f),
                            caption=caption[:1024] if caption else None,
                            **media_kwargs,
                        )
                return True
            except BadRequest as e:  # the photo itself was rejected — retrying won't help
                logger.warning(f"Failed to send photo: {e}")
                return False
            except NetworkError as e:
                if attempt < retries:
                    logger.warning(f"Photo send attempt {attempt}/{retries} failed ({e!r}), retrying in 3s...")
                    await asyncio.sleep(3)
                else:
                    logger.warning(f"Failed to send photo after {retries} attempts: {e!r}")
            except Exception as e:
                logger.warning(f"Failed to send photo: {e!r}")
                return False
        return False

    async def send_document_bytes(self, data: bytes, filename: str, caption: str = "",
                                  reply_markup=None, retries: int = 3):
        """Send an in-memory file as a Telegram document. Returns the Message or None.

        Retries network errors like send_photo; the buffer is rebuilt per
        attempt because the upload consumes it.
        """
        if not self.app or not self.chat_id:
            return None
        from telegram.error import BadRequest, NetworkError
        for attempt in range(1, retries + 1):
            try:
                return await self.app.bot.send_document(
                    chat_id=self.chat_id,
                    document=InputFile(io.BytesIO(data), filename=filename),
                    caption=caption[:1024] if caption else None,
                    reply_markup=reply_markup,
                    read_timeout=30, write_timeout=60, connect_timeout=15, pool_timeout=15,
                )
            except BadRequest as e:
                logger.warning(f"Failed to send document {filename!r}: {e}")
                return None
            except NetworkError as e:
                if attempt < retries:
                    logger.warning(f"Document send attempt {attempt}/{retries} failed ({e!r}), retrying in 3s...")
                    await asyncio.sleep(3)
                else:
                    logger.warning(f"Failed to send document after {retries} attempts: {e!r}")
            except Exception as e:
                logger.warning(f"Failed to send document {filename!r}: {e!r}")
                return None
        return None

    async def flush_desk_files(self) -> int:
        """Send drafts the companion shared (documents skill queue). Returns count sent."""
        if not self._engine or not self._engine.skill_registry:
            return 0
        docs_skill = self._engine.skill_registry.get_skill("documents")
        queued = list(getattr(docs_skill, "pending_files", None) or [])
        if not queued:
            return 0
        docs_skill.pending_files.clear()
        sent_count = 0
        for item in queued:
            markup = InlineKeyboardMarkup([[InlineKeyboardButton(
                "📝 Editable .md", callback_data=f"desk_md:{item['version_id']}")]])
            sent = await self.send_document_bytes(
                item["data"], item["filename"], item["caption"], reply_markup=markup)
            if sent:
                docs_skill.on_share_sent(item, sent.message_id, self.chat_id)
                sent_count += 1
            else:
                logger.error(f"Shared draft {item['title']!r} v{item['number']} could not be delivered")
        return sent_count

    async def send_sticker(self, sticker_id: str):
        """Send a sticker to the user via Telegram file_id."""
        if not self.app or not self.chat_id:
            return
        try:
            await self._proactive_call("sticker", lambda: self.app.bot.send_sticker(
                chat_id=self.chat_id, sticker=sticker_id,
                read_timeout=30, write_timeout=30,
                connect_timeout=15, pool_timeout=15,
            ))
        except Exception as e:
            logger.warning(f"Failed to send sticker: {e}")

    async def _send_voice(self, message, ogg_path: Path, retries: int = 3):
        """Send an OGG voice message and clean up the temp file.

        Telegram's media endpoint can be slow even for tiny files, so we
        bump the write/read timeouts well above python-telegram-bot's
        ~5s defaults and retry on failure (same pattern as text replies).
        The OGG file is re-opened for each attempt because the file
        handle is consumed by the upload.
        """
        if not ogg_path.exists() or ogg_path.stat().st_size <= 0:
            logger.error(f"Skipping empty/missing voice file: {ogg_path}")
            try:
                ogg_path.unlink()
            except Exception:
                pass
            return
        duration = _voice_duration_seconds(ogg_path)
        for attempt in range(1, retries + 1):
            try:
                duration_kwargs = {"duration": duration} if duration else {}
                with open(ogg_path, "rb") as f:
                    await message.reply_voice(
                        voice=InputFile(f, filename=ogg_path.name),
                        **duration_kwargs,
                        read_timeout=30,
                        write_timeout=60,
                        connect_timeout=15,
                        pool_timeout=15,
                    )
                size_kb = ogg_path.stat().st_size / 1024
                duration_label = f", {duration}s" if duration else ""
                logger.info(f"Telegram voice reply sent: {ogg_path.name} ({size_kb:.0f}KB{duration_label})")
                break
            except Exception as e:
                if attempt < retries:
                    logger.warning(
                        f"Voice send attempt {attempt}/{retries} failed ({e}), retrying in 3s..."
                    )
                    await asyncio.sleep(3)
                else:
                    logger.error(f"Failed to send voice message after {retries} attempts: {e}")
        try:
            ogg_path.unlink()
        except Exception:
            pass

    async def _send_pending_skill_output(self, message, reply: str,
                                         tools_used: list[str]) -> bool:
        """Handle pending output from skills (TTS voice, web sources, images).

        Returns True if voice was sent (meaning text reply should be suppressed).
        """
        if not self._engine or not self._engine.skill_registry:
            return False

        voice_sent = False

        # TTS — drain the voice queue in order. Multiple speak() calls in a
        # single turn each become their own Telegram voice message.
        tts_skill = self._engine.skill_registry.get_skill("tts")
        if tts_skill and tts_skill.pending_voices:
            queued = tts_skill.pending_voices
            tts_skill.pending_voices = []
            for ogg_path, _text in queued:
                await self._send_voice(message, ogg_path)
            voice_sent = True

        # Web search — show sources and images
        web_skill = self._engine.skill_registry.get_skill("web_search")
        if web_skill:
            if web_skill.pending_sources:
                source_lines = ["📎 Sources:"]
                for s in web_skill.pending_sources:
                    source_lines.append(f"  • {s['title']}\n    {s['url']}")
                await self._reply_with_retry(message, "\n".join(source_lines))
                web_skill.pending_sources.clear()
            if web_skill.pending_images:
                for img_url in web_skill.pending_images:
                    await self.send_photo(img_url)
                web_skill.pending_images.clear()

        # Paint — send finished artwork
        paint_skill = self._engine.skill_registry.get_skill("paint")
        if paint_skill and paint_skill.pending_images:
            for img_url in paint_skill.pending_images:
                await self.send_photo(img_url)
            paint_skill.pending_images.clear()

        # Stickers — send queued stickers
        sticker_skill = self._engine.skill_registry.get_skill("sticker")
        if sticker_skill and sticker_skill.pending_stickers:
            for sticker_id in sticker_skill.pending_stickers:
                await self.send_sticker(sticker_id)
            sticker_skill.pending_stickers.clear()

        # Garden — send snapshots
        garden_skill = self._engine.skill_registry.get_skill("garden")
        if garden_skill and garden_skill.pending_images:
            for img_path in garden_skill.pending_images:
                await self.send_photo(img_path)
            garden_skill.pending_images.clear()

        # Writing desk — drafts shared for reading
        await self.flush_desk_files()

        return voice_sent

    async def _prepare_transcriber(self):
        """Pre-download/check whisper components without an unretrieved-task error."""
        try:
            await self._transcriber.ensure_ready()
        except Exception as e:
            logger.warning(f"Voice transcription not ready: {e}")

    async def _drain_accumulated_reply(self):
        """Let a reply that's already underway finish before shutting down.

        The accumulate task is a plain asyncio task, so PTB's stop() doesn't
        know about it — without this, a reply mid-tool-loop gets cut off.
        """
        task = self._accumulate_task
        if not task or task.done():
            return
        timeout = self._shutdown_drain_seconds
        logger.info(f"Waiting up to {timeout:.0f}s for the in-flight reply to finish...")
        done, _ = await asyncio.wait({task}, timeout=timeout)
        if not done:
            logger.warning("In-flight reply did not finish in time; cancelling it.")
            task.cancel()

    async def shutdown(self):
        """Stop the Telegram bot gracefully."""
        if self.app:
            await self.app.updater.stop()  # no new updates from here on
            await self._drain_accumulated_reply()
            await self.app.stop()  # PTB waits for its own in-flight handler tasks
            await self.app.shutdown()
        logger.info("Telegram bot stopped.")

    # --- Command handlers ---

    async def _cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start — registers the chat ID."""
        self.chat_id = str(update.effective_chat.id)
        logger.info(f"Telegram chat registered: {self.chat_id}")

        # Save chat_id for future sessions
        if self._chat_id_file:
            try:
                from pathlib import Path
                p = Path(self._chat_id_file)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(self.chat_id)
            except Exception as e:
                logger.error(f"Failed to save chat_id: {e}")

        await update.message.reply_text(
            f"Hey! {self._ai_name} here. I'm connected and ready to chat.\n"
            "Just message me anytime. I'll also send you proactive check-ins!\n\n"
            "Send /help to see all my commands."
        )

    @staticmethod
    def _help_text() -> str:
        """The /help listing, built from COMMANDS."""
        lines = ["Commands:"]
        for command, _method, menu, extra in COMMANDS:
            lines.append(f"/{command} — {menu}")
            lines.extend(f"    {line}" for line in extra)
        return "\n".join(lines)

    async def _cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help — list every command."""
        await update.message.reply_text(self._help_text())

    async def _cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /status — show current Pulse status."""
        if not self._engine:
            await update.message.reply_text("Engine not connected yet.")
            return

        active_schedules = self._engine.scheduler.list_active()
        quiet = getattr(self._engine, "_manual_quiet", False)
        if quiet:
            heartbeat_line = "paused (quiet mode)"
        elif self._engine.heartbeat_waiting_for_human():
            heartbeat_line = "waiting for your next message"
        else:
            heartbeat_line = f"every {self._engine.interval // 60}m"
            if self._engine._unanswered_heartbeats and self._engine.away_mode == "taper":
                heartbeat_line += f", tapering ({self._engine._unanswered_heartbeats} unanswered)"
        status_lines = [
            "Pulse Status:",
            f"  Heartbeat: {heartbeat_line}",
            f"  Away mode: {self._away_mode_text()}",
            f"  Quiet mode: {'on — /quiet to resume' if quiet else 'off'}",
            f"  LLM server: {'connected' if self._engine.llm._available else 'disconnected'}",
            f"  Active schedules: {len(active_schedules)}",
        ]
        for s in active_schedules[:5]:
            status_lines.append(f"    - {s['task']} ({s.get('schedule_type', '?')})")

        await update.message.reply_text("\n".join(status_lines))

    _AWAY_MODE_HELP = {
        "always": "heartbeats keep their usual rhythm while you're away",
        "taper": "each unanswered heartbeat waits twice as long as the last",
        "once": "one heartbeat after you go quiet, then none until you write",
    }

    def _away_mode_text(self) -> str:
        """'once (set by /heartbeat; config: always)' style summary for /status."""
        engine = self._engine
        mode = engine.away_mode
        if engine._away_mode_override:
            return f"{mode} (set by /heartbeat; config: {engine._away_mode_config})"
        return mode

    async def _cmd_heartbeat(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /heartbeat — run one heartbeat now, or switch the away mode.

        /heartbeat                  run one heartbeat now (ignores quiet hours)
        /heartbeat once|taper|always  away mode (kept across restarts)
        /heartbeat default          back to the config's away mode
        /heartbeat mode             show the current away mode
        """
        engine = self._engine
        if not engine:
            await update.message.reply_text("Engine not connected yet.")
            return

        word = (context.args[0].strip().lower() if context.args else "")
        if word in ("always", "taper", "once", "default", "reset"):
            mode = engine.set_away_mode(None if word in ("default", "reset") else word)
            suffix = " (until /heartbeat default)" if engine._away_mode_override else " (from config)"
            await update.message.reply_text(
                f"Away mode: {mode}{suffix} — {self._AWAY_MODE_HELP[mode]}."
            )
            return
        if word in ("mode", "status", "help"):
            await update.message.reply_text(
                f"Away mode: {self._away_mode_text()} — {self._AWAY_MODE_HELP[engine.away_mode]}.\n\n"
                "/heartbeat — run one heartbeat now\n"
                "/heartbeat once | taper | always — change the away mode (kept across restarts)\n"
                "/heartbeat default — back to the config setting"
            )
            return
        if word:
            await update.message.reply_text(
                "I know: /heartbeat (run one now), /heartbeat once | taper | always, "
                "/heartbeat default, /heartbeat mode."
            )
            return

        if engine._heartbeat_in_progress:
            await update.message.reply_text("A heartbeat is already running — hang on a moment.")
            return

        name = engine.context.ai_name
        typing_task = self._start_typing_loop(update.effective_chat)
        try:
            response = await engine.run_heartbeat_tick(manual=True)
        except RuntimeError:
            await update.message.reply_text("A heartbeat is already running — hang on a moment.")
            return
        except Exception as e:
            logger.error(f"/heartbeat failed: {e}", exc_info=True)
            await update.message.reply_text(f"Heartbeat failed: {e}")
            return
        finally:
            typing_task.cancel()

        # A notify already arrived as its own message; only report the quiet outcomes.
        if response is None and engine._heartbeat_skipped:
            await update.message.reply_text(
                "Couldn't run the heartbeat — the model isn't reachable right now."
            )
        elif response is None or response.action != "notify":
            await update.message.reply_text(f"{name} spent this heartbeat quietly — no message this time.")

    async def _cmd_quiet(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /quiet — sticky toggle for manual quiet mode (no heartbeats).

        Saved by the engine, so it stays on across restarts too.
        """
        if self._engine:
            if self._engine.set_manual_quiet(not self._engine._manual_quiet):
                await update.message.reply_text(
                    "Quiet mode on — no proactive messages, even while we chat. "
                    "Send /quiet again to turn it back off (check /status anytime)."
                )
            else:
                await update.message.reply_text(
                    "Quiet mode off — heartbeats resumed!"
                )
        else:
            await update.message.reply_text("Engine not connected.")

    async def _cmd_ping(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /ping — instant bot-alive check (no LLM needed)."""
        history_len = 0
        llm_ok = False
        if self._engine:
            history_len = len(self._engine.context._load_conversation())
            llm_ok = self._engine.llm._available is not False
        await update.message.reply_text(
            f"pong! Bot alive.\n"
            f"  Conversation history: {history_len} messages\n"
            f"  LLM last known: {'ok' if llm_ok else 'down'}"
        )

    async def _cmd_tasks(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /tasks — show task list directly, no LLM involved."""
        if not self._engine or not self._engine.skill_registry:
            await update.message.reply_text("Engine not connected yet.")
            return

        tasks_skill = self._engine.skill_registry.get_skill("tasks")
        if not tasks_skill:
            await update.message.reply_text("Tasks skill not loaded.")
            return

        data = tasks_skill._read_tasks()
        tasks = data.get("tasks", [])
        if not tasks:
            await update.message.reply_text("No tasks yet!")
            return

        # Show all tasks — pending first, then completed
        pending = [t for t in tasks if not t["completed"]]
        completed = [t for t in tasks if t["completed"]]

        lines = ["📋 Tasks:"]
        for t in pending:
            lines.append(f"  ☐ {t['id']}. {t['description']}")
        for t in completed:
            lines.append(f"  ✅ {t['id']}. {t['description']}")

        await update.message.reply_text("\n".join(lines))

    async def _cmd_tasks_clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /tasks_clear — remove all completed tasks."""
        if not self._engine or not self._engine.skill_registry:
            await update.message.reply_text("Engine not connected yet.")
            return

        tasks_skill = self._engine.skill_registry.get_skill("tasks")
        if not tasks_skill:
            await update.message.reply_text("Tasks skill not loaded.")
            return

        data = tasks_skill._read_tasks()
        before = len(data.get("tasks", []))
        data["tasks"] = [t for t in data["tasks"] if not t["completed"]]
        after = len(data["tasks"])
        tasks_skill._write_tasks(data)

        cleared = before - after
        if cleared:
            await update.message.reply_text(f"Cleared {cleared} completed task{'s' if cleared != 1 else ''}.")
        else:
            await update.message.reply_text("Nothing to clear — no completed tasks.")

    async def _cmd_remind(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /remind <text> — quick reminder via scheduler."""
        if not self._engine:
            await update.message.reply_text("Engine not connected yet.")
            return

        text = update.message.text.replace("/remind", "").strip()
        if not text:
            await update.message.reply_text("Usage: /remind <what to remember> in <time>\nExample: /remind check deployment in 2 hours")
            return

        # Try to split into task and time
        if " in " in text:
            parts = text.rsplit(" in ", 1)
            task = parts[0].strip()
            when = "in " + parts[1].strip()
        else:
            task = text
            when = "in 1 hours"  # default: 1 hour

        entry = self._engine.scheduler.add(
            task=f"Remind user: {task}",
            created_by="user-telegram",
            when=when
        )
        if entry.pop("_was_deduped", False):
            existing_when = entry.get("run_at_local") or entry.get("cron") or entry.get("run_at", "?")
            await update.message.reply_text(
                f"⚠️ Reminder rejected — a similar one already exists.\n"
                f"Existing: \"{entry.get('task', '')}\"\n"
                f"Fires at: {existing_when}\n"
                f"ID: {entry['id']}"
            )
        else:
            await update.message.reply_text(f"Got it! I'll remind you: \"{task}\"\nSchedule ID: {entry['id']}")

    async def _cmd_garden(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /garden — render personal garden state and send as PNG."""
        if not self._engine or not self._engine.skill_registry:
            await update.message.reply_text("Engine not connected yet.")
            return

        garden_skill = self._engine.skill_registry.get_skill("garden")
        if not garden_skill:
            await update.message.reply_text("Garden skill not loaded.")
            return

        await update.message.chat.send_action("upload_photo")
        
        # Trigger a view (this queues the PNG snapshot)
        result = await asyncio.to_thread(garden_skill.execute, "garden_view", {"show": True})
        
        # The garden is the resident's own work — credit them by name
        context_mgr = getattr(self._engine, "context", None)
        resident = getattr(context_mgr, "ai_name", "") or "Your companion"
        grid = result.split("\n\n(A PNG snapshot")[0]  # that note is for the companion, not Lena

        # Pull from queue and send directly
        if garden_skill.pending_images:
            img_path = garden_skill.pending_images.pop(0)
            if not await self.send_photo(img_path, caption=f"Here's {resident}'s garden 🌿"):
                await update.message.reply_text(f"{resident}'s garden picture wouldn't send, but here's the view:\n\n{grid}")
        else:
            await update.message.reply_text(f"Couldn't draw {resident}'s garden right now, but here's the view:\n\n{grid}")

    async def _cmd_timeout(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /timeout — check status or clear active timeout."""
        if not self._engine:
            await update.message.reply_text("Engine not connected yet.")
            return

        text = update.message.text.replace("/timeout", "").strip()
        if text.lower() == "clear":
            if self._engine._lift_timeout(note="admin_override", lifted_by="admin_override"):
                await update.message.reply_text("✅ Timeout cleared.")
            else:
                await update.message.reply_text("No active timeout to clear.")
            return

        timeout = self._engine._check_timeout_state()
        if not timeout:
            await update.message.reply_text("No active timeout.")
            return

        msg = self._engine._format_timeout_message(timeout)
        history = self._engine.db.get_timeout_history(limit=5) if self._engine.db else []
        count = len(history)
        
        status = f"Current Status:\n{msg}\n\n(Total timeouts with this user: {count})"
        await update.message.reply_text(status)

    async def _cmd_retry(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /retry — re-process the last user message."""
        try:
            if not self._engine:
                await update.message.reply_text("Engine not connected yet.")
                return

            if not self._last_user_message:
                await update.message.reply_text("Nothing to retry — send a message first!")
                return

            # Let the user know we're on it
            preview = self._last_user_message[:50] + ("..." if len(self._last_user_message) > 50 else "")
            await update.message.reply_text(f"🔄 Retrying: \"{preview}\"")

            # Keep typing indicator alive
            typing_task = self._start_typing_loop(update.effective_chat)
            try:
                # Route to companion via the engine using the stashed message
                reply, tools_used, reasoning, msg_db_ids = await self._engine.handle_message(
                    self._last_user_message, source="telegram",
                    channel_message_id=update.message.message_id
                )
            finally:
                typing_task.cancel()

            # Stash reply for /resend
            self._last_reply = reply
            self._last_reply_reasoning = reasoning
            self._last_reply_tools = tools_used

            # Handle output same as _on_message
            voice_sent = await self._send_pending_skill_output(
                update.message, reply or "", tools_used
            )

            if self._show_reasoning and reasoning:
                await self._send_reasoning(update.message, reasoning)

            if tools_used:
                tool_names = ", ".join(dict.fromkeys(tools_used))
                await self._reply_with_retry(update.message, f"🔧 {tool_names}")

            if reply:
                sent = await self._reply_with_retry(
                    update.message, reply, reply_markup=self._voice_markup(),
                    markdown=True
                )
                if sent and msg_db_ids:
                    self._engine.db.update_message_channel_id(msg_db_ids[-1], sent.message_id)
            elif not voice_sent:
                # Surface the specific error from the LLM client
                await self._reply_with_retry(
                    update.message, self._llm_failure_text("Retry failed — no response from LLM")
                )
        except Exception as e:
            logger.error(f"Retry handler crashed: {e}", exc_info=True)
            try:
                await update.message.reply_text(f"(Retry crashed: {e})")
            except Exception:
                pass

    async def _cmd_resend(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /resend — re-deliver the last generated reply without re-calling the LLM.

        Unlike /retry (which regenerates from the LLM), /resend simply re-sends
        the text that was already generated but may have failed to deliver due
        to Telegram API timeouts.
        """
        try:
            if not self._last_reply:
                await update.message.reply_text(
                    "Nothing to resend — no previous reply stored."
                )
                return

            logger.info(f"Resending last reply ({len(self._last_reply)} chars)")

            if self._show_reasoning and self._last_reply_reasoning:
                await self._send_reasoning(update.message, self._last_reply_reasoning)

            if self._last_reply_tools:
                tool_names = ", ".join(dict.fromkeys(self._last_reply_tools))
                await self._reply_with_retry(update.message, f"🔧 {tool_names}")

            await self._reply_with_retry(
                update.message, self._last_reply,
                reply_markup=self._voice_markup(),
                markdown=True
            )
        except Exception as e:
            logger.error(f"Resend handler crashed: {e}", exc_info=True)
            try:
                await update.message.reply_text(f"(Resend failed: {e})")
            except Exception:
                pass

    # --- Message handler ---

    async def _on_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming text messages — accumulate multi-part messages, then route.

        Telegram splits long user messages (>4096 chars) into multiple separate
        updates. Without accumulation, each part triggers its own LLM call —
        the companion sees two half-messages and replies twice. We wait briefly
        for follow-up parts, concatenate, and send as one message.
        """
        try:
            if not self._engine:
                await update.message.reply_text("I'm still starting up, give me a moment...")
                return

            user_message = update.message.text
            logger.info(f"Telegram message from user: {user_message[:50]}...")

            # Reply-to-edit: if user replies to a pending voice draft, apply correction and send
            reply_to = update.message.reply_to_message
            if reply_to and reply_to.message_id in self._pending_transcriptions:
                pending = self._pending_transcriptions[reply_to.message_id]
                corrected = user_message.replace("Reply to this message to edit", "")
                corrected = corrected.lstrip("🎙️").strip()
                pending["text"] = corrected
                logger.info(f"Voice draft edited via reply (msg {reply_to.message_id}), auto-sending")
                await self._process_voice_transcription(pending, reply_to.message_id)
                return

            # Reply to a shared draft: save it as feedback on that version and
            # tell the companion which draft it's about.
            if reply_to and self._engine.skill_registry:
                docs_skill = self._engine.skill_registry.get_skill("documents")
                if docs_skill and hasattr(docs_skill, "reply_context"):
                    prefix = docs_skill.reply_context(reply_to.message_id, user_message)
                    if prefix:
                        user_message = prefix + user_message

            # Accumulate: add this part and reset the debounce timer.
            # If another part arrives within _accumulate_delay, the timer
            # resets and we keep collecting. When the timer fires, we
            # concatenate everything and process as one message.
            self._pending_parts.append(user_message)
            self._pending_update = update

            # Cancel previous debounce timer (new part arrived)
            if self._accumulate_task and not self._accumulate_task.done():
                self._accumulate_task.cancel()

            self._accumulate_task = asyncio.create_task(
                self._process_accumulated(update)
            )

        except Exception as e:
            logger.error(f"Message handler crashed: {e}", exc_info=True)
            try:
                await update.message.reply_text("(Something went wrong on my end — check the logs!)")
            except Exception:
                pass

    async def _process_accumulated(self, update: Update):
        """Wait for the accumulation window, then process the full message."""
        await asyncio.sleep(self._accumulate_delay)

        # Grab all accumulated parts and clear the buffer
        parts = self._pending_parts
        self._pending_parts = []
        reply_update = self._pending_update
        self._pending_update = None

        if not parts:
            return

        # Concatenate all parts into one message
        full_message = "\n".join(parts)
        if len(parts) > 1:
            logger.info(f"Accumulated {len(parts)} message parts into one ({len(full_message)} chars)")

        self._last_user_message = full_message

        try:
            # Keep typing indicator alive for the entire generation
            typing_task = self._start_typing_loop(update.effective_chat)
            try:
                # Get response from companion via the engine
                reply, tools_used, reasoning, msg_db_ids = await self._engine.handle_message(
                    full_message, source="telegram",
                    channel_message_id=reply_update.message.message_id
                )
            finally:
                typing_task.cancel()

            # Stash reply for /resend
            self._last_reply = reply
            self._last_reply_reasoning = reasoning
            self._last_reply_tools = tools_used

            # Check for pending voice/skill output
            voice_sent = await self._send_pending_skill_output(
                reply_update.message, reply or "", tools_used
            )

            # Optional: show the model's chain of thought before the reply.
            # Goes out before the text so the user reads "thinking → answer"
            # in natural top-to-bottom order.
            if self._show_reasoning and reasoning:
                await self._send_reasoning(reply_update.message, reasoning)

            if tools_used:
                tool_names = ", ".join(dict.fromkeys(tools_used))
                await self._reply_with_retry(reply_update.message, f"🔧 {tool_names}")
            if reply:
                # Send text reply (even after voice — companion may want both)
                sent = await self._reply_with_retry(
                    reply_update.message, reply, reply_markup=self._voice_markup(),
                    markdown=True
                )
                if sent and msg_db_ids:
                    self._engine.db.update_message_channel_id(msg_db_ids[-1], sent.message_id)
            elif not voice_sent:
                await self._reply_with_retry(
                    reply_update.message, self._llm_failure_text("I'm having trouble thinking right now")
                )
        except Exception as e:
            logger.error(f"Accumulated message processing crashed: {e}", exc_info=True)
            try:
                await reply_update.message.reply_text(
                    "(Something went wrong on my end — check the logs!)"
                )
            except Exception:
                pass

    async def _on_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming photo messages — download, base64 encode, send to companion."""
        try:
            if not self._engine:
                await update.message.reply_text("I'm still starting up, give me a moment...")
                return

            # Get the highest resolution photo (last in the list)
            photo = update.message.photo[-1]
            caption = update.message.caption or "What do you see in this image?"
            self._last_user_message = caption

            logger.info(f"Telegram photo from user ({photo.width}x{photo.height}, caption: {caption[:50]}...)")

            # Keep typing indicator alive through download + generation
            typing_task = self._start_typing_loop(update.effective_chat)
            try:
                # Download the photo as bytes
                photo_bytes = await self._download_photo_with_retry(photo)

                # Convert to base64 data URI
                b64 = base64.b64encode(photo_bytes).decode("utf-8")
                image_url = f"data:image/jpeg;base64,{b64}"

                logger.info(f"Photo downloaded: {len(photo_bytes)} bytes, sending to LLM...")

                # Get response from companion via the engine (with image)
                reply, tools_used, reasoning, msg_db_ids = await self._engine.handle_message(
                    caption, source="telegram", image_url=image_url,
                    channel_message_id=update.message.message_id
                )
            finally:
                typing_task.cancel()

            voice_sent = await self._send_pending_skill_output(
                update.message, reply or "", tools_used
            )
            if self._show_reasoning and reasoning:
                await self._send_reasoning(update.message, reasoning)
            if tools_used:
                tool_names = ", ".join(dict.fromkeys(tools_used))
                await self._reply_with_retry(update.message, f"🔧 {tool_names}")
            if reply:
                sent = await self._reply_with_retry(
                    update.message, reply, reply_markup=self._voice_markup(),
                    markdown=True
                )
                if sent and msg_db_ids:
                    self._engine.db.update_message_channel_id(msg_db_ids[-1], sent.message_id)
            elif not voice_sent:
                await self._reply_with_retry(
                    update.message,
                    "(I can't process images right now — the model might not support vision, "
                    "or the LLM server might be down)"
                )
        except Exception as e:
            logger.error(f"Photo handler crashed: {e}", exc_info=True)
            try:
                await update.message.reply_text("(Something went wrong processing that image — check the logs!)")
            except Exception:
                pass

    def _compose_document_message(self, saved, caption: str) -> str:
        """Build the model-visible message for an incoming document.

        Small extracted text goes inline (like a paste); longer documents get
        a head slice plus a pointer to the documents skill; unreadable files
        get an honest note. The human's caption always comes last.
        """
        from core.documents import extract_text

        inline_limit = 8000
        head_chars = 3500
        text, note = extract_text(saved)
        name = saved.name

        if text and len(text) <= inline_limit:
            block = (
                f"[Your human sent a document: {name}]\n---\n{text}\n---\n"
                f"[End of document.]"
            )
        elif text:
            block = (
                f"[Your human sent a document: {name} — {len(text)} characters. "
                f"It begins:]\n---\n{text[:head_chars]}\n---\n"
                f"[Document continues. Read the rest with "
                f"read_document(filename=\"{name}\") — load the documents "
                f"tools via search_tools first if they aren't loaded.]"
            )
        else:
            block = (
                f"[Your human sent a file: {name}. It is saved in your inbox, "
                f"but its text could not be read: {note}]"
            )

        if caption.strip():
            return f"{block}\n\nTheir message with it: {caption.strip()}"
        return block

    async def _on_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming file attachments — save to inbox, extract text, respond."""
        try:
            if not self._engine:
                await update.message.reply_text("I'm still starting up, give me a moment...")
                return

            from core.documents import MAX_DOCUMENT_BYTES, save_to_inbox

            doc = update.message.document
            filename = doc.file_name or "document"
            size = doc.file_size or 0
            caption = update.message.caption or ""
            logger.info(f"Telegram document from user: {filename} ({size} bytes)")

            if size > MAX_DOCUMENT_BYTES:
                await self._reply_with_retry(
                    update.message,
                    "(That file is too large for me — Telegram only lets bots "
                    "download files up to ~19MB.)"
                )
                return

            typing_task = self._start_typing_loop(update.effective_chat)
            try:
                # Same retry helper as photos — works for any attachment.
                data = await self._download_photo_with_retry(doc)
                saved = save_to_inbox(self._inbox_dir, filename, bytes(data))
                logger.info(f"Document saved to inbox: {saved.name} ({len(data)} bytes)")

                message = self._compose_document_message(saved, caption)
                docs_skill = (self._engine.skill_registry.get_skill("documents")
                              if self._engine.skill_registry else None)
                if docs_skill and hasattr(docs_skill, "revision_hint"):
                    reply_to = update.message.reply_to_message
                    message += docs_skill.revision_hint(
                        saved.name, reply_to.message_id if reply_to else None)
                self._last_user_message = message

                reply, tools_used, reasoning, msg_db_ids = await self._engine.handle_message(
                    message, source="telegram",
                    channel_message_id=update.message.message_id
                )
            finally:
                typing_task.cancel()

            voice_sent = await self._send_pending_skill_output(
                update.message, reply or "", tools_used
            )
            if self._show_reasoning and reasoning:
                await self._send_reasoning(update.message, reasoning)
            if tools_used:
                tool_names = ", ".join(dict.fromkeys(tools_used))
                await self._reply_with_retry(update.message, f"🔧 {tool_names}")
            if reply:
                sent = await self._reply_with_retry(
                    update.message, reply, reply_markup=self._voice_markup(),
                    markdown=True
                )
                if sent and msg_db_ids:
                    self._engine.db.update_message_channel_id(msg_db_ids[-1], sent.message_id)
            elif not voice_sent:
                await self._reply_with_retry(
                    update.message,
                    f"(I couldn't respond right now, but '{saved.name}' is saved "
                    "in my inbox — ask me about it again later.)"
                )
        except Exception as e:
            logger.error(f"Document handler crashed: {e}", exc_info=True)
            try:
                await update.message.reply_text("(Something went wrong with that file — check the logs!)")
            except Exception:
                pass

    async def _on_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming voice messages — transcribe and show draft for review."""
        try:
            if not self._engine:
                await update.message.reply_text("I'm still starting up, give me a moment...")
                return

            logger.info(f"Telegram voice message ({update.message.voice.duration}s)")

            # Auto-confirm any previous pending transcription
            await self._auto_confirm_pending_voice()

            typing_task = self._start_typing_loop(update.effective_chat)
            try:
                voice = update.message.voice
                file = await voice.get_file()
                ogg_path = Path(self._transcriber.data_dir) / f"_voice_{update.message.message_id}.ogg"
                await file.download_to_drive(str(ogg_path))

                text = await self._transcriber.transcribe(ogg_path)

                if not text:
                    await self._reply_with_retry(update.message, "(I couldn't make out what you said — try again?)")
                    return

                logger.info(f"Voice transcribed: {text[:80]}...")
            finally:
                typing_task.cancel()

            # Post draft with review buttons instead of routing immediately
            draft_text = f"🎙️ {text}{_VOICE_REVIEW_HINT}"
            sent = await self._reply_with_retry(
                update.message, draft_text,
                reply_markup=_VOICE_REVIEW_MARKUP, markdown=True
            )
            if sent:
                self._pending_transcriptions[sent.message_id] = {
                    "text": text,
                    "user_msg": update.message,
                }
                logger.info(f"Voice draft posted (msg {sent.message_id}), awaiting review")

        except Exception as e:
            logger.error(f"Voice handler crashed: {e}", exc_info=True)
            try:
                await update.message.reply_text("(Something went wrong transcribing that — check the logs!)")
            except Exception:
                pass

    async def _auto_confirm_pending_voice(self):
        """Auto-confirm all pending voice transcriptions (e.g. when a new voice arrives)."""
        for bot_msg_id, pending in list(self._pending_transcriptions.items()):
            logger.info(f"Auto-confirming pending voice draft (msg {bot_msg_id})")
            await self._process_voice_transcription(pending, bot_msg_id)

    async def _process_voice_transcription(self, pending: dict, bot_msg_id: int):
        """Route a confirmed voice transcription to the companion."""
        self._pending_transcriptions.pop(bot_msg_id, None)
        text = pending["text"]
        user_msg = pending["user_msg"]

        # Remove the review buttons and hint from the draft message
        try:
            await self.app.bot.edit_message_text(
                chat_id=user_msg.chat.id,
                message_id=bot_msg_id,
                text=f"🎙️ {text}",
            )
        except Exception:
            pass

        self._last_user_message = f"🎙️ {text}"

        typing_task = self._start_typing_loop(user_msg.chat)
        try:
            reply, tools_used, reasoning, msg_db_ids = await self._engine.handle_message(
                f"🎙️ {text}", source="telegram",
                channel_message_id=user_msg.message_id
            )
        finally:
            typing_task.cancel()

        voice_sent = await self._send_pending_skill_output(
            user_msg, reply or "", tools_used
        )
        if self._show_reasoning and reasoning:
            await self._send_reasoning(user_msg, reasoning)
        if tools_used:
            tool_names = ", ".join(dict.fromkeys(tools_used))
            await self._reply_with_retry(user_msg, f"🔧 {tool_names}")
        if reply:
            sent = await self._reply_with_retry(
                user_msg, reply, reply_markup=self._voice_markup(),
                markdown=True
            )
            if sent and msg_db_ids:
                self._engine.db.update_message_channel_id(msg_db_ids[-1], sent.message_id)
        elif not voice_sent:
            await self._reply_with_retry(user_msg, "(I'm having trouble thinking right now — llama-server might be down)")

    async def _send_editable_draft(self, version_ref: str):
        """Send the raw .md of a shared draft version (📝 button on a reading copy)."""
        if not self._engine or not self._engine.skill_registry:
            return
        docs_skill = self._engine.skill_registry.get_skill("documents")
        if not docs_skill or not hasattr(docs_skill, "editable_copy"):
            return
        try:
            version_id = int(version_ref)
        except (TypeError, ValueError):
            return
        item = docs_skill.editable_copy(version_id)
        if not item:
            await self.send("(That draft version isn't on the desk anymore.)")
            return
        sent = await self.send_document_bytes(item["data"], item["filename"], item["caption"])
        if sent:
            # A reply to the .md counts as feedback on the same version.
            docs_skill.on_share_sent(item, sent.message_id, self.chat_id)

    async def _on_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle inline keyboard button taps (TTS, voice review)."""
        query = update.callback_query
        if not query:
            return

        # Acknowledge the tap so Telegram dismisses the loading spinner
        try:
            await query.answer()
        except Exception:
            pass

        # --- Voice review buttons ---
        if query.data == "voice_send":
            if not query.message:
                return
            pending = self._pending_transcriptions.get(query.message.message_id)
            if not pending:
                try:
                    await query.answer("Already processed!", show_alert=False)
                except Exception:
                    pass
                return
            await self._process_voice_transcription(pending, query.message.message_id)
            return

        if query.data == "voice_cancel":
            if not query.message:
                return
            pending = self._pending_transcriptions.pop(query.message.message_id, None)
            if not pending:
                return
            try:
                await query.message.edit_text("~🎙️ Cancelled~", parse_mode="MarkdownV2")
            except Exception:
                try:
                    await query.message.delete()
                except Exception:
                    pass
            logger.info(f"Voice draft cancelled (msg {query.message.message_id})")
            return

        # --- Writing desk: send the editable Markdown of a shared draft ---
        if query.data and query.data.startswith("desk_md:"):
            await self._send_editable_draft(query.data.split(":", 1)[1])
            return

        if query.data != "tts":
            return

        if not self._engine or not self._engine.skill_registry:
            return

        tts_skill = self._engine.skill_registry.get_skill("tts")
        if not tts_skill or not getattr(tts_skill, "is_configured", False):
            try:
                await query.answer("Voice not configured", show_alert=True)
            except Exception:
                pass
            return

        if not query.message:
            return
        text = query.message.text
        if not text:
            return

        # Reject double-taps while a synthesis for this message is already
        # running. The user can re-tap freely once it finishes — that's a
        # legit feature in design mode (each take is slightly different).
        message_id = query.message.message_id
        if message_id in self._tts_in_flight:
            try:
                await query.answer("Still generating the previous take...", show_alert=False)
            except Exception:
                pass
            return

        self._tts_in_flight.add(message_id)
        logger.info(f"[TTS button] Generating voice for: {text[:60]}...")

        try:
            # Show "recording voice..." indicator while we synthesize
            typing_task = self._start_typing_loop(query.message.chat, "record_voice")
            try:
                # synthesize() is sync (uses asyncio.run internally) — offload
                # to a thread so it doesn't block the event loop during inference
                ogg_path = await asyncio.to_thread(tts_skill.synthesize, text)
            finally:
                typing_task.cancel()

            if not ogg_path:
                try:
                    await query.message.reply_text("(Voice generation failed — check the logs)")
                except Exception:
                    pass
                return

            # _send_voice replies to the message and unlinks the OGG when done.
            # Replying to the original text gives us the "↳ replying to: ..."
            # visual link even though the voice appears at the bottom of the chat.
            await self._send_voice(query.message, ogg_path)
        finally:
            self._tts_in_flight.discard(message_id)

    # --- Error handler ---

    async def _on_error(self, update: object, context: ContextTypes.DEFAULT_TYPE):
        """Handle errors gracefully — log them without crashing."""
        error = context.error

        # Network-related errors — just log briefly, polling auto-recovers
        network_errors = (ConnectionError, TimeoutError, OSError)
        try:
            import telegram.error as tg_errors
            network_errors = (
                tg_errors.TimedOut, tg_errors.NetworkError,
                ConnectionError, TimeoutError, OSError,
            )
        except ImportError:
            pass

        if isinstance(error, network_errors):
            logger.info(f"Telegram: network blip, retrying... ({type(error).__name__})")
            return

        # Catch httpx transport errors too
        try:
            import httpx
            if isinstance(error, (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError)):
                logger.info(f"Telegram: network blip, retrying... ({type(error).__name__})")
                return
        except ImportError:
            pass

        # Actual errors worth logging
        logger.error(f"Telegram error: {error}")
