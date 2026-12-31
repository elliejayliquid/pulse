"""Offline checks for turns: what Telegram delivers, and one turn at a time.

No model or network: the LLM, skills and Telegram message are fakes.
Run: python scripts/test_channel_turns.py
"""

import asyncio
import logging
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.context as context_module  # noqa: E402
from channels.telegram import TelegramChannel  # noqa: E402
from core.chat_log import ChatLog  # noqa: E402
from core.db import PulseDatabase  # noqa: E402
from core.engine import PulseEngine  # noqa: E402
from core.llm import PulseResponse  # noqa: E402

logging.disable(logging.CRITICAL)
failures = 0
ContextClass = next(v for v in vars(context_module).values()
                    if isinstance(v, type) and "save_conversation" in vars(v))


def check(label, cond):
    global failures
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        failures += 1


class FakeSkills:
    def __init__(self):
        self.skills = {
            "tts": SimpleNamespace(pending_voices=[]),
            "web_search": SimpleNamespace(pending_sources=[], pending_images=[]),
            "paint": SimpleNamespace(pending_images=[], pending_paint_info=[]),
            "sticker": SimpleNamespace(pending_stickers=[]),
            "garden": SimpleNamespace(pending_images=[]),
        }

    def get_skill(self, name):
        return self.skills.get(name)

    def get_skill_summary(self, *a):
        return []

    get_on_demand_manifest = lambda self, **k: []
    get_heartbeat_shelf_names = lambda self: []
    get_heartbeat_invitations = lambda self, *a: []
    get_always_tools = lambda self: [{"function": {"name": "speak"}}]
    get_all_tools = get_always_tools
    get_all_skills = lambda self: []
    get_heartbeat_tools = lambda self, *a: self.get_always_tools()


class FakeLLM:
    """Replies through self.script(messages) -> (text, tools), in a worker thread."""
    last_reasoning = ""
    last_error = ""
    running = 0
    overlapped = False

    def is_available(self):
        return True

    def chat_with_tools(self, messages, tools, registry, **kwargs):
        self.running += 1
        self.overlapped = self.overlapped or self.running > 1
        try:
            return self.script(messages)
        finally:
            self.running -= 1


class Rig:
    def __init__(self, tmp):
        ctx = ContextClass.__new__(ContextClass)
        ctx._db = PulseDatabase(Path(tmp) / "test.db")
        ctx._active_session_id = None
        ctx.paths = {}
        ctx.budget = {"conversation": 100000}
        ctx.build_conversation_prompt = lambda message, *a, **k: [{"role": "user", "content": message}]
        ctx.build_heartbeat_prompt = lambda **k: [{"role": "user", "content": "<heartbeat>"}]
        ctx.build_task_prompt = lambda task, **k: [{"role": "user", "content": "<task>"}]
        ctx.ai_name, ctx.user_name = "Nova", "Sam"
        self.sent = []
        self.skills = FakeSkills()
        self.llm = FakeLLM()

        e = self.engine = PulseEngine.__new__(PulseEngine)
        e.config, e.context, e.db, e.llm = {}, ctx, ctx._db, self.llm
        e.chat_log = ChatLog(ctx._db, "nova")
        e.skill_registry, e.tools_enabled = self.skills, True
        e.max_tool_rounds, e.default_tool_loop_mode = 5, "capped"
        e.interval, e._heartbeat_randomize = 1800, False
        e._away_mode_config, e._away_mode_override = "always", None
        e._unanswered_heartbeats, e._manual_quiet = 0, False
        e._heartbeat_state_path, e._heartbeat_debug = None, False
        e._heartbeat_in_progress = e._heartbeat_skipped = False
        e._last_activity = e._last_conversation_at = time.time()
        e._next_heartbeat_target = None
        e._last_tick_at = e._last_tick_action = e._last_tick_summary = None
        e._check_timeout_state = lambda: None
        e._link_note = lambda *a: ""
        e._in_quiet_hours = lambda: False
        e._log_action = lambda *a, **k: None
        e._log_tool_payload_breakdown = lambda *a: None
        e._save_heartbeat_episode = lambda *a: None
        e._suppress_repeat_notify = lambda *a, **k: None
        e.scheduler = SimpleNamespace(
            get_due_tasks=lambda: [{"id": "r1", "task": "tea"}], mark_completed=lambda i: None)

        t = self.telegram = TelegramChannel.__new__(TelegramChannel)
        t._engine, t._accumulate_delay = e, 0
        t._pending_parts, t._pending_update = [], None
        t._show_reasoning = True
        t._last_user_message = t._last_reply = None
        t._voice_markup = lambda: None
        t._start_typing_loop = lambda chat, action="typing": asyncio.create_task(asyncio.sleep(60))
        t.flush_desk_files = self._async(lambda: 0)

        async def reply(message, text, *a, **k):
            await asyncio.sleep(0)
            self.sent.append(("text", text))
            return SimpleNamespace(message_id=900 + len(self.sent))

        async def send(message, **k):
            self.sent.append(("proactive", message))
            return 700 + len(self.sent)

        async def voice(*a, **k):
            await asyncio.sleep(0.02)
            self.sent.append(("voice", a[-1].name))

        t._reply_with_retry = reply
        t._send_reasoning = self._async(lambda m, r: self.sent.append(("reasoning", r)))
        t._send_voice = voice
        t.send_voice_file = voice
        t.send = send
        t.send_photo = self._async(lambda p, *a: self.sent.append(("photo", p)))
        t.send_sticker = self._async(lambda s: self.sent.append(("sticker", s)))
        e.channels = {"telegram": t}

    @staticmethod
    def _async(fn):
        async def inner(*a, **k):
            return fn(*a, **k)
        return inner

    async def say(self, text, message_id=1):
        """A Telegram text message, all the way through the real channel code."""
        update = SimpleNamespace(effective_chat=None, message=SimpleNamespace(message_id=message_id))
        self.telegram._pending_parts.append(text)
        self.telegram._pending_update = update
        await self.telegram._process_accumulated(update)

    def rows(self):
        return [(r["role"], r["content"]) for r in
                self.engine.db.conn.execute("SELECT * FROM messages ORDER BY id")]


def scenario(title, body):
    print(title)
    with tempfile.TemporaryDirectory() as tmp:
        rig = Rig(tmp)
        try:
            asyncio.run(body(rig))
        finally:
            rig.engine.db.close()


async def telegram_reply(rig):
    def script(messages):
        s = rig.skills.skills
        s["tts"].pending_voices.append((Path("v1.ogg"), "hello aloud"))
        s["web_search"].pending_sources.append({"title": "Herons", "url": "https://h.example"})
        s["paint"].pending_images.append("p.png")
        s["paint"].pending_paint_info.append("🎨 'Heron'")
        s["sticker"].pending_stickers.append("stk")
        rig.llm.last_reasoning = "thinking"
        return "Hi Sam", ["speak", "web_search", "speak"]
    rig.llm.script = script
    await rig.say("hello", 41)
    check("everything arrives in today's order", rig.sent == [
        ("voice", "v1.ogg"), ("text", "📎 Sources:\n  • Herons\n    https://h.example"),
        ("photo", "p.png"), ("sticker", "stk"), ("reasoning", "thinking"),
        ("text", "🔧 speak, web_search"), ("text", "Hi Sam")])
    rows = rig.rows()
    check("history keeps the spoken text, painting and reply",
          rows[1] == ("assistant", "🔊 hello aloud\n🎨 'Heron'\nHi Sam"))
    check("the user's message is stamped", rows[0][1].startswith("[") and rows[0][1].endswith("] hello"))
    ids = [r[0] for r in rig.engine.db.conn.execute("SELECT channel_message_id FROM messages ORDER BY id")]
    check("both rows carry their Telegram ids", ids == [41, 907])
    check("/resend has the reply", rig.telegram._last_reply == "Hi Sam")
    user, nova = rig.engine.chat_log.page()
    check("the chat log has the plain message", user["parts"] == [{"type": "text", "text": "hello"}]
          and (user["author"], user["origin"]) == ("user", "telegram"))
    check("and the reply with everything in it", [p["type"] for p in nova["parts"]] ==
          ["voice", "sources", "image", "sticker", "text", "tools"] and nova["author_id"] == "nova")


async def proactive(rig):
    rig.llm.script = lambda m: ('{"action": "notify", "message": "Thinking of you"}', [])
    await rig.engine.run_heartbeat_tick()
    check("a heartbeat message goes to Telegram", rig.sent == [("proactive", "Thinking of you")])
    check("and into history", rig.rows() == [("assistant", "[Heartbeat] Thinking of you")])
    await rig.engine._check_due_tasks()
    check("so does a reminder", rig.rows()[-1] == ("assistant", "[Scheduled reminder] Thinking of you"))
    rig.llm.script = lambda m: ('{"action": "silent"}', [])
    await rig.engine.run_heartbeat_tick()
    check("a silent heartbeat sends and stores nothing", len(rig.sent) == 2 and len(rig.rows()) == 2)
    check("the chat log knows where each came from",
          [(e["origin"], e["parts"][0]["text"]) for e in rig.engine.chat_log.page()] ==
          [("heartbeat", "Thinking of you"), ("reminder", "Thinking of you")])


async def no_reply(rig):
    rig.llm.script = lambda m: (None, [])
    await rig.engine.handle_message("anyone there?", source="app")
    events = rig.engine.chat_log.page()
    check("an unanswered message is still in the chat log", len(events) == 1 and events[0]["origin"] == "app")


def slow_script(rig):
    def script(messages):
        text = messages[-1]["content"]
        time.sleep(0.08)
        if text == "<heartbeat>":
            return '{"action": "notify", "message": "beat"}', []
        if text == "<task>":
            return '{"action": "notify", "message": "tea time"}', []
        rig.skills.skills["tts"].pending_voices.append((Path(f"{text}.ogg"), f"voice {text}"))
        return f"re {text}", []
    rig.llm.script = script


async def overlap(rig):
    slow_script(rig)
    jobs = [asyncio.create_task(rig.engine.handle_message("one"))]
    await asyncio.sleep(0.02)
    jobs.append(asyncio.create_task(rig.engine.handle_message("two")))
    jobs.append(asyncio.create_task(rig.engine.run_heartbeat_tick()))
    jobs.append(asyncio.create_task(rig.engine._check_due_tasks()))
    jobs.append(asyncio.create_task(rig.engine.handle_message("three")))
    await asyncio.gather(*jobs)
    text = "\n".join(c for _, c in rig.rows())
    check("no two turns ran at once", not rig.llm.overlapped)
    check("no message was lost", all(f"] {n}" in text for n in ("one", "two", "three")))
    check("no reply was lost", all(f"re {n}" in text for n in ("one", "two", "three")))
    check("heartbeat and reminder were kept", "beat" in text and "tea time" in text)
    roles = [r for r, c in rig.rows() if "[Heartbeat]" not in c and "[Scheduled" not in c]
    check("messages and replies alternate", roles == ["user", "assistant"] * 3)


async def skill_output(rig):
    slow_script(rig)
    first = asyncio.create_task(rig.say("one"))
    await asyncio.sleep(0.02)
    beat = asyncio.create_task(rig.engine.run_heartbeat_tick())
    await asyncio.gather(first, beat)
    check("a waiting heartbeat can't take a reply's voice note",
          rig.sent.index(("voice", "one.ogg")) < rig.sent.index(("proactive", "beat")))


async def failure(rig):
    def broken(messages):
        raise RuntimeError("model fell over")
    rig.llm.script = broken
    try:
        await rig.engine.handle_message("one")
    except RuntimeError:
        pass
    rig.llm.script = lambda m: ("fine", [])
    reply = (await asyncio.wait_for(rig.engine.handle_message("two"), 5))[0]
    check("a crashed turn doesn't block the next one", reply == "fine")


if __name__ == "__main__":
    scenario("a Telegram reply", telegram_reply)
    scenario("proactive messages", proactive)
    scenario("no reply from the model", no_reply)
    scenario("messages, heartbeat and reminder at once", overlap)
    scenario("voice notes stay with their reply", skill_output)
    scenario("a turn that crashes", failure)

    print("\nAll passed." if not failures else f"\n{failures} failed.")
    sys.exit(1 if failures else 0)
