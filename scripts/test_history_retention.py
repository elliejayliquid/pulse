"""Offline checks that a failed summary or archive never loses messages.

No model calls: _summarize_conversation is faked, the database is temporary.
Run: python scripts/test_history_retention.py
"""

import asyncio
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.context as context_module  # noqa: E402
from core.db import PulseDatabase  # noqa: E402
from core.engine import PulseEngine  # noqa: E402

failures = 0
BUDGET_TOKENS = 1000  # 4000 chars; compression starts at 3400

ContextClass = next(v for v in vars(context_module).values()
                    if isinstance(v, type) and "save_conversation" in vars(v))


def check(label, cond):
    global failures
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        failures += 1


class FakeLLM:
    last_reasoning = ""
    last_error = ""

    def is_available(self):
        return True

    def chat(self, messages):
        return SimpleNamespace(raw=self.reply)


def make_engine(tmp, stored, size, summary):
    """An engine whose active session already holds `stored` messages."""
    ctx = ContextClass.__new__(ContextClass)
    ctx._db = PulseDatabase(Path(tmp) / "test.db")
    ctx._active_session_id = None
    ctx.paths = {}
    ctx.budget = {"conversation": BUDGET_TOKENS}
    ctx.save_to_memory = lambda s: True
    ctx.build_conversation_prompt = lambda *a, **k: [{"role": "user", "content": "x"}]
    ctx.save_conversation([
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"old{i}:".ljust(size, ".")}
        for i in range(stored)
    ])
    e = PulseEngine.__new__(PulseEngine)
    e.context, e.db, e.llm, e.config = ctx, ctx._db, FakeLLM(), {}
    e.skill_registry, e.tools_enabled = None, False
    e._roll_heartbeat_interval = lambda: 1800
    e._human_is_back = e._mark_activity = lambda: None
    e._check_timeout_state = lambda: None
    e._link_note = lambda *a: ""
    e.summary = summary
    e.tries = 0

    async def fake_summary(history):
        e.tries += 1
        return e.summary

    e._summarize_conversation = fake_summary
    return e


def say(e, n):
    e.llm.reply = f"reply{n}"
    return asyncio.run(e.handle_message(f"msg{n}", channel_message_id=100 + n))


def contents(e):
    return [r[0] for r in e.db.conn.execute("SELECT content FROM messages ORDER BY id")]


def count(e, text):
    return sum(text in c for c in contents(e))


def sessions(e):
    return e.db.conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]


def tagged(e, n):
    row = e.db.conn.execute("SELECT content FROM messages WHERE channel_message_id = ?", (100 + n,)).fetchone()
    return bool(row) and f"msg{n}" in row[0]


def scenario(title, stored, size, summary, body):
    print(title)
    with tempfile.TemporaryDirectory() as tmp:
        e = make_engine(tmp, stored, size, summary)
        try:
            body(e, stored)
        finally:
            e.db.close()


def all_old_kept(e, stored):
    return all(count(e, f"old{i}:") >= 1 for i in range(stored))


def failed_long(e, stored):
    say(e, 1)
    check("every older message is still stored", all_old_kept(e, stored))
    check("the new exchange is stored once", count(e, "msg1") == 1 and count(e, "reply1") == 1)
    check("nothing was duplicated", len(contents(e)) == stored + 2)
    check("the Telegram id is on the right message", tagged(e, 1))
    say(e, 2)
    check("the next message tries again", e.tries == 2)
    e.summary = "A summary."
    say(e, 3)
    check("a later success closes the session", sessions(e) == 2)
    check("and still keeps everything", all_old_kept(e, stored) and all(count(e, f"msg{n}") for n in (1, 2, 3)))


def failed_short(e, stored):
    say(e, 1)
    check("the new exchange is stored", count(e, "msg1") == 1 and count(e, "reply1") == 1)


def failed_far_over(e, stored):
    say(e, 1)
    check("moves to a new session", sessions(e) == 2)
    check("every older message is still stored", all_old_kept(e, stored))
    check("live history is short again", len(e.context._load_conversation()) == 10)
    check("the Telegram id is on the right message", tagged(e, 1))


def success(e, stored):
    say(e, 1)
    live = e.context._load_conversation()
    check("every older message is still stored", all_old_kept(e, stored))
    check("live history is summary, reply and tail", len(live) == 6 and live[0]["content"].startswith("[Context]"))
    check("the Telegram id is on the right message", tagged(e, 1))


def archive_error(e, stored):
    def broken(*a, **k):
        raise RuntimeError("disk trouble")
    e.context.archive_conversation = broken
    say(e, 1)
    check("nothing is lost", all_old_kept(e, stored) and count(e, "msg1") == 1 and count(e, "reply1") == 1)


def direct_trim(e, stored):
    e.context.save_conversation(e.context._load_conversation()[-3:])
    check("a shorter history never deletes rows", all_old_kept(e, stored))
    check("and becomes the live conversation", len(e.context._load_conversation()) == 3)


scenario("summary fails, long session", 40, 100, None, failed_long)
for n in (9, 10):
    scenario(f"summary fails, {n} long messages", n, 400, None, failed_short)
scenario("summary keeps failing, far over budget", 40, 250, None, failed_far_over)
scenario("summary works", 40, 100, "A summary.", success)
scenario("summary works, archive fails", 40, 100, "A summary.", archive_error)
scenario("save_conversation with a shorter history", 12, 50, None, direct_trim)

print("\nAll passed." if not failures else f"\n{failures} failed.")
sys.exit(1 if failures else 0)
