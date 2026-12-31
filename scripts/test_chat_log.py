"""Offline checks for core/chat_log.py: copying older messages, and paging.

Run: python scripts/test_chat_log.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core.context as context_module  # noqa: E402
from core.chat_log import ChatLog  # noqa: E402
from core.db import PulseDatabase  # noqa: E402

failures = 0
ContextClass = next(v for v in vars(context_module).values()
                    if isinstance(v, type) and "save_conversation" in vars(v))


def check(label, cond):
    global failures
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        failures += 1


def text(event):
    return event["parts"][-1]["text"]


with tempfile.TemporaryDirectory() as tmp:
    db = PulseDatabase(Path(tmp) / "test.db")
    ctx = ContextClass.__new__(ContextClass)
    ctx._db, ctx._active_session_id, ctx.paths = db, None, {}

    # Build sessions the way the engine does, through the real code
    history = []
    for i in range(20):
        history += [{"role": "user", "content": f"[Dec 30, 09:12 PM] q{i}"},
                    {"role": "assistant", "content": f"a{i}"}]
        if i in (7, 15):  # summarized: new session with a summary and a copied tail
            ctx.archive_conversation(history, summary="S")
            history = [{"role": "user", "content": "[Context] Previous conversation summary: S"},
                       {"role": "assistant", "content": "Got it, I remember. Let's continue."}] + history[-4:]
        elif i == 11:  # moved on without a summary: only the copied tail
            ctx.archive_conversation(history)
            history = history[-10:]
        ctx.save_conversation(history)
    history += [
        {"role": "assistant", "content": "🔊 aloud\n[Heartbeat] thinking of you"},
        {"role": "assistant", "content": "[Scheduled reminder] tea"},
        {"role": "assistant", "content": "I read about the [Heartbeat] feature"},
        {"role": "user", "content": "[Dec 30, 09:12 PM] look [sent an image]"},
    ]
    ids = ctx.save_conversation(history)
    db.update_message_channel_id(ids[-1], 5)
    stored = db.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]

    log = ChatLog(db, "nova")
    print("older messages")
    check("all are copied", log.backfill() == 44)
    events = log.page(limit=100)
    talk = [text(e) for e in events[:40]]
    check("once each, in order", talk == [t for i in range(20) for t in (f"q{i}", f"a{i}")])
    check("without summaries or filler", not any("[Context]" in text(e) or "Got it, I" in text(e) for e in events))
    beat, tea, plain, look = events[40:]
    check("heartbeats are recognised", beat["origin"] == "heartbeat" and text(beat) == "🔊 aloud\nthinking of you")
    check("reminders too", tea["origin"] == "reminder" and text(tea) == "tea")
    check("but not a mention of one", plain["origin"] == "history" and "[Heartbeat]" in text(plain))
    check("pictures are marked", [p["type"] for p in look["parts"]] == ["image", "text"] and text(look) == "look")
    check("the channel is known where Pulse knew it", look["origin"] == "telegram")
    check("the working history is untouched",
          db.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == stored)
    check("a second run adds nothing", log.backfill() == 0 and len(log.page(limit=100)) == 44)

    print("scrolling and catching up")
    pages, before = [], None
    while page := log.page(before=before, limit=15):
        pages = page + pages
        before = page[0]["id"]
    check("pages join up with no gaps or repeats", [e["id"] for e in pages] == [e["id"] for e in events])
    last = events[-1]["id"]
    new = log.add("companion", "app", [{"type": "text", "text": "hi"}])
    check("since() returns only what was missed", [e["id"] for e in log.since(last)] == [new])
    check("rooms stay separate", log.add("user", "app", [{"type": "text", "text": "x"}], "room") and len(log.since(last)) == 1)
    check("nothing visible, nothing stored", log.add("companion", "app", [None]) is None)
    db.close()
    check("a broken database can't break a chat", log.add("user", "app", [{"type": "text", "text": "x"}]) is None)

    print("a long history")
    import time
    db = PulseDatabase(Path(tmp) / "big.db")
    db.conn.executemany("INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
                        [(f"s{i // 200}", ("user", "assistant")[i % 2], f"m{i}") for i in range(50000)])
    db.conn.commit()
    log = ChatLog(db, "nova")
    t = time.time()
    check("50,000 messages copy in", log.backfill() == 50000)
    copied = time.time() - t
    t = time.time()
    log.page(before=25000)
    print(f"       copied in {copied:.1f}s, one page in {(time.time() - t) * 1000:.1f}ms")
    db.close()

print("\nAll passed." if not failures else f"\n{failures} failed.")
sys.exit(1 if failures else 0)
