"""Offline checks for the Telegram command table, /help and the "/" menu.

No network: the channel is built without __init__.
Run: python scripts/test_telegram_commands.py
"""

import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from telegram import BotCommand  # noqa: E402

from channels.telegram import COMMANDS, TelegramChannel  # noqa: E402

failures = 0


def check(label, cond):
    global failures
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        failures += 1


names = [c[0] for c in COMMANDS]
check("command names are unique", len(names) == len(set(names)))
check("every handler method exists", all(callable(getattr(TelegramChannel, m, None)) for _, m, _, _ in COMMANDS))
# Telegram's rules for set_my_commands: 1-32 chars of a-z, 0-9, _; description 1-256 chars
check("names are valid bot commands", all(re.fullmatch(r"[a-z0-9_]{1,32}", n) for n in names))
check("menu texts fit Telegram's limit", all(1 <= len(menu) <= 256 for _, _, menu, _ in COMMANDS))
check("BotCommand list builds", len([BotCommand(c, d) for c, _, d, _ in COMMANDS]) == len(COMMANDS))
check("help, quiet and heartbeat are listed", {"help", "quiet", "heartbeat"} <= set(names))

text = TelegramChannel._help_text()
check("/help lists every command", all(f"/{n} —" in text for n in names))
check("/help shows the heartbeat sub-commands", "/heartbeat default" in text and "/heartbeat once" in text)


class FakeMessage:
    def __init__(self):
        self.replies = []

    async def reply_text(self, text, **kw):
        self.replies.append(text)


ch = TelegramChannel.__new__(TelegramChannel)
msg = FakeMessage()
asyncio.run(ch._cmd_help(SimpleNamespace(message=msg), SimpleNamespace(args=[])))
check("/help replies with the listing", msg.replies == [text])

print("command_menu switch")


class FakeBot:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    async def set_my_commands(self, commands):
        if self.fail:
            raise RuntimeError("network down")
        self.calls.append(("set", [c.command for c in commands]))

    async def delete_my_commands(self):
        self.calls.append(("delete",))


def menu_channel(cfg, fail=False):
    ch = TelegramChannel({"channels": {"telegram": cfg}, "paths": {"persona": "missing.json"}})
    ch.app = SimpleNamespace(bot=FakeBot(fail=fail))
    asyncio.run(ch._sync_command_menu())
    return ch.app.bot.calls


check("default fills the menu", menu_channel({}) == [("set", names)])
check("command_menu: true fills the menu", menu_channel({"command_menu": True}) == [("set", names)])
check("command_menu: false clears it", menu_channel({"command_menu": False}) == [("delete",)])
try:
    menu_channel({}, fail=True)
    check("a menu failure doesn't raise", True)
except Exception:
    check("a menu failure doesn't raise", False)

print()
print("ALL PASSED" if not failures else f"{failures} FAILED")
sys.exit(1 if failures else 0)
