"""Offline checks for the Pulse app's API (channels/app.py).

A real server on a free local port; the model and skills are fakes.
Run: python scripts/test_app_channel.py
"""

import asyncio
import base64
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import httpx  # noqa: E402

import test_channel_turns as turns  # noqa: E402
from channels.app import COMMANDS, AppChannel  # noqa: E402

check = turns.check
PNG = "data:image/png;base64," + base64.b64encode(b"\x89PNG fake").decode()


class Client:
    """What the page does: call the API and follow the stream."""

    def __init__(self, app, token=None):
        self.http = httpx.AsyncClient(base_url=f"http://127.0.0.1:{app.port}", trust_env=False, timeout=10,
                                      headers={"Authorization": f"Bearer {token or app.token}"})
        self.items = []

    async def get(self, path):
        return await self.http.get("/api/" + path)

    async def post(self, path, body):
        return await self.http.post("/api/" + path, json=body)

    async def follow(self, after=None):
        async with self.http.stream("GET", "/api/stream" + (f"?after={after}" if after is not None else "")) as r:
            async for line in r.aiter_lines():
                self.items.append(json.loads(line))

    @property
    def events(self):
        return [i["event"] for i in self.items if "event" in i]

    async def until(self, condition):
        for _ in range(300):
            if condition():
                return True
            await asyncio.sleep(0.02)
        return False


def said(event):
    return next((p["text"] for p in event["parts"] if p["type"] == "text"), None)


async def with_app(rig, tmp, body):
    e = rig.engine
    e._runtime_status_payload = lambda: dict(
        llm_available=True, next_heartbeat_in=60, away_mode=e.away_mode, telegram_connected=True, scheduled_tasks=0)
    rig.llm._available = True
    app = AppChannel({"channels": {"app": {"port": 0}}, "paths": {"database": f"{tmp}/test.db"},
                      "_persona_name": "nova", "accent": "#abcdef"})
    app.set_engine(e)
    await app.initialize()
    client = Client(app)
    try:
        await body(rig, app, client)
    finally:
        await client.http.aclose()
        started = time.time()
        await app.shutdown()
        check("it shuts down promptly", time.time() - started < 5)


def scenario(title, body):
    print(title)
    with tempfile.TemporaryDirectory() as tmp:
        rig = turns.Rig(tmp)
        try:
            asyncio.run(with_app(rig, tmp, body))
        finally:
            rig.engine.db.close()


async def access(rig, app, client):
    stranger = Client(app, token="wrong")
    for method, path in (("GET", "info"), ("GET", "events"), ("GET", "stream"), ("GET", "status"),
                         ("GET", "media/x"), ("POST", "messages"), ("POST", "commands"), ("POST", "settings")):
        r = await stranger.http.request(method, "/api/" + path)
        check(f"{path} needs the token", r.status_code == 401)
    await stranger.http.aclose()
    link = (app._data / "app_link.txt")
    check("the private link is saved", link.read_text().strip().endswith("#token=" + app.token))
    if sys.platform != "win32":
        check("only its owner can read it", link.stat().st_mode & 0o077 == 0)
    check("the token survives a restart", app._load_token() == app.token)
    info = (await client.get("info")).json()
    check("info names the companion", info["companion"]["name"] == "Nova" and info["companion"]["accent"] == "#abcdef")
    check("no path escapes", (await client.get("media/..%2F..%2Fapp_token.txt")).status_code == 404
          and (await client.http.get("/..%2f..%2fconfig.yaml")).status_code == 404)
    busy = AppChannel({"channels": {"app": {"port": app.port}}, "paths": {"database": str(app._data / "x.db")}})
    try:
        await busy.initialize()
        check("a taken port is reported", False)
    except RuntimeError as e:
        check("a taken port is reported", "channels.app.port" in str(e))


async def chatting(rig, app, client):
    notes = []
    build = rig.engine.context.build_conversation_prompt
    rig.engine.context.build_conversation_prompt = lambda *a, **k: notes.append(k.get("turn_notes")) or build(*a, **k)
    voice = app._data / "v.ogg"
    voice.write_bytes(b"OggS sound")
    paint = app._data / "p.png"
    paint.write_bytes(b"\x89PNG art")

    def script(messages):
        s = rig.skills.skills
        s["tts"].pending_voices.append((voice, "hello aloud"))
        s["paint"].pending_images.append(str(paint))
        s["web_search"].pending_sources.append({"title": "Herons", "url": "https://h.example"})
        return "Hi Sam", ["speak"]
    rig.llm.script = script
    follow = asyncio.create_task(client.follow(after=0))
    r = await client.post("messages", {"text": "hello", "client_id": "client-0001"})
    check("a message is accepted at once", r.status_code == 202 and r.json()["event"]["client_id"] == "client-0001")
    check("the reply arrives on the stream", await client.until(lambda: len(client.events) == 2))
    you, nova = client.events
    check("in order, marked as from the app", said(you) == "hello" and said(nova) == "Hi Sam"
          and you["origin"] == nova["origin"] == "app")
    check("with voice, picture, sources and tools",
          [p["type"] for p in nova["parts"]] == ["voice", "sources", "image", "text", "tools"])
    sound = await client.get("media/" + nova["parts"][0]["media"])
    check("the voice note plays", sound.content == b"OggS sound" and sound.headers["content-type"] == "audio/ogg")
    check("the picture loads", (await client.get("media/" + nova["parts"][2]["media"])).content == b"\x89PNG art")
    check("nothing went to Telegram", rig.sent == [])
    check("nothing is left for the next reply", not any(
        getattr(s, a, None) for s in rig.skills.skills.values() for a in ("pending_voices", "pending_images", "pending_sources")))
    check("the companion is told it came from the app", "Pulse app" in notes[0][0])
    typing = [i["typing"] for i in client.items if "typing" in i]
    check("typing starts and stops", await client.until(lambda: [i["typing"] for i in client.items if "typing" in i][-1:] == [False]) and True in typing)

    r = await client.post("messages", {"text": "hello", "client_id": "client-0001"})
    await asyncio.sleep(0.1)
    check("sending it twice counts once", r.status_code == 200 and len(rig.rows()) == 2)

    rig.llm.script = lambda m: ("From Telegram", [])
    await rig.say("hi from my phone")
    check("Telegram messages show up too", await client.until(
        lambda: [e["origin"] for e in client.events[-2:]] == ["telegram", "telegram"]))
    check("without the app note", not notes[-1])
    rig.llm.script = lambda m: ('{"action": "notify", "message": "Thinking of you"}', [])
    await rig.engine.run_heartbeat_tick()
    check("and heartbeats", await client.until(lambda: client.events[-1]["origin"] == "heartbeat"))
    follow.cancel()

    rig.llm.script = lambda m: ("nice", [])
    r = await client.post("messages", {"image": PNG, "client_id": "client-0002"})
    picture = r.json()["event"]["parts"]
    check("a picture alone is fine", [p["type"] for p in picture] == ["image"]
          and (await client.get("media/" + picture[0]["media"])).content == b"\x89PNG fake")
    again = Client(app)
    follow = asyncio.create_task(again.follow(after=client.events[-1]["id"]))
    check("a reconnecting page gets only what it missed", await again.until(lambda: len(again.events) == 2)
          and said(again.events[1]) == "nice")
    follow.cancel()
    await again.http.aclose()
    page = (await client.get("events?limit=3")).json()
    check("older messages come in pages", len(page["events"]) == 3 and page["more"])
    rest = (await client.get(f"events?limit=50&before={page['events'][0]['id']}")).json()
    check("down to the first one", not rest["more"] and said(rest["events"][0]) == "hello")


async def trouble(rig, app, client):
    follow = asyncio.create_task(client.follow(after=0))
    rig.llm.last_error = "boom"
    rig.llm.script = lambda m: (None, [])
    await client.post("messages", {"text": "one", "client_id": "client-0001"})
    check("no reply is explained", await client.until(lambda: len(client.events) == 2)
          and client.events[1]["author"] == "system" and "boom" in said(client.events[1]))

    def crash(m):
        raise RuntimeError("fell over")
    rig.llm.script = crash
    await client.post("messages", {"text": "two", "client_id": "client-0002"})
    check("so is a crash", await client.until(lambda: len(client.events) == 4) and "fell over" in said(client.events[3]))
    rig.llm.script = lambda m: ("better", [])
    r = await client.post("commands", {"text": "/retry"})
    check("/retry asks again", r.json() == {"text": None} and await client.until(lambda: len(client.events) == 6)
          and [said(e) for e in client.events[4:]] == ["two", "better"])
    for body in ({}, {"text": "  ", "client_id": "client-0003"}, {"text": "x"},
                 {"image": "data:image/svg+xml;base64,AAAA", "client_id": "client-0004"}):
        check(f"{str(body)[:40]} is refused", (await client.post("messages", body)).status_code == 400)
    big = await client.http.post("/api/messages", content=b"x" * (13 * 1024 * 1024))
    check("so is something huge", big.status_code == 400)
    check("and nonsense", (await client.http.post("/api/messages", content=b"[1]")).status_code == 400
          and (await client.get("events?before=abc")).status_code == 400)
    follow.cancel()


async def controls(rig, app, client):
    async def run(text):
        return (await client.post("commands", {"text": text})).json()
    check("/quiet turns it on", "Quiet mode on" in (await run("/quiet"))["text"] and rig.engine._manual_quiet)
    status = (await client.post("settings", {"quiet": False, "away_mode": "once"})).json()
    check("the controls change it too", not status["quiet"] and status["away_mode"] == "once"
          and rig.engine.away_mode == "once")
    check("only to real modes", (await client.post("settings", {"away_mode": "never"})).status_code == 400)
    rig.llm.script = lambda m: ('{"action": "silent"}', [])
    check("/heartbeat reports a quiet one", "quietly" in (await run("/heartbeat"))["text"])
    rig.engine.scheduler.add = lambda **k: {"id": "r9", **k}
    check("/remind sets a reminder", 'remind you: "tea"' in (await run("/remind tea in 2 hours"))["text"])
    rig.engine.scheduler.list_active = lambda: []
    rig.skills.skills["garden"] = None
    rig.engine._check_timeout_state = lambda: None
    for name, _args, _about in COMMANDS:
        check(f"/{name} works", (await client.post("commands", {"text": "/" + name})).status_code == 200)
    check("an unknown one is explained", "don't know /dance" in (await run("/dance"))["error"])


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    scenario("access", access)
    scenario("chatting", chatting)
    scenario("when things go wrong", trouble)
    scenario("commands and controls", controls)
    print("\nAll passed." if not turns.failures else f"\n{turns.failures} failed.")
    sys.exit(1 if turns.failures else 0)
