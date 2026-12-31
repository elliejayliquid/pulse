"""The Pulse app: a chat page in the browser, and the API behind it.

Everything the page shows comes from the chat log (core/chat_log.py), so
Telegram messages, heartbeats and reminders are in it too. The server listens
on this computer only unless channels.app.host says otherwise, and every /api
call needs the token from app_link.txt in the persona's data folder.

GET  /api/info                      who this is, and the slash commands
GET  /api/events?before=&limit=     a page of older events
GET  /api/stream?after=             missed events, then live ones (a JSON object per line)
GET  /api/media/{name}              a picture, voice note or draft
GET  /api/status                    heartbeat and connection state
POST /api/messages                  {text, image?, client_id}
POST /api/commands                  {text: "/quiet"}
POST /api/settings                  {quiet?, away_mode?}
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hmac
import json
import logging
import os
import re
import secrets
import socket
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from channels.base import Channel
from core import commands
from core.engine import AWAY_MODES

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "app" / "dist"
MAX_BODY = 12 * 1024 * 1024
KEEPALIVE_SECONDS = 20

_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp",
          ".gif": "image/gif", ".ogg": "audio/ogg"}
_DATA_URI = re.compile(r"^data:image/(png|jpeg|webp|gif);base64,")
_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; media-src blob:; "
        "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

# name, argument hint, description
COMMANDS = (
    ("status", "", "Pulse status, heartbeats and reminders"),
    ("heartbeat", "once | taper | always | default", "Run one now, or set how heartbeats behave while you're away"),
    ("quiet", "", "Turn quiet mode on or off"),
    ("remind", "what in 2 hours", "Set a quick reminder"),
    ("tasks", "", "Show the task list"),
    ("tasks_clear", "", "Remove completed tasks"),
    ("garden", "", "Show the garden"),
    ("retry", "", "Send your last message again"),
    ("timeout", "clear", "Check or clear a timeout"),
    ("ping", "", "Is Pulse alive?"),
)


class MediaStore:
    """Copies of what the app shows: skills delete or overwrite the originals."""

    def __init__(self, folder: Path):
        self.folder = folder

    def keep(self, source) -> str | None:
        """Keep a file, (bytes, extension) or image data URI. Returns its name."""
        try:
            if isinstance(source, Path):
                data, ext = source.read_bytes(), source.suffix.lower()
            elif isinstance(source, tuple):
                data, ext = source
            else:
                match = _DATA_URI.match(source)
                if not match:
                    return None
                data = base64.b64decode(source[match.end():], validate=True)
                ext = "." + match.group(1).replace("jpeg", "jpg")
            name = secrets.token_hex(16) + ext.replace(".jpeg", ".jpg")
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / name).write_bytes(data)
            return name
        except (OSError, binascii.Error) as e:
            logger.warning(f"Couldn't keep a file for the app: {e}")
            return None

    def path(self, name: str) -> Path | None:
        if not re.fullmatch(r"[0-9a-f]{32}\.[a-z0-9]{1,5}", name):
            return None
        path = self.folder / name
        return path if path.is_file() else None


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):
        yield  # Ctrl+C belongs to Pulse


class AppChannel(Channel):
    def __init__(self, config: dict):
        cfg = config.get("channels", {}).get("app", {}) or {}
        self.host = cfg.get("host") or "127.0.0.1"
        self.port = int(cfg.get("port", 8787))
        self._config = config
        self._data = Path(config.get("paths", {}).get("database") or "data/pulse.db").parent
        self.media = MediaStore(self._data / "app_media")
        self.token = ""
        self._engine = None
        self._server = None
        self._serving = None
        self._listeners: set[asyncio.Queue] = set()
        self._turns: set[asyncio.Task] = set()

    # ── Channel interface ────────────────────────────────────

    async def send(self, message: str, **kwargs):
        """Nothing to do: the app shows whatever reaches the chat log."""

    def set_engine(self, engine):
        self._engine = engine
        engine.media_store = self.media
        loop = asyncio.get_running_loop()
        engine.chat_log.on_add = lambda event: loop.call_soon_threadsafe(self._tell, {"event": event})

    async def initialize(self):
        self.token = self._load_token()
        # Bound here because uvicorn exits the whole process if the port is taken
        sock = socket.socket(socket.AF_INET6 if ":" in self.host else socket.AF_INET)
        try:
            if os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
        except OSError as e:
            sock.close()
            raise RuntimeError(
                f"port {self.port} on {self.host} isn't free ({e}). If another companion uses it, "
                "give this one its own channels.app.port") from e
        self.port = sock.getsockname()[1]
        link = self._data / "app_link.txt"
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else f"[{self.host}]" if ":" in self.host else self.host
        self._write_private(link, f"http://{host}:{self.port}/#token={self.token}\n")
        self._server = _Server(uvicorn.Config(
            self._routes(), log_level="warning", access_log=False, lifespan="off",
            timeout_graceful_shutdown=3))
        self._serving = asyncio.create_task(self._server.serve(sockets=[sock]))
        logger.info(f"Pulse app is ready. Your private link is in {link}")
        if self.host not in ("127.0.0.1", "localhost", "::1"):
            logger.warning(f"Pulse app listens on {self.host}, so other devices can reach it unencrypted.")

    async def shutdown(self):
        for queue in list(self._listeners):
            self._drop(queue)
        if self._server:
            self._server.should_exit = True
            await self._serving

    # ── Access ───────────────────────────────────────────────

    def _load_token(self) -> str:
        path = self._data / "app_token.txt"
        token = path.read_text(encoding="utf-8").strip() if path.exists() else ""
        if len(token) < 32:
            token = secrets.token_urlsafe(32)
            self._write_private(path, token)
        return token

    @staticmethod
    def _write_private(path: Path, text: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _api(self, handler):
        """Check the token, then run a handler that returns plain data or a Response."""
        async def endpoint(request: Request) -> Response:
            given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(given.encode(), self.token.encode()):
                return JSONResponse({"error": "This link isn't valid any more."}, 401)
            try:
                result = await handler(request)
            except ValueError as e:
                return JSONResponse({"error": str(e)}, 400)
            response = result if isinstance(result, Response) else JSONResponse(result)
            response.headers.setdefault("Cache-Control", "no-store")
            response.headers["X-Content-Type-Options"] = "nosniff"
            return response
        return endpoint

    def _routes(self) -> Starlette:
        def api(path, handler, method="GET"):
            return Route(f"/api/{path}", self._api(handler), methods=[method])
        return Starlette(routes=[
            api("info", self._info), api("events", self._events), api("stream", self._stream),
            api("media/{name}", self._media), api("status", self._status),
            api("messages", self._message, "POST"), api("commands", self._command, "POST"),
            api("settings", self._settings, "POST"),
            Route("/{path:path}", self._page),
        ])

    async def _page(self, request: Request) -> Response:
        """The built page. Holds no secrets, so it needs no token."""
        name = request.path_params["path"] or "index.html"
        if name.startswith("api/"):
            return JSONResponse({"error": "No such address."}, 404)
        path = (WEB_DIR / name).resolve()
        if path.is_relative_to(WEB_DIR) and path.is_file():
            headers = dict(_SECURITY_HEADERS)
            headers["Cache-Control"] = "max-age=31536000, immutable" if name.startswith("assets/") else "no-cache"
            return FileResponse(path, headers=headers)
        if name == "index.html":
            return HTMLResponse(
                "<!DOCTYPE html><title>Pulse</title><p>The chat page hasn't been built yet. In Pulse's "
                "<code>app</code> folder, run <code>npm install</code> and then <code>npm run build</code>, "
                "and reload.", 503)
        return Response("Not found", 404)

    # ── Reading ──────────────────────────────────────────────

    async def _info(self, request):
        context = self._engine.context
        avatar = None
        folder = self._config.get("_persona_dir")
        for name in ("avatar.png", "avatar.jpg", "avatar.jpeg") if folder else ():
            path = Path(folder) / name
            if path.is_file():
                kind = _TYPES[path.suffix.replace(".jpeg", ".jpg")]
                avatar = f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"
                break
        return {
            "companion": {"id": self._config.get("_persona_name") or "pulse", "name": context.ai_name,
                          "accent": self._config.get("accent"), "avatar": avatar},
            "user_name": context.user_name,
            "commands": [{"name": n, "args": a, "about": d} for n, a, d in COMMANDS],
        }

    async def _events(self, request):
        before = self._number(request, "before")
        limit = min(max(self._number(request, "limit") or 50, 1), 200)
        # One extra tells whether there is more to scroll to
        events = self._engine.chat_log.page(before=before, limit=limit + 1)
        return {"events": events[-limit:], "more": len(events) > limit}

    @staticmethod
    def _number(request, name: str) -> int | None:
        value = request.query_params.get(name)
        if value in (None, ""):
            return None
        if not re.fullmatch(r"\d{1,15}", value):
            raise ValueError(f"{name} must be a number")
        return int(value)

    async def _media(self, request):
        path = self.media.path(request.path_params["name"])
        if not path:
            return JSONResponse({"error": "That file isn't here any more."}, 404)
        # Anything but pictures and sound is only ever downloaded, never opened as a page
        kind = _TYPES.get(path.suffix, "application/octet-stream")
        return FileResponse(path, media_type=kind, headers={"Cache-Control": "private, max-age=31536000, immutable"})

    async def _status(self, request):
        return self._status_now()

    def _status_now(self) -> dict:
        engine = self._engine
        raw = engine._runtime_status_payload()
        return {**{key: raw[key] for key in (
                    "llm_available", "next_heartbeat_in", "away_mode", "telegram_connected", "scheduled_tasks")},
                "quiet": bool(engine._manual_quiet),
                "heartbeat": commands.heartbeat_line(engine),
                "heartbeat_running": engine._heartbeat_in_progress}

    async def _stream(self, request):
        after = self._number(request, "after")
        return StreamingResponse(self._lines(after), media_type="application/x-ndjson",
                                 headers={"X-Accel-Buffering": "no"})

    async def _lines(self, after: int | None):
        queue = asyncio.Queue(maxsize=500)
        self._listeners.add(queue)
        try:
            last = after or 0
            if after is not None:
                while missed := self._engine.chat_log.since(last):
                    for event in missed:
                        yield self._line({"event": event})
                    last = missed[-1]["id"]
            yield self._line({"typing": bool(self._turns), "status": self._status_now()})
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), KEEPALIVE_SECONDS)
                except asyncio.TimeoutError:
                    item = {"status": self._status_now()}
                if item is None:
                    return
                if "event" in item and item["event"]["id"] <= last:
                    continue  # already sent while catching up
                yield self._line(item)
        finally:
            self._listeners.discard(queue)

    @staticmethod
    def _line(item: dict) -> str:
        return json.dumps(item, ensure_ascii=False) + "\n"

    def _tell(self, item: dict):
        for queue in list(self._listeners):
            try:
                queue.put_nowait(item)
            except asyncio.QueueFull:
                self._drop(queue)  # too far behind: it reconnects and catches up

    def _drop(self, queue: asyncio.Queue):
        self._listeners.discard(queue)
        while not queue.empty():
            queue.get_nowait()
        queue.put_nowait(None)

    # ── Writing ──────────────────────────────────────────────

    @staticmethod
    async def _body(request) -> dict:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_BODY:
                raise ValueError("That's too large to send.")
        try:
            body = json.loads(bytes(data))
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object.")
        return body

    async def _message(self, request):
        """Accept a message. The reply arrives through the stream."""
        body = await self._body(request)
        text, image, client_id = (body.get(k) for k in ("text", "image", "client_id"))
        text = text.strip() if isinstance(text, str) else ""
        if image is not None and not (isinstance(image, str) and _DATA_URI.match(image)):
            raise ValueError("That picture type isn't supported.")
        if not text and not image:
            raise ValueError("There's no message to send.")
        if not isinstance(client_id, str) or not re.fullmatch(r"[\w-]{8,64}", client_id):
            raise ValueError("client_id is missing.")
        log = self._engine.chat_log
        known = log.by_client_id(client_id)
        if known:  # sent again after a dropped connection
            return {"event": known}
        return self._accept(text or "What do you see in this image?", text, image, client_id)

    def _accept(self, text: str, shown: str, image: str | None, client_id: str | None):
        event_id = self._engine.log_incoming(shown, "app", image, client_id)
        if event_id is None:
            return JSONResponse({"error": "Pulse couldn't save that message."}, 503)
        task = asyncio.create_task(self._reply(text, image))
        self._turns.add(task)
        self._tell({"typing": True})
        task.add_done_callback(self._turn_done)
        return JSONResponse({"event": self._engine.chat_log.get(event_id)}, 202)

    def _turn_done(self, task):
        self._turns.discard(task)
        self._tell({"typing": bool(self._turns), "status": self._status_now()})

    async def _reply(self, text: str, image: str | None):
        engine = self._engine
        try:
            async with engine.turn():
                before = engine.chat_log.page(limit=1)[-1]["id"]
                await engine.handle_message(text, source="app", image_url=image, logged=True)
                answered = any(e["author"] != "user" for e in engine.chat_log.since(before))
                await engine._flush_pending_skill_output(deliver=False)
            if answered:
                return
            notice = commands.llm_failure_text(engine, "I'm having trouble thinking right now")
        except Exception as e:
            logger.error(f"App message crashed: {e}", exc_info=True)
            notice = f"(Something went wrong: {e})"
        engine._log_event("system", "app", [{"type": "text", "text": notice}])

    async def _command(self, request):
        """Run a slash command. Returns what to show, which isn't kept in the chat."""
        body = await self._body(request)
        match = re.fullmatch(r"/(\w+)(?:\s+(.*))?", str(body.get("text", "")).strip(), re.S)
        name, arg = (match.group(1).lower(), (match.group(2) or "").strip()) if match else ("", "")
        engine = self._engine
        if name not in {c[0] for c in COMMANDS}:
            raise ValueError(f"I don't know /{name}. Type / to see the commands.")
        if name == "garden":
            picture, caption, grid = await commands.garden(engine)
            media = self.media.keep(Path(picture)) if picture else None
            if media:
                return {"text": caption, "media": media}
            return {"text": f"{caption}\n\n{grid}" if grid else caption}
        if name == "retry":
            return self._retry()
        if name == "heartbeat":
            text = commands.heartbeat_setting(engine, arg.split()[0] if arg else "")
            if text is None:
                text = await commands.heartbeat_now(engine)
        elif name == "remind":
            text = commands.remind(engine, arg, created_by="user-app")
        elif name == "timeout":
            text = commands.timeout(engine, arg)
        else:
            text = getattr(commands, name)(engine)
        self._tell({"status": self._status_now()})
        return {"text": text}

    def _retry(self):
        last = self._engine.chat_log.last_from_user()
        parts = last["parts"] if last else []
        text = next((p["text"] for p in parts if p["type"] == "text"), "")
        if not text:
            return {"text": "There's no text message to send again."}
        if self._turns:
            return {"text": "Still working on your last message."}
        accepted = self._accept(text, text, None, None)
        return accepted if accepted.status_code >= 400 else {"text": None}

    async def _settings(self, request):
        body = await self._body(request)
        if "away_mode" in body and body["away_mode"] not in AWAY_MODES:
            raise ValueError("Unknown away mode.")
        if "quiet" in body:
            if not isinstance(body["quiet"], bool):
                raise ValueError("quiet must be true or false")
            self._engine.set_manual_quiet(body["quiet"])
        if "away_mode" in body:
            self._engine.set_away_mode(body["away_mode"])
        status = self._status_now()
        self._tell({"status": status})
        return status
