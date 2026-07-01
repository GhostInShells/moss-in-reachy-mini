"""aiohttp 装配:静态前端 + identity REST + 音频包络/ASR WS + 声纹录入 + 视觉探测。"""

import asyncio
import json
import logging
from pathlib import Path

import aiohttp
from aiohttp import WSMsgType, web

from audio_bus import AudioBus
from enroll_service import EnrollService
from identity_store import IdentityStore
from speech_bus import SpeechStore

_logger = logging.getLogger("console.identity.server")
_WS_FPS = 30  # 包络推送帧率
_VISION_URL = "http://127.0.0.1:8088/"


def build_app(
    bus: AudioBus,
    identity: IdentityStore,
    enroll: EnrollService,
    speech: SpeechStore,
    web_dir: Path,
) -> web.Application:
    app = web.Application()

    async def index(_req: web.Request) -> web.StreamResponse:
        return web.FileResponse(web_dir / "index.html")

    async def api_identities(_req: web.Request) -> web.StreamResponse:
        return web.json_response({"people": identity.list_people()})

    async def vision_status(_req: web.Request) -> web.StreamResponse:
        # 8088 跨源,前端 iframe 无法可靠探测;后端直接探一下端口是否就绪。
        ready = False
        try:
            timeout = aiohttp.ClientTimeout(total=1.0)
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                async with sess.get(_VISION_URL) as resp:
                    ready = resp.status == 200
        except Exception:
            ready = False
        return web.json_response({"ready": ready})

    async def media(req: web.Request) -> web.StreamResponse:
        path = identity.media_path(
            req.match_info["pid"], req.match_info["sub"], req.match_info["name"]
        )
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def enroll_status(_req: web.Request) -> web.StreamResponse:
        return web.json_response(enroll.status())

    async def enroll_start(req: web.Request) -> web.StreamResponse:
        body = await req.json()
        return web.json_response(enroll.start(body.get("name", "")))

    async def enroll_stop(_req: web.Request) -> web.StreamResponse:
        # embed/enroll 会阻塞(torch),丢到线程池别卡事件循环。
        result = await asyncio.to_thread(enroll.stop)
        return web.json_response(result)

    async def ws_audio(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        interval = 1.0 / _WS_FPS
        try:
            while not ws.closed:
                payload = bus.snapshot()
                payload["speech"] = speech.recent()
                await ws.send_str(json.dumps(payload))
                await asyncio.sleep(interval)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            await ws.close()
        return ws

    app.add_routes(
        [
            web.get("/", index),
            web.get("/api/identities", api_identities),
            web.get("/api/vision/status", vision_status),
            web.get("/api/enroll/status", enroll_status),
            web.post("/api/enroll/start", enroll_start),
            web.post("/api/enroll/stop", enroll_stop),
            web.get("/ws/audio", ws_audio),
            web.get("/media/{pid}/{sub}/{name}", media),
            web.static("/static", web_dir),
        ]
    )
    return app
