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
        # 8088 跨源,前端 iframe 无法可靠探测;后端直接探 /present:拿到 JSON 即就绪,
        # 并把「当前画面里有谁」(present)+ 陌生人数(strangers)一并透传给名册。
        try:
            timeout = aiohttp.ClientTimeout(total=1.0)
            async with aiohttp.ClientSession(timeout=timeout) as sess:
                async with sess.get(_VISION_URL + "present") as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return web.json_response(
                            {
                                "ready": True,
                                "present": data.get("present", []),
                                "strangers": data.get("strangers", 0),
                            }
                        )
        except Exception:
            pass
        return web.json_response({"ready": False, "present": [], "strangers": 0})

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
        result = enroll.start(body.get("name", ""))
        # 录音真正开始才占住 attention,挡住 ASR(别让大脑响应提示句)。
        if result.get("ok"):
            enroll.occupy()
        return web.json_response(result)

    async def enroll_stop(_req: web.Request) -> web.StreamResponse:
        # 不解除占用:整场弹层持有一个 incomplete 锁,只在关闭(/done)时 complete 一次。
        # 每段 stop 若发 complete 会让大脑空想一帧,所以这里绝不碰占位。
        # embed/enroll 会阻塞(torch),丢到线程池别卡事件循环。
        result = await asyncio.to_thread(enroll.stop)
        return web.json_response(result)

    async def enroll_done(_req: web.Request) -> web.StreamResponse:
        # 弹层关闭:兜底解除悬空占用 + 就「录入完成」让大脑想一下。
        enroll.notify_done()
        return web.json_response({"ok": True})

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
            web.post("/api/enroll/done", enroll_done),
            web.get("/ws/audio", ws_audio),
            web.get("/media/{pid}/{sub}/{name}", media),
            web.static("/static", web_dir),
        ]
    )
    return app
