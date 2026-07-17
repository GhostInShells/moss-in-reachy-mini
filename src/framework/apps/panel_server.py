"""App 自带面板范式的公共设施 —— 静态页 + /health 探活 + SSE 快照推送。

「app 自己起 HTTP 服务提供面板页,home 用 panel pane iframe 内嵌」是既定范式
(agenda/email/genimg 共用):
  GET /        面板页(逐请求读 html 文件,改页面刷新即生效,无需重启 app)
  GET /health  CORS 探活(reflex 侧 orb.js tickPanel 靠它切换离线降级卡)
  GET /events  SSE 全量快照流(轮询 snapshot 比对,变更才推;keep-alive 保活)

bind 失败降级为无面板、不抛异常——app 的 channel 不该被面板拖死,
reflex 侧探活失败自然显示「面板离线」卡兜底。
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Callable

from aiohttp import web

__all__ = ["PanelServer"]


class PanelServer:
    """一个 app 面板 HTTP server。

    :param name: 日志前缀用的 app 短名(如 "genimg")
    :param port: 监听端口(端口纪律见各 app APP.md:20880~ 起已占用段)
    :param html: 面板页文件路径
    :param snapshot: 全量状态快照纯函数,() -> dict;SSE 按 poll 间隔轮询比对,
        变更才推送。快照内容外的走字(耗时/倒计时)由页面自算,不靠推送频率。
    :param host: 默认只绑本机;需 LAN 可达(如扫码配置页)才放开
    :param poll: SSE 轮询比对间隔(秒)
    :param keepalive: SSE 无变更时的保活注释间隔(秒)

    有额外路由的 app(如 email 的 /setup)在 start() 前往 .app 上继续挂。
    """

    def __init__(
        self,
        *,
        name: str,
        port: int,
        html: Path,
        snapshot: Callable[[], dict],
        host: str = "127.0.0.1",
        poll: float = 1.0,
        keepalive: float = 25.0,
    ) -> None:
        self._name = name
        self._host = host
        self._port = port
        self._html = html
        self._snapshot = snapshot
        self._poll = poll
        self._keepalive = keepalive
        self._app = web.Application()
        self._app.router.add_get("/", self._handle_index)
        self._app.router.add_get("/health", self._handle_health)
        self._app.router.add_get("/events", self._handle_events)
        self._runner = web.AppRunner(self._app)

    @property
    def app(self) -> web.Application:
        return self._app

    async def start(self) -> None:
        await self._runner.setup()
        try:
            site = web.TCPSite(self._runner, self._host, self._port)
            await site.start()
            print(f"[{self._name}] panel at http://{self._host}:{self._port}/", file=sys.stderr)
        except OSError as e:
            print(
                f"[{self._name}] panel bind failed {self._host}:{self._port}: {e}",
                file=sys.stderr,
            )

    async def cleanup(self) -> None:
        await self._runner.cleanup()

    # ── handlers ─────────────────────────────────────────────────────

    async def _handle_index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(self._html)

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {"status": "ok"}, headers={"Access-Control-Allow-Origin": "*"}
        )

    async def _handle_events(self, request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*",
        })
        await resp.prepare(request)
        await resp.write(b"retry: 3000\n\n")
        sent: str | None = None
        idle = 0.0
        try:
            while True:
                snap = self._snapshot()
                # server_time 一类恒变字段不参与比对:约定放顶层,比对只看其余键
                key = json.dumps(
                    {k: v for k, v in snap.items() if k != "server_time"},
                    sort_keys=True, ensure_ascii=False, default=str,
                )
                if key != sent:
                    sent = key
                    payload = json.dumps(snap, ensure_ascii=False)
                    await resp.write(f"event: state\ndata: {payload}\n\n".encode())
                    idle = 0.0
                else:
                    idle += self._poll
                    if idle >= self._keepalive:
                        await resp.write(b": keep-alive\n\n")
                        idle = 0.0
                await asyncio.sleep(self._poll)
        except ConnectionError:
            return resp
