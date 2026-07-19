"""macOS VPIO 源 — 系统级回声消除拾音(议题5 定稿,design/capture-vpio.md)。

MacBook 内置麦会录进自己扬声器放的声音(机器人听见自己说话)。macOS 自带
"会议模式"消回声(AVAudioEngine VPIO),但只有苹果 API 能开 → 约百行 Swift
小工具(vpio_tool/main.swift)开 voice-processing 输入,把干净 PCM 吐到 stdout。

通信协议(定稿):stdout 单向管道,不用 Unix socket(管道生命周期天然绑定
父进程,无 socket 路径管理);首行 JSON 自报格式(rate/channels/dtype ——
VPIO 输出格式由系统决定,不是我们指定),之后裸 PCM;读到 EOF = 工具崩溃
→ 带退避重启子进程。

工具二进制解析:从 main.swift 用 swiftc 编译,缓存于 ~/.cache/moss-hearing/,
源文件更新自动重编。显式 tool_cmd 参数仅供测试注入假工具,无部署级覆盖。

落地验证项(议题5 结论③,真机做):VPIO 附带降噪/AGC,对 ECAPA 声纹的
影响未知;劣化则评估声纹走原始流的双流方案。
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import time
from pathlib import Path

import numpy as np

from ghoshell_moss.contracts.audio import AudioChunk
from ghoshell_moss.host.speech.capture.miniaudio_capture import _compute_frame_meta  # wheel 私有依赖,FEATURE 有记账
from ghoshell_moss.topics.audio import AudioRuntimeTopic

from framework.audio import RoleAudioTransport
from framework.hearing.contracts.audio import PcmFormat, pack_chunk_v2
from framework.hearing.capture.source import AudioSource

__all__ = ["VpioSource", "ensure_vpio_tool"]

_TOOL_SOURCE = Path(__file__).parent / "vpio_tool" / "main.swift"
_TOOL_CACHE = Path.home() / ".cache" / "moss-hearing" / "vpio_tool"


def ensure_vpio_tool(logger: logging.Logger) -> list[str]:
    """解析 VPIO 工具启动命令;必要时从 main.swift 编译(mtime 缓存)。"""
    if _TOOL_CACHE.exists() and _TOOL_CACHE.stat().st_mtime >= _TOOL_SOURCE.stat().st_mtime:
        return [str(_TOOL_CACHE)]
    _TOOL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    logger.info("[vpio] compiling %s → %s", _TOOL_SOURCE, _TOOL_CACHE)
    proc = subprocess.run(
        ["swiftc", "-O", str(_TOOL_SOURCE), "-o", str(_TOOL_CACHE)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"vpio_tool 编译失败(需要 Xcode Command Line Tools: xcode-select --install):\n{proc.stderr}"
        )
    return [str(_TOOL_CACHE)]


class VpioSource(AudioSource):
    """VPIO Swift 子进程封装:管道读 PCM → v2 自描述打包 → transport 发布。"""

    def __init__(
        self,
        *,
        tool_cmd: list[str] | None = None,
        frame_ms: int = 50,
        restart_backoff: float = 0.5,
        max_backoff: float = 30.0,
    ):
        self._tool_cmd = tool_cmd
        self._frame_ms = frame_ms
        self._initial_backoff = restart_backoff
        self._max_backoff = max_backoff
        self._transport: RoleAudioTransport | None = None
        self._logger: logging.Logger = logging.getLogger("moss.hearing.vpio")
        self._format: PcmFormat | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task | None = None
        self._closing = False
        self._seq = 0

    async def start(self, transport: RoleAudioTransport) -> None:
        if self._task is not None:
            return
        self._transport = transport
        self._logger = transport.logger
        if not transport.acquire_lock():
            self._logger.warning("[vpio] capture lock held by another process, skipping start")
            return
        cmd = self._tool_cmd or ensure_vpio_tool(self._logger)
        self._closing = False
        self._task = asyncio.create_task(self._run(cmd), name="vpio-capture")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._closing = True
        task, self._task = self._task, None
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await self._kill_proc()
        assert self._transport is not None
        self._transport.pub_topic(AudioRuntimeTopic(running=False, last_heartbeat=time.time()))
        self._transport.release_lock()
        self._logger.info("[vpio] stopped")

    def format(self) -> PcmFormat | None:
        return self._format

    def device_explain(self) -> str:
        if self._format is None:
            return "macOS VPIO (not started)"
        return f"macOS VPIO (AEC), {self._format.rate}Hz, {self._format.channels}ch, {self._format.dtype}"

    # -- internals --

    async def _run(self, cmd: list[str]) -> None:
        backoff = self._initial_backoff
        while not self._closing:
            started_at = time.monotonic()
            try:
                await self._run_once(cmd)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception("[vpio] capture loop error")
            finally:
                await self._kill_proc()
            if self._closing:
                return
            # 工具跑稳过一阵(非启动即崩)则重置退避。
            if time.monotonic() - started_at > 10.0:
                backoff = self._initial_backoff
            self._logger.warning("[vpio] tool exited — restarting in %.1fs", backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self._max_backoff)

    async def _run_once(self, cmd: list[str]) -> None:
        assert self._transport is not None
        self._proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=None,
        )
        assert self._proc.stdout is not None
        header = await self._proc.stdout.readline()
        if not header:
            raise RuntimeError("vpio tool exited before format header")
        fmt = PcmFormat(**json.loads(header))
        first_start = self._format is None
        self._format = fmt
        frame_samples = max(1, fmt.rate * self._frame_ms // 1000)
        frame_bytes = frame_samples * fmt.channels * 2  # s16le
        if first_start:
            self._transport.pub_topic(AudioRuntimeTopic(
                running=True,
                device_name="macos-vpio",
                device_explain=self.device_explain(),
                started_at=time.time(),
                last_heartbeat=time.time(),
            ))
        self._logger.info("[vpio] tool up: %s (frame=%dms/%dB)", self.device_explain(), self._frame_ms, frame_bytes)

        pub = self._transport.pub_pcm
        while True:
            try:
                data = await self._proc.stdout.readexactly(frame_bytes)
            except asyncio.IncompleteReadError:
                return  # EOF = 工具崩溃/退出 → 外层退避重启
            samples = np.frombuffer(data, dtype=np.int16).reshape(-1, fmt.channels)
            chunk = AudioChunk(
                seq=self._seq,
                timestamp=time.time(),
                samples=samples,
                meta=_compute_frame_meta(samples),
            )
            self._seq += 1
            pub(pack_chunk_v2(chunk, fmt))

    async def _kill_proc(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
