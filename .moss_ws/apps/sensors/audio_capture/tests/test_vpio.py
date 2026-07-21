"""VPIO 源链路测试:真子进程 + 管道协议(首行 JSON 自报格式 → 裸 PCM → EOF 重启)。

真链路口径:VpioSource 的边界有两个 —— 子进程管道与 Matrix 总线。子进程用
真 python 假工具(tool_cmd 注入, 协议与 main.swift 完全一致)真跑管道读循环;
总线侧用记录 transport 站在边界外收包。Swift 真工具与 AEC 效果属真机验收项。
"""
from __future__ import annotations

import asyncio
import logging
import struct
import sys
import time

import pytest
from ghoshell_moss.topics.audio import AudioRuntimeTopic

from sources.macos_vpio import VpioSource
from contracts.audio import PcmFormat, unpack_chunk_v2

_FAKE_TOOL = """\
import json, struct, sys, time
rate = int(sys.argv[1])
frames = int(sys.argv[2])  # -1 = 不停发
out = sys.stdout.buffer
out.write((json.dumps({"rate": rate, "channels": 1, "dtype": "s16le"}) + "\\n").encode())
out.flush()
frame = struct.pack("<h", 2000) * (rate * 50 // 1000)
n = 0
while frames < 0 or n < frames:
    out.write(frame)
    out.flush()
    n += 1
    time.sleep(0.005)
"""


class _FakeTransport:
    logger = logging.getLogger("test.vpio_source")

    def __init__(self, lock_available: bool = True):
        self.lock_available = lock_available
        self.lock_released = False
        self.packets: list[bytes] = []
        self.topics: list[AudioRuntimeTopic] = []

    def acquire_lock(self) -> bool:
        return self.lock_available

    def release_lock(self) -> None:
        self.lock_released = True

    def pub_pcm(self, data: bytes) -> None:
        self.packets.append(data)

    def pub_topic(self, topic) -> None:
        self.topics.append(topic)


@pytest.fixture
def fake_tool(tmp_path):
    script = tmp_path / "fake_vpio_tool.py"
    script.write_text(_FAKE_TOOL)

    def _cmd(rate: int = 16000, frames: int = -1) -> list[str]:
        return [sys.executable, str(script), str(rate), str(frames)]

    return _cmd


async def _wait_for(cond, timeout: float = 10.0, what: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.asyncio
async def test_vpio_streams_self_described_chunks(fake_tool):
    transport = _FakeTransport()
    source = VpioSource(logger=transport.logger, tool_cmd=fake_tool(rate=16000))
    await source.start(transport)
    try:
        await _wait_for(lambda: len(transport.packets) >= 3, what="3 pcm packets")
    finally:
        await source.stop()

    # 格式自报: VPIO 输出格式由工具首行 JSON 决定, 不是我们指定
    assert source.format() == PcmFormat(rate=16000, channels=1, dtype="s16le")
    assert "16000Hz" in source.device_explain()

    out = unpack_chunk_v2(transport.packets[0])
    assert out.format == PcmFormat(rate=16000, channels=1, dtype="s16le")
    assert len(out.chunk.samples) == 16000 * 50 // 1000  # 50ms 帧
    assert out.chunk.samples.flatten()[0] == 2000
    assert [unpack_chunk_v2(p).chunk.seq for p in transport.packets[:3]] == [0, 1, 2]

    # AudioRuntimeTopic: 首启 running=True 一条, stop running=False 一条
    running = [t.running for t in transport.topics]
    assert running[0] is True and running[-1] is False
    assert transport.lock_released


@pytest.mark.asyncio
async def test_vpio_restarts_on_tool_eof(fake_tool):
    """EOF = 工具崩溃 → 带退避重启; seq 跨重启连续; running=True 只发首启一条。"""
    transport = _FakeTransport()
    source = VpioSource(logger=transport.logger, tool_cmd=fake_tool(rate=16000, frames=1), restart_backoff=0.05, max_backoff=0.2)
    await source.start(transport)
    try:
        await _wait_for(lambda: len(transport.packets) >= 2, what="packets across restart")
    finally:
        await source.stop()

    seqs = [unpack_chunk_v2(p).chunk.seq for p in transport.packets[:2]]
    assert seqs == [0, 1]  # 每次工具生命周期只发 1 帧, 第二帧必然来自重启后的进程
    assert [t.running for t in transport.topics].count(True) == 1


@pytest.mark.asyncio
async def test_vpio_skips_start_when_lock_held(fake_tool):
    transport = _FakeTransport(lock_available=False)
    source = VpioSource(logger=transport.logger, tool_cmd=fake_tool())
    await source.start(transport)
    await asyncio.sleep(0.1)
    assert transport.packets == []
    assert source._task is None
    await source.stop()  # no-op, 不得抛
