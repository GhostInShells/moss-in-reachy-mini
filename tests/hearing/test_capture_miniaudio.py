"""miniaudio 源测试:v2 自描述打包互通 + 设备选择修复。

真链路口径:被测生成器就是采集线程真跑的那个(_make_capture_generator 返回值),
喂真字节;读端用 unpack_chunk_v2 与 wheel unpack_chunk 本尊双验线上格式。
mock 只留边界:transport(Matrix 总线)与 miniaudio.Devices(外部硬件枚举)。
"""
from __future__ import annotations

import logging

import numpy as np
import pytest
from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.host.speech.capture.miniaudio_capture import unpack_chunk

from framework.hearing.capture.sources.miniaudio_source import (
    DEFAULT_CAPTURE_DEVICE,
    MiniaudioMicSource,
    _DeviceSelectingCaptureSource,
)
from framework.hearing.contracts.audio import PcmFormat, unpack_chunk_v2


class _FakeTransport:
    logger = logging.getLogger("test.miniaudio_source")

    def __init__(self):
        self.packets: list[bytes] = []

    def pub_pcm(self, data: bytes) -> None:
        self.packets.append(data)


def _make(config: AudioCaptureConfig | None = None, pattern: str = "") -> tuple[_DeviceSelectingCaptureSource, _FakeTransport]:
    transport = _FakeTransport()
    source = _DeviceSelectingCaptureSource(
        transport=transport, config=config or AudioCaptureConfig(), device_pattern=pattern,
    )
    return source, transport


def _pcm_bytes(n_samples: int) -> bytes:
    return (np.sin(np.linspace(0, 10 * np.pi, n_samples)) * 8000).astype(np.int16).tobytes()


def test_generator_packs_v2_with_format_keys():
    """逐帧发包带格式三键 = 采集配置, 读端只信包。"""
    config = AudioCaptureConfig()
    source, transport = _make(config)
    gen = source._make_capture_generator()
    next(gen)  # prime

    raw = _pcm_bytes(800)
    gen.send(raw)

    assert len(transport.packets) == 1
    out = unpack_chunk_v2(transport.packets[0])
    assert out.format == PcmFormat(rate=config.sample_rate, channels=config.channels, dtype="s16le")
    assert out.chunk.seq == 0
    assert out.chunk.samples.tobytes() == raw
    assert out.chunk.meta.rms_db < 0  # _compute_frame_meta 真算过


def test_generator_output_readable_by_wheel_unpack():
    """线上格式与 wheel pack_chunk 完全兼容: 旧读端 unpack 本尊照常读。"""
    source, transport = _make()
    gen = source._make_capture_generator()
    next(gen)
    raw = _pcm_bytes(400)
    gen.send(raw)

    chunk = unpack_chunk(transport.packets[0])
    assert chunk.seq == 0
    assert chunk.samples.tobytes() == raw


def test_generator_seq_increments_per_frame():
    source, transport = _make()
    gen = source._make_capture_generator()
    next(gen)
    for _ in range(3):
        gen.send(_pcm_bytes(200))
    assert [unpack_chunk_v2(p).chunk.seq for p in transport.packets] == [0, 1, 2]


def test_source_format_reports_config():
    config = AudioCaptureConfig()
    source = MiniaudioMicSource(config=config)
    assert source.format() == PcmFormat(rate=config.sample_rate, channels=config.channels, dtype="s16le")
    assert repr(DEFAULT_CAPTURE_DEVICE) in source.device_explain()


# -- 设备选择修复: 用 get_captures() 枚举, 子串匹配, 未命中退默认 --

class _FakeDevices:
    def __init__(self, captures):
        self._captures = captures

    def get_captures(self):
        return self._captures


@pytest.fixture
def fake_devices(monkeypatch):
    def _install(captures):
        import miniaudio

        monkeypatch.setattr(miniaudio, "Devices", lambda: _FakeDevices(captures))

    return _install


def test_find_device_matches_substring_case_insensitive(fake_devices):
    fake_devices([
        {"name": "MacBook Pro Microphone", "id": "builtin"},
        {"name": "Insta360 Mic Air RX", "id": "mic-air"},
    ])
    source, _ = _make(pattern="insta360 mic air rx")
    assert source._find_device() == "mic-air"


def test_find_device_falls_back_to_default_when_missing(fake_devices):
    fake_devices([{"name": "MacBook Pro Microphone", "id": "builtin"}])
    source, _ = _make(pattern="不存在的设备")
    assert source._find_device() is None  # None = 系统默认输入
