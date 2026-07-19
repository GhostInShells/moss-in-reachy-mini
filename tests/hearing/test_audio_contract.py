"""PCM 流契约测试:pack/unpack_chunk_v2 与 wheel 线上格式的双向兼容。

真链路:对手方就是 wheel 的 pack_chunk/unpack_chunk 本尊,不 mock。
"""
from __future__ import annotations

import numpy as np
from ghoshell_moss.contracts.audio import AudioChunk, AudioFrameMeta
from ghoshell_moss.host.speech.capture.miniaudio_capture import pack_chunk, unpack_chunk

from framework.hearing.contracts.audio import PcmFormat, pack_chunk_v2, unpack_chunk_v2


def _chunk(seq: int = 7, timestamp: float = 123.456) -> AudioChunk:
    samples = (np.sin(np.linspace(0, 20 * np.pi, 800)) * 8000).astype(np.int16)
    return AudioChunk(
        seq=seq,
        timestamp=timestamp,
        samples=samples,
        meta=AudioFrameMeta(rms_db=-20.5, bands={"bass": -30.0, "mid": -25.0, "high": -40.0}, is_silent=False),
    )


def test_v2_round_trip_preserves_everything():
    fmt = PcmFormat(rate=16000, channels=1, dtype="s16le")
    src = _chunk()
    out = unpack_chunk_v2(pack_chunk_v2(src, fmt))
    assert out.format == fmt
    assert out.chunk.seq == src.seq
    assert out.chunk.timestamp == src.timestamp
    assert out.chunk.meta.rms_db == src.meta.rms_db
    assert out.chunk.meta.is_silent == src.meta.is_silent
    assert np.array_equal(out.chunk.samples, src.samples)


def test_new_packet_readable_by_wheel_unpack():
    """新包 → wheel 旧 unpack:多出的三键不得破坏 wheel 读端。"""
    src = _chunk()
    data = pack_chunk_v2(src, PcmFormat(rate=48000))
    out = unpack_chunk(data)
    assert out.seq == src.seq
    assert out.timestamp == src.timestamp
    assert np.array_equal(out.samples, src.samples)


def test_legacy_packet_readable_with_format_fallback():
    """旧包(wheel pack,无三键)→ 新 unpack:按历史共识 44100/1/s16le 兜底。"""
    src = _chunk()
    out = unpack_chunk_v2(pack_chunk(src))
    assert out.format == PcmFormat(rate=44100, channels=1, dtype="s16le")
    assert np.array_equal(out.chunk.samples, src.samples)


def test_native_rates_pass_through_unaltered():
    """各源发原生采样率:16k/44.1k/48k 面单原样到达,消灭配置对表。"""
    for rate in (16000, 44100, 48000):
        out = unpack_chunk_v2(pack_chunk_v2(_chunk(), PcmFormat(rate=rate)))
        assert out.format.rate == rate
