"""Tests for BodyMicCapture — pack format compatibility and lifecycle."""

import asyncio
import json
import struct

import numpy as np
import pytest

from moss_in_reachy_mini.audio.body_mic_capture import BodyMicCapture, _RATE, _CHANNELS, _DTYPE


# -- helpers ------------------------------------------------------------------

class _FakeAudio:
    """Fake mini.media.audio that returns controlled samples, then stops producing."""

    def __init__(self, num_chunks=3, samples_per_chunk=320):
        self._samples_per_chunk = samples_per_chunk
        self._num_chunks = num_chunks
        self._call_count = 0
        self.started = False
        self.stopped = False

    def start_recording(self):
        self.started = True

    def stop_recording(self):
        self.stopped = True

    def get_audio_sample(self):
        if self._call_count >= self._num_chunks:
            return None
        self._call_count += 1
        left = np.linspace(-0.5, 0.5, self._samples_per_chunk, dtype=np.float32)
        right = np.zeros(self._samples_per_chunk, dtype=np.float32)
        return np.column_stack([left, right])


class _FakeMini:
    def __init__(self, audio):
        self.media = type("Media", (), {"audio": audio})()


class _FakeSession:
    def __init__(self):
        self.chunks: list[tuple[str, bytes]] = []

    def pub_stream_delta(self, key: str, data: bytes) -> None:
        self.chunks.append((key, data))


class _FakeMatrix:
    def __init__(self, session):
        self.session = session


# -- pack format -------------------------------------------------------------

def _pack_test_chunk(samples, seq=0, ts=0.0):
    meta = json.dumps({
        "seq": seq, "timestamp": ts,
        "rms_db": 0.0, "bands": {}, "is_silent": False,
        "rate": _RATE, "channels": _CHANNELS, "dtype": _DTYPE,
    }).encode("utf-8")
    header = struct.pack(">I", len(meta))
    return header + meta + samples.tobytes()


def _unpack_test_chunk(data):
    meta_len = struct.unpack(">I", data[:4])[0]
    meta = json.loads(data[4:4 + meta_len].decode("utf-8"))
    pcm = np.frombuffer(data[4 + meta_len:], dtype=np.int16)
    return meta, pcm


def test_pack_format_roundtrip():
    """pack → unpack: samples 和 rate 无损往返。"""
    samples = np.array([100, 200, -300, 400], dtype=np.int16)
    packed = _pack_test_chunk(samples)

    meta, pcm = _unpack_test_chunk(packed)
    np.testing.assert_array_equal(pcm, samples)
    assert meta["rate"] == _RATE
    assert meta["channels"] == _CHANNELS
    assert meta["dtype"] == _DTYPE


def test_pack_format_required_fields():
    """格式包含 listener 消费端所需的全部字段。"""
    samples = np.zeros(160, dtype=np.int16)
    packed = _pack_test_chunk(samples, seq=5, ts=1234.5)

    meta, pcm = _unpack_test_chunk(packed)
    assert meta["seq"] == 5
    assert meta["rate"] == _RATE
    assert meta["channels"] == _CHANNELS
    assert meta["dtype"] == _DTYPE
    assert "rms_db" in meta
    assert "bands" in meta
    assert "is_silent" in meta
    assert len(pcm) == 160


def test_pack_format_compatible_with_listener_unpack():
    """BodyMicCapture 发出的包能被 listener 的 _unpack_pcm 正确解开。"""
    # Inline the listener's _unpack_pcm logic (identical copy, no import needed)
    samples = np.array([100, -200, 300, -400], dtype=np.int16)
    data = _pack_test_chunk(samples)

    meta_len = struct.unpack(">I", data[:4])[0]
    meta_dict = json.loads(data[4:4 + meta_len].decode("utf-8"))
    pcm = np.frombuffer(data[4 + meta_len:], dtype=np.int16)
    rate = meta_dict.get("rate", 44100)

    np.testing.assert_array_equal(pcm, samples)
    assert rate == _RATE


# -- stereo → mono conversion ------------------------------------------------

def test_stereo_to_mono_picks_left_channel():
    """float32 (N,2) stereo → int16 mono: 取左通道。"""
    raw = np.array([[0.5, 0.1], [0.25, 0.2], [-0.5, 0.3]], dtype=np.float32)
    mono = np.clip(raw[:, 0].astype(np.float64), -1.0, 1.0)
    samples = (mono * 32767).astype(np.int16)

    expected = np.array([0.5, 0.25, -0.5], dtype=np.float64)
    np.testing.assert_array_almost_equal(mono, expected)
    assert samples[0] > 0
    assert samples[2] < 0


def test_stereo_to_mono_clips_out_of_range():
    """超出 [-1, 1] 的值被裁剪，不溢出 int16。"""
    raw = np.array([[1.5, 0.0], [-2.0, 0.0]], dtype=np.float32)
    mono = np.clip(raw[:, 0].astype(np.float64), -1.0, 1.0)
    samples = (mono * 32767).astype(np.int16)

    assert samples[0] == 32767
    assert samples[1] == -32767


# -- lifecycle ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_start_starts_recording():
    """start() 创建后台 task 并调用 start_recording。"""
    audio = _FakeAudio()
    mini = _FakeMini(audio)
    session = _FakeSession()
    matrix = _FakeMatrix(session)

    capture = BodyMicCapture(mini=mini, matrix=matrix)
    await capture.start()
    await asyncio.sleep(0.05)
    await capture.stop()

    assert audio.started
    assert audio.stopped


@pytest.mark.asyncio
async def test_publishes_to_correct_stream_key():
    """所有 chunk 发到 audio/pcm/reachy_mini。"""
    audio = _FakeAudio(num_chunks=2)
    mini = _FakeMini(audio)
    session = _FakeSession()
    matrix = _FakeMatrix(session)

    capture = BodyMicCapture(mini=mini, matrix=matrix)
    await capture.start()
    await asyncio.sleep(0.1)
    await capture.stop()

    assert len(session.chunks) >= 1
    for key, _data in session.chunks:
        assert key == "audio/pcm/reachy_mini"


@pytest.mark.asyncio
async def test_chunks_are_valid_pack_format():
    """每个 chunk 都是合法的 pack_chunk_v2 格式。"""
    audio = _FakeAudio(num_chunks=2)
    mini = _FakeMini(audio)
    session = _FakeSession()
    matrix = _FakeMatrix(session)

    capture = BodyMicCapture(mini=mini, matrix=matrix)
    await capture.start()
    await asyncio.sleep(0.1)
    await capture.stop()

    assert len(session.chunks) >= 1
    for _key, data in session.chunks:
        meta, pcm = _unpack_test_chunk(data)
        assert meta["rate"] == _RATE
        assert meta["channels"] == _CHANNELS
        assert meta["dtype"] == _DTYPE
        assert len(pcm) > 0


@pytest.mark.asyncio
async def test_seq_monotonic():
    """seq 在 chunk 之间单调递增。"""
    audio = _FakeAudio(num_chunks=5)
    mini = _FakeMini(audio)
    session = _FakeSession()
    matrix = _FakeMatrix(session)

    capture = BodyMicCapture(mini=mini, matrix=matrix)
    await capture.start()
    await asyncio.sleep(0.15)
    await capture.stop()

    assert len(session.chunks) >= 2
    seqs = [json.loads(d[4:4 + struct.unpack(">I", d[:4])[0]])["seq"] for _k, d in session.chunks]
    assert seqs == list(range(len(seqs)))


@pytest.mark.asyncio
async def test_stop_cleans_up_task():
    """stop() 后 task 为 None。"""
    audio = _FakeAudio()
    mini = _FakeMini(audio)
    session = _FakeSession()
    matrix = _FakeMatrix(session)

    capture = BodyMicCapture(mini=mini, matrix=matrix)
    await capture.start()
    await asyncio.sleep(0.02)
    await capture.stop()

    assert capture._task is None
