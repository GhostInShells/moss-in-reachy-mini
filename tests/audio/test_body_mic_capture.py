"""BodyMicCapture tests — capture source contract, fan-out, consumers, and AEC wiring.

PCM bus publication is wired by the runtime; what is tested here is the surface of
``AudioCaptureSource``: format, lifecycle, fan-out, the two consumer kinds,
and the ordering dependency of the "AEC applies before meta" silence gate.
"""

import asyncio
import time

import numpy as np
import pytest

from reachy_node.audio.body_mic_capture import BodyMicCapture


# -- Test doubles: fill in the mini capture surface ---------------------------

class _FakeAudio:
    """Fake mini.media.audio.

    ``num_frames=None`` = produce frames indefinitely (used by consumer tests: capture
    runs on a thread, so a late-registering subscriber must still receive frames — a
    fixed frame count would be exhausted before subscription, turning the test into a
    timing gamble). ``interval`` adds a delay between frames to avoid busy-spinning the CPU.
    """

    def __init__(self, num_frames: int | None = 3, samples_per_frame: int = 320,
                 value: float = 0.5, interval: float = 0.0):
        self._num_frames = num_frames
        self._samples_per_frame = samples_per_frame
        self._value = value
        self._interval = interval
        self._served = 0
        self.started = False
        self.stopped = False

    def start_recording(self) -> None:
        self.started = True

    def stop_recording(self) -> None:
        self.stopped = True

    def get_audio_sample(self):
        if self._num_frames is not None and self._served >= self._num_frames:
            return None
        self._served += 1
        if self._interval:
            time.sleep(self._interval)
        left = np.full(self._samples_per_frame, self._value, dtype=np.float32)
        right = np.zeros(self._samples_per_frame, dtype=np.float32)
        return np.column_stack([left, right])


class _FakeMini:
    def __init__(self, audio: _FakeAudio):
        self.media = type("Media", (), {"audio": audio})()


class _ZeroingAec:
    """Fake AEC that zeroes every near frame — proves AEC is applied before meta."""

    sample_rate = 16000
    stream_delay_ms = 0

    def __init__(self):
        self.far_frames: list[np.ndarray] = []

    def push_far(self, frame: np.ndarray) -> None:
        self.far_frames.append(frame)

    def process(self, near: np.ndarray) -> np.ndarray:
        return np.zeros_like(near)


async def _wait_for(predicate, timeout: float = 5.0) -> None:
    """Wait until predicate is true (capture runs on a thread, so tests cannot assume timing)."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not met within timeout")


# -- Format -------------------------------------------------------------------

def test_format_is_16k_mono():
    capture = BodyMicCapture(mini=_FakeMini(_FakeAudio()))
    assert capture.sample_rate == 16000
    assert capture.channels == 1
    assert "ReachyMini" in capture.device_explain()


def test_not_running_before_start():
    capture = BodyMicCapture(mini=_FakeMini(_FakeAudio()))
    assert capture.is_running() is False


# -- Lifecycle ----------------------------------------------------------------

@pytest.mark.asyncio
async def test_start_and_close_drive_device_recording():
    audio = _FakeAudio()
    capture = BodyMicCapture(mini=_FakeMini(audio))

    await capture.start()
    assert capture.is_running() is True
    assert audio.started is True

    await capture.close()
    assert capture.is_running() is False
    assert audio.stopped is True


@pytest.mark.asyncio
async def test_start_is_idempotent():
    audio = _FakeAudio()
    capture = BodyMicCapture(mini=_FakeMini(audio))
    await capture.start()
    await capture.start()
    assert capture.is_running() is True
    await capture.close()


# -- fan-out ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_on_audio_chunk_fan_out_and_mono_conversion():
    audio = _FakeAudio(num_frames=2, samples_per_frame=64, value=0.5)
    capture = BodyMicCapture(mini=_FakeMini(audio))
    received = []
    capture.on_audio_chunk(received.append)

    await capture.start()
    await _wait_for(lambda: len(received) >= 2)
    await capture.close()

    chunk = received[0]
    assert chunk.samples.dtype == np.int16
    assert chunk.samples.shape == (64, 1)
    # left channel 0.5 → int16 ≈ 16383
    assert abs(int(chunk.samples[0, 0]) - 16383) <= 1
    assert chunk.meta.rms_db < 0
    assert set(chunk.meta.bands) == {"bass", "mid", "high"}


@pytest.mark.asyncio
async def test_seq_is_monotonic():
    capture = BodyMicCapture(mini=_FakeMini(_FakeAudio(num_frames=4)))
    received = []
    capture.on_audio_chunk(received.append)

    await capture.start()
    await _wait_for(lambda: len(received) >= 3)
    await capture.close()

    seqs = [c.seq for c in received]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)


@pytest.mark.asyncio
async def test_out_of_range_samples_are_clipped():
    audio = _FakeAudio(num_frames=1, samples_per_frame=16, value=1.8)
    capture = BodyMicCapture(mini=_FakeMini(audio))
    received = []
    capture.on_audio_chunk(received.append)

    await capture.start()
    await _wait_for(lambda: len(received) >= 1)
    await capture.close()

    assert int(received[0].samples.max()) == 32767


@pytest.mark.asyncio
async def test_disposer_detaches_observer():
    capture = BodyMicCapture(mini=_FakeMini(_FakeAudio(num_frames=None, interval=0.001)))
    first, second = [], []
    dispose = capture.on_audio_chunk(first.append)
    capture.on_audio_chunk(second.append)

    await capture.start()
    await _wait_for(lambda: len(first) >= 1)
    dispose()
    seen_at_dispose = len(first)

    await _wait_for(lambda: len(second) >= seen_at_dispose + 3)
    await capture.close()

    assert len(first) == seen_at_dispose


# -- Consumers ----------------------------------------------------------------

@pytest.mark.asyncio
async def test_pull_latest_consumer_returns_frame_then_closes():
    capture = BodyMicCapture(mini=_FakeMini(_FakeAudio(num_frames=None, interval=0.001)))
    consumer = capture.new_consumer(ring_buffer_frames=4)
    assert consumer.pull_latest() is None  # not started yet

    await capture.start()
    await _wait_for(lambda: consumer.pull_latest() is not None)
    await capture.close()

    consumer.close()
    assert consumer.pull_latest() is None


@pytest.mark.asyncio
async def test_sequential_consumer_yields_chunks():
    capture = BodyMicCapture(mini=_FakeMini(_FakeAudio(num_frames=None, interval=0.001)))
    await capture.start()
    try:
        async with capture.new_sequential_consumer(max_queue_frames=8) as consumer:
            chunk = await asyncio.wait_for(consumer.__anext__(), timeout=5.0)
            assert chunk.samples.dtype == np.int16
    finally:
        await capture.close()


@pytest.mark.asyncio
async def test_sequential_consumer_resamples_when_asked():
    capture = BodyMicCapture(mini=_FakeMini(_FakeAudio(num_frames=None, samples_per_frame=160, interval=0.001)))
    await capture.start()
    try:
        consumer = capture.new_sequential_consumer(target_sample_rate=8000)
        async with consumer:
            chunk = await asyncio.wait_for(consumer.__anext__(), timeout=5.0)
            # 160 samples @16k → 80 samples @8k
            assert chunk.samples.shape[0] == 80
    finally:
        await capture.close()


# -- AEC ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_aec_runs_before_meta():
    """After AEC zeroes the frame, meta must describe the echo-cancelled signal (is_silent=True)."""
    audio = _FakeAudio(num_frames=1, samples_per_frame=64, value=0.8)
    capture = BodyMicCapture(mini=_FakeMini(audio))
    aec = _ZeroingAec()
    capture.set_aec(aec)
    received = []
    capture.on_audio_chunk(received.append)

    await capture.start()
    await _wait_for(lambda: len(received) >= 1)
    await capture.close()

    chunk = received[0]
    assert int(np.abs(chunk.samples).max()) == 0
    assert chunk.meta.is_silent is True
