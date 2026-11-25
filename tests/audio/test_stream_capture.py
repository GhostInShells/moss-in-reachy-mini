import asyncio
import importlib
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ghoshell_container import Container
from ghoshell_moss.contracts.audio import AudioCaptureSource, AudioChunk, AudioFrameMeta
from ghoshell_moss.contracts.asr import ASRInfo, RecognitionEvent, RecognitionPhase
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.session import Sample
from ghoshell_moss.host.listener.listener import HostListener

from reachy_node.audio.stream_capture import (
    REACHY_PCM_STREAM, ReachyStreamCapture, ReachyStreamCaptureProvider,
)
from reachy_node.integration.audio_wire import PcmFormat, pack_chunk_v2


class FakeSession:
    callback = None
    subscriptions = 0

    def sub_stream(self, key, callback):
        assert key == REACHY_PCM_STREAM
        self.callback = callback
        self.subscriptions += 1

        def unsubscribe():
            self.callback = None
            self.subscriptions -= 1
        return unsubscribe

    def emit(self, payload):
        if self.callback:
            self.callback(Sample(REACHY_PCM_STREAM, payload))


def packet(seq=0, *, timestamp=None, value=10000, rate=16000):
    chunk = AudioChunk(
        seq=seq, timestamp=timestamp if timestamp is not None else time.time(),
        samples=np.full((320, 1), value, dtype=np.int16),
        # Deliberately wrong sender meta: the reader must compute actual loudness.
        meta=AudioFrameMeta(rms_db=-100, bands={}, is_silent=True),
    )
    return pack_chunk_v2(chunk, PcmFormat(rate=rate))


@pytest.mark.asyncio
async def test_bad_stale_and_reordered_packets_do_not_poison_the_stream():
    session = FakeSession()
    capture = ReachyStreamCapture(session)
    received = []
    capture.on_audio_chunk(received.append)
    await capture.start()
    await capture.start()
    assert session.subscriptions == 1
    now = time.time()
    session.emit(b"broken")
    session.emit(packet(timestamp=now - 10))
    session.emit(packet(rate=44100))
    session.emit(packet(timestamp=now))
    session.emit(packet(timestamp=now))  # duplicate
    session.emit(packet(timestamp=now - 0.1))  # reordered
    session.emit(packet(seq=1, timestamp=now + 0.001))
    assert [c.seq for c in received] == [0, 1]
    assert received[0].samples.shape == (320, 1)
    assert received[0].meta.rms_db > -20
    assert not received[0].meta.is_silent
    callback = session.callback
    await capture.close()
    await capture.close()
    assert session.subscriptions == 0
    callback(Sample(REACHY_PCM_STREAM, packet(seq=2)))
    assert len(received) == 2
    await capture.start()
    # A restarted body has reset its sequence. Fresh timestamps still pass.
    session.emit(packet(seq=0, timestamp=now + 0.002))
    assert len(received) == 3
    await capture.close()


@pytest.mark.asyncio
async def test_latest_audio_expires_for_knock_detection(monkeypatch):
    session = FakeSession()
    capture = ReachyStreamCapture(session)
    consumer = capture.new_consumer()
    await capture.start()
    session.emit(packet())
    chunk = consumer.pull_latest()
    assert chunk is not None
    monkeypatch.setattr("reachy_node.audio.stream_capture.time", SimpleNamespace(time=lambda: chunk.timestamp + 4))
    assert consumer.pull_latest() is None
    consumer.close()
    await capture.close()


@pytest.mark.asyncio
async def test_full_consumer_queue_shuts_down_without_async_callback_error():
    session = FakeSession()
    capture = ReachyStreamCapture(session)
    await capture.start()
    errors = []
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _, context: errors.append(context))
    try:
        async with capture.new_sequential_consumer(max_queue_frames=1) as consumer:
            session.emit(packet())
            await asyncio.sleep(0)
            consumer.shutdown()
            await asyncio.sleep(0)
            with pytest.raises(StopAsyncIteration):
                await consumer.__anext__()
        assert not errors
    finally:
        loop.set_exception_handler(previous)
        await capture.close()


class FakeRecognition:
    def __init__(self, audio, delivered):
        self.audio = audio.__aiter__()
        self.delivered = delivered

    def on_segment(self, callback):
        pass

    def __aiter__(self):
        return self

    async def __anext__(self):
        chunk = await self.audio.__anext__()
        self.delivered.append(chunk)
        return RecognitionEvent(
            stream_id="offline", segment_id="1", phase=RecognitionPhase.FIRST, text="你好",
        )


class FakeASR:
    def __init__(self):
        self.delivered = []

    def on_error(self, callback):
        pass

    def get_info(self):
        return ASRInfo(sample_rate=8000)

    def recognize(self, audio):
        return FakeRecognition(audio, self.delivered)

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_official_host_listener_receives_robot_loudness_and_recognition():
    session, asr = FakeSession(), FakeASR()
    capture = ReachyStreamCapture(session)
    listener = HostListener(capture=capture, asr=asr)
    audio, results = [], []
    ready = asyncio.Event()
    listener.on_audio_chunk(audio.append)
    listener.on_recognition_result(lambda event: (results.append(event), ready.set()))
    async with listener:
        state = await listener.listen()
        async with state:
            session.emit(packet())
            await asyncio.wait_for(ready.wait(), timeout=2)
            assert audio[0].meta.rms_db > -20
            assert audio[0].samples.shape == (160, 1)  # Only consumer resamples 16k → 8k.
            assert results[0].text == "你好"
            assert asr.delivered[0] is audio[0]
    assert not capture.is_running()
    assert session.subscriptions == 0


def test_bundled_mode_overrides_official_capture_provider(monkeypatch):
    from pathlib import Path
    mode_src = Path(__file__).resolve().parents[2] / ".moss/modes/default/src"
    monkeypatch.syspath_prepend(str(mode_src))
    manifest = importlib.import_module("HOST.providers")
    assert isinstance(manifest.audio_capture_provider, ReachyStreamCaptureProvider)
    container = Container()
    session = FakeSession()
    container.set(Matrix, Mock(spec=Matrix, session=session, logger=None))
    container.register(manifest.audio_capture_provider)
    assert isinstance(container.force_fetch(AudioCaptureSource), ReachyStreamCapture)
