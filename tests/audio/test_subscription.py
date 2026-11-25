import queue
import threading
import time

import numpy as np
import pytest

from reachy_node.audio.mixer import AudioMixer


class _DummyLogger:
    def warning(self, *args, **kwargs):
        pass
    def info(self, *args, **kwargs):
        pass
    def debug(self, *args, **kwargs):
        pass
    def error(self, *args, **kwargs):
        pass


class _TestMixer(AudioMixer):
    """AudioMixer subclass that bypasses hardware for testing subscription logic."""

    def __init__(self, sr: int = 16000, ch: int = 2, chunk_ms: int = 20):
        self._mini = None
        self._logger = _DummyLogger()
        self._chunk_ms = chunk_ms
        self._max_output_buffers = 3
        self._lock = threading.Lock()
        self._sources = {}
        self._output_subs = {}
        self._stop = threading.Event()
        self._thread = None
        self._sr = sr
        self._ch = ch
        self._output_started = True
        self._gain = 1.0

    def _ensure_output_open(self) -> None:
        pass  # Already set up; no hardware involved.

    def _output_to_hardware(self, mixed: np.ndarray) -> None:
        pass  # Test doesn't need hardware output.

    def _audio_backend(self):  # type: ignore[no-untyped-def]
        return True  # dummy truthy to bypass hardware check in _loop

    def _logger_warning(self, *args, **kwargs) -> None:
        pass  # Suppress log noise.

    # Make _logger.warning a no-op (set after init since __init__ sets self._logger)
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="TestMixer", daemon=True)
        self._thread.start()

    def stop(self, *, join_timeout_s: float = 1.0) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=float(join_timeout_s))
        self._thread = None


class TestOutputSubscription:
    """Tests for AudioMixer output subscription using TestMixer."""

    def test_subscribe_and_receive(self):
        mixer = _TestMixer()
        mixer.start()
        sub = mixer.subscribe_output("test_sub", max_queue=100)
        # Push some audio through a source so the mixer has data to mix.
        mixer.set_enabled("tts", True)
        data = np.ones((320, 2), dtype=np.float32) * 0.5
        mixer.push("tts", data, rate=16000, channels=2)
        time.sleep(0.3)

        try:
            chunk = sub.get_nowait()
            assert chunk.shape == (320, 2)
            # Mixed output should be non-zero (our source data is 0.5).
            assert np.any(chunk != 0.0)
        finally:
            sub.close()
            mixer.stop()

    def test_drain_clears_queue(self):
        mixer = _TestMixer()
        mixer.start()
        sub = mixer.subscribe_output("test_drain", max_queue=100)
        mixer.set_enabled("tts", True)
        mixer.push("tts", np.ones((320, 2), dtype=np.float32) * 0.5, rate=16000, channels=2)
        time.sleep(0.15)

        sub.drain()
        # After drain, queue should be empty.
        with pytest.raises(queue.Empty):
            sub.get_nowait()

        sub.close()
        mixer.stop()

    def test_unsubscribe_stops_delivery(self):
        mixer = _TestMixer()
        mixer.start()
        sub = mixer.subscribe_output("test_unsub", max_queue=100)
        mixer.set_enabled("tts", True)
        mixer.push("tts", np.ones((320, 2), dtype=np.float32) * 0.5, rate=16000, channels=2)
        time.sleep(0.1)
        sub.close()

        # After close, the subscriber should be removed and not receive more.
        time.sleep(0.1)
        # Drain any already-queued items
        try:
            while True:
                sub.get_nowait()
                sub.task_done()
        except queue.Empty:
            pass
        # Now the subscriber is closed; new fan-out should skip it.
        mixer.set_enabled("tts", False)  # stop pushing
        mixer.stop()

    def test_multiple_subscribers_receive_same_data(self):
        mixer = _TestMixer()
        sub1 = mixer.subscribe_output("sub1", max_queue=100)
        sub2 = mixer.subscribe_output("sub2", max_queue=100)
        mixer.set_enabled("tts", True)
        mixer.push("tts", np.ones((320, 2), dtype=np.float32) * 0.5, rate=16000, channels=2)
        time.sleep(0.3)

        try:
            c1 = sub1.get_nowait()
            c2 = sub2.get_nowait()
            assert c1.shape == c2.shape
            assert np.allclose(c1, c2)
        finally:
            sub1.close()
            sub2.close()
            mixer.stop()


def test_clearing_a_source_uses_sdk_114_flush_without_cutting_other_sources():
    mixer = _TestMixer()

    class Audio:
        flushes = 0

        def clear_player(self):
            self.flushes += 1

        def clear_output_buffer(self):
            pytest.fail("SDK 1.14 deprecated no-op must not be used")

    audio = Audio()
    mixer._audio_backend = lambda: audio
    mixer.set_enabled("tts", True)
    mixer.set_enabled("music", True)
    # Add PCM without starting a hardware/mixer thread.
    from reachy_node.audio.mixer import _Source
    from collections import deque
    mixer._sources["music"] = _Source(
        name="music", enabled=True, buffers=deque([np.ones((320, 2), dtype=np.float32)]),
    )
    mixer.clear("tts")
    assert audio.flushes == 0
    mixer.clear("music")
    assert audio.flushes == 1
