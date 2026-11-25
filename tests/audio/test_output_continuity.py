"""Exercise real mixer scheduling without opening an audio device."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading
import time

import numpy as np

from reachy_node.audio.mixer import AudioMixer, _Source
from reachy_node.audio.player import ReachyMiniStreamPlayer


class Media:
    def __init__(self):
        # SDK 1.14 GStreamer has no SoundDevice _output_stream attribute.
        self.audio = SimpleNamespace()
        self.starts = 0
        self.output = []
        self.received = threading.Event()

    def start_playing(self):
        self.starts += 1

    def get_output_audio_samplerate(self):
        return 16000

    def get_output_channels(self):
        return 2

    def push_audio_sample(self, data):
        self.output.append(data.copy())
        self.received.set()


def test_gstreamer_and_tts_share_one_output_start():
    media = Media()
    mini = SimpleNamespace(media=media)
    mixer = AudioMixer(mini)
    player = ReachyMiniStreamPlayer(mini, mixer)
    try:
        mixer.push('music', np.full((4800, 2), .1, dtype=np.float32), rate=16000, channels=2)
        assert media.received.wait(timeout=1)
        for _ in range(20):
            mixer._ensure_output_open()
        player._audio_stream_start()
        assert media.starts == 1
        assert mixer.sample_rate() == 16000
    finally:
        mixer.stop()


def test_concurrent_producers_only_start_one_mixer_worker():
    media = Media()
    mixer = AudioMixer(SimpleNamespace(media=media))
    workers = []

    def run():
        workers.append(threading.current_thread())
        mixer._stop.wait(timeout=1)

    mixer._loop = run
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: mixer.start(), range(24)))
        assert len(workers) == 1
        assert media.starts == 1
    finally:
        mixer.stop()


def test_replaced_backend_is_started_once():
    media = Media()
    mixer = AudioMixer(SimpleNamespace(media=media))
    mixer._ensure_output_open()
    media.audio = SimpleNamespace()
    mixer._ensure_output_open()
    mixer._ensure_output_open()
    assert media.starts == 2


def test_full_device_queue_preserves_all_samples_until_writable(monkeypatch):
    media = Media()
    media.audio._output_buffer = [None] * 8
    media.audio._output_lock = threading.Lock()
    mixer = AudioMixer(SimpleNamespace(media=media))
    original = np.linspace(-.5, .5, 480 * 4 * 2, dtype=np.float32).reshape(-1, 2)
    source = _Source(name='tts', buffers=deque([original.copy()]))
    mixer._sources['tts'] = source
    stalled = []

    def sleep(_seconds):
        if media.audio._output_buffer:
            stalled.append(sum(len(part) for part in source.buffers))
            media.audio._output_buffer.clear()
        if len(media.output) >= 4:
            mixer._stop.set()

    monkeypatch.setattr(
        'reachy_node.audio.mixer.time',
        SimpleNamespace(monotonic=time.monotonic, sleep=sleep),
    )
    mixer._loop()
    assert stalled == [len(original)]
    np.testing.assert_array_equal(np.concatenate(media.output), original)
    assert not source.buffers
    assert media.starts == 1
