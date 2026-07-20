"""App 合并(5→3)新增逻辑的离线单测: 共享 ECAPA 的 embed 串行化。"""
import threading
import time

import main as listener_main
from framework.hearing.contracts.speaker import UtteranceAudio

import numpy as np


class _SlowBackend:
    """记录并发度的假 backend: 有重叠调用即 max_concurrent > 1。"""

    def __init__(self):
        self.calls = 0
        self.max_concurrent = 0
        self._active = 0
        self._meta_lock = threading.Lock()

    def embed(self, utterance):
        with self._meta_lock:
            self._active += 1
            self.max_concurrent = max(self.max_concurrent, self._active)
        time.sleep(0.02)
        with self._meta_lock:
            self._active -= 1
            self.calls += 1
        return np.zeros(4, dtype=np.float32)


def test_serialized_backend_delegates_and_serializes():
    inner = _SlowBackend()
    backend = listener_main._SerializedEmbeddingBackend(inner)
    utt = UtteranceAudio(np.zeros(16000, dtype=np.float32), 16000)

    threads = [threading.Thread(target=backend.embed, args=(utt,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert inner.calls == 4
    assert inner.max_concurrent == 1
