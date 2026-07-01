"""订阅 listener 发布的 SpeechTopic → 保存最近若干条 ASR 转写,供前端渲染字幕。

listener / qwen_listener 在识别出一句话后 `transport.pub_topic(SpeechTopic(...))`
(text/speaker_name/role)。本 store 只读消费,线程安全,`recent()` 供 WS 推前端。
每条带自增 id,前端据此去重、只在有新句时渲染。
"""

import threading
from collections import deque


class SpeechStore:
    def __init__(self, maxlen: int = 12) -> None:
        self._lock = threading.Lock()
        self._items: deque[dict] = deque(maxlen=maxlen)
        self._seq = 0

    def on_topic(self, topic) -> None:
        text = (getattr(topic, "text", "") or "").strip()
        if not text:
            return
        with self._lock:
            self._seq += 1
            self._items.append(
                {
                    "id": self._seq,
                    "text": text,
                    "speaker": getattr(topic, "speaker_name", "") or "",
                    "role": getattr(topic, "role", "human") or "human",
                }
            )

    def recent(self) -> list[dict]:
        with self._lock:
            return list(self._items)
