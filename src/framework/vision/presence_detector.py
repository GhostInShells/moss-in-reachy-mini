import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class PresenceEvent:
    type: str  # "person_appeared" | "person_left"
    name: str
    timestamp: float


class PresenceDetector:
    """根据人脸识别结果判断人物的出现和消失，含消抖和去重。

    - 连续看到某人超过 appear_threshold 秒 → person_appeared
    - 某人消失超过 disappear_threshold 秒 → person_left
    - 同一个人只在出现/离开时各触发一次
    """

    def __init__(self, disappear_threshold: float = 8.0, appear_threshold: float = 2.0):
        self._disappear_threshold = disappear_threshold
        self._appear_threshold = appear_threshold
        self._seen: dict[str, float] = {}          # name → last_seen_time
        self._first_seen: dict[str, float] = {}     # name → first_seen_time（出现确认用）
        self._appeared: set[str] = set()            # 已触发 appeared 的人（去重）
        self._lock = threading.Lock()

    def update(self, recognized_names: set[str]) -> list[PresenceEvent]:
        with self._lock:
            return self._update_locked(recognized_names)

    def _update_locked(self, recognized_names: set[str]) -> list[PresenceEvent]:
        now = time.monotonic()
        events: list[PresenceEvent] = []

        for name in recognized_names:
            if name not in self._seen:
                self._first_seen[name] = now
            elif name not in self._appeared:
                first = self._first_seen.get(name)
                if first is not None and now - first > self._appear_threshold:
                    events.append(PresenceEvent("person_appeared", name, now))
                    self._appeared.add(name)
                    self._first_seen.pop(name, None)
            self._seen[name] = now

        for name in list(self._seen.keys()):
            if name not in recognized_names:
                self._first_seen.pop(name, None)  # 断连续，重置出现确认
                if now - self._seen[name] > self._disappear_threshold:
                    del self._seen[name]
                    self._appeared.discard(name)
                    events.append(PresenceEvent("person_left", name, now))

        return events

    def reset(self, recognized_names: set[str]) -> None:
        """Seed state with currently visible faces.

        Called when entering idle after motion — marks these people as
        "already seen and appeared" so head movement during the previous
        command phase doesn't produce false person_left / person_appeared.
        """
        with self._lock:
            now = time.monotonic()
            self._seen.clear()
            self._first_seen.clear()
            self._appeared.clear()
            for name in recognized_names:
                self._seen[name] = now
                self._appeared.add(name)
