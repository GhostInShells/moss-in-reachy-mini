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

    - 首次看到某人 → person_appeared
    - 某人消失超过 disappear_threshold 秒 → person_left
    - 同一个人只在出现/离开时各触发一次
    """

    def __init__(self, disappear_threshold: float = 3.0):
        self._disappear_threshold = disappear_threshold
        self._seen: dict[str, float] = {}       # name → last_seen_time
        self._appeared: set[str] = set()         # 已触发 appeared 的人（去重）

    def update(self, recognized_names: set[str]) -> list[PresenceEvent]:
        now = time.monotonic()
        events: list[PresenceEvent] = []

        for name in recognized_names:
            if name not in self._seen:
                if name not in self._appeared:
                    events.append(PresenceEvent("person_appeared", name, now))
                    self._appeared.add(name)
            self._seen[name] = now

        for name in list(self._seen.keys()):
            if name not in recognized_names:
                if now - self._seen[name] > self._disappear_threshold:
                    del self._seen[name]
                    self._appeared.discard(name)
                    events.append(PresenceEvent("person_left", name, now))

        return events
