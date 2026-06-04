import threading
import time
from dataclasses import dataclass


@dataclass
class PresenceEvent:
    type: str  # "person_appeared" | "person_left" | "person_not_found"
    name: str
    timestamp: float


class PresenceDetector:
    """根据人脸识别结果判断人物的出现、消失和寻找超时。

    - 连续看到某人超过 appear_threshold 秒 → person_appeared
    - 某人消失超过 disappear_threshold 秒 → person_left
    - person_left 后 lost_timeout 秒仍未出现 → person_not_found
    - 同一个人只在出现/离开/超时时各触发一次
    """

    def __init__(
        self,
        disappear_threshold: float = 8.0,
        appear_threshold: float = 2.0,
        lost_timeout: float = 15.0,
    ):
        self._disappear_threshold = disappear_threshold
        self._appear_threshold = appear_threshold
        self._lost_timeout = lost_timeout
        self._seen: dict[str, float] = {}          # name → last_seen_time
        self._first_seen: dict[str, float] = {}     # name → first_seen_time（出现确认用）
        self._appeared: set[str] = set()            # 已触发 appeared 的人（去重）
        self._gone_since: dict[str, float] = {}     # name → person_left 触发时刻
        self._lost_reported: set[str] = set()       # 已触发 not_found 的人（去重）
        self._lock = threading.Lock()

    def update(self, recognized_names: set[str]) -> list[PresenceEvent]:
        with self._lock:
            return self._update_locked(recognized_names)

    def update_silent(self, recognized_names: set[str]) -> None:
        """运动门控：仅更新时间戳和出现状态，不产生任何事件。

        运动期间忽略人脸消失（头部运动导致短暂丢失属正常现象），
        但继续追踪 seen 时间戳。运动结束后下一次 update() 自然产生该产生的事件。
        """
        with self._lock:
            now = time.monotonic()
            for name in recognized_names:
                if name not in self._seen:
                    self._first_seen[name] = now
                elif (name not in self._appeared
                      and name in self._first_seen
                      and now - self._first_seen[name] > self._appear_threshold):
                    self._appeared.add(name)
                    self._first_seen.pop(name, None)
                self._seen[name] = now
            # 不删除 unseen，不生成事件

    def _update_locked(self, recognized_names: set[str]) -> list[PresenceEvent]:
        now = time.monotonic()
        events: list[PresenceEvent] = []

        for name in recognized_names:
            # 重新出现：清除离开和超时追踪
            if name in self._gone_since:
                self._gone_since.pop(name, None)
                self._lost_reported.discard(name)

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
                    self._gone_since[name] = now

        # 超时追踪：person_left 后 lost_timeout 秒仍未出现
        for name, gone_at in list(self._gone_since.items()):
            if name in self._lost_reported:
                continue
            if now - gone_at > self._lost_timeout:
                events.append(PresenceEvent("person_not_found", name, now))
                self._lost_reported.add(name)
                del self._gone_since[name]

        return events

    def reset(self, recognized_names: set[str]) -> None:
        """Seed state with currently visible faces.

        Called when entering idle after motion — marks these people as
        "already seen and appeared" so head movement during the previous
        command phase doesn't produce false person_left / person_appeared.

        不清除 _gone_since 和 _lost_reported —— 超时追踪不受运动影响。
        """
        with self._lock:
            now = time.monotonic()
            self._seen.clear()
            self._first_seen.clear()
            self._appeared.clear()
            for name in recognized_names:
                self._seen[name] = now
                self._appeared.add(name)
                # 人重新出现了，清除离开/超时状态
                self._gone_since.pop(name, None)
                self._lost_reported.discard(name)
