import threading
import time
from dataclasses import dataclass


@dataclass
class PresenceEvent:
    type: str  # "person_appeared" | "person_left" | "person_not_found" | "gesture_<shape>"
    name: str  # 显示名快照（display_label），用于人看的文案
    timestamp: float
    is_known: bool = True  # 是否认识
    track_id: str = ""     # 稳定视觉 track_id（visual-track-foundation）；手势事件为空


class PresenceDetector:
    """根据视觉 track 判断人物的出现、消失和寻找超时。

    - 连续看到某 track 超过 appear_threshold 秒 → person_appeared
    - 某 track 消失超过 disappear_threshold 秒 → person_left
    - person_left 后 lost_timeout 秒仍未出现 → person_not_found
    - 同一个 track 只在出现/离开/超时时各触发一次

    visual-track-foundation Phase 2：以稳定 ``track_id`` 为 key（不再用显示名）。
    陌生人被识别为已知人时 track_id 不变，因此无需迁移状态——旧的 ``replace_id``
    路径随之删除。输入为 ``{track_id: (display_label, is_known)}``，事件携带
    display_label 快照供文案使用。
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
        self._seen: dict[str, float] = {}            # track_id → last_seen_time
        self._first_seen: dict[str, float] = {}      # track_id → first_seen_time（出现确认用）
        self._appeared: set[str] = set()             # 已触发 appeared 的 track（去重）
        self._gone_since: dict[str, float] = {}      # track_id → person_left 触发时刻
        self._lost_reported: set[str] = set()        # 已触发 not_found 的 track（去重）
        self._is_known: dict[str, bool] = {}         # track_id → 是否认识
        self._label: dict[str, str] = {}             # track_id → 最近显示名快照
        self._lock = threading.Lock()

    def update(self, tracks: dict[str, tuple[str, bool]]) -> list[PresenceEvent]:
        """处理一帧 track 结果。tracks: {track_id: (display_label, is_known)}。"""
        with self._lock:
            return self._update_locked(tracks)

    def update_silent(self, tracks: dict[str, tuple[str, bool]]) -> None:
        """运动门控：仅更新时间戳和出现状态，不产生任何事件。

        运动期间忽略人脸消失（头部运动导致短暂丢失属正常现象），
        但继续追踪 seen 时间戳。运动结束后下一次 update() 自然产生该产生的事件。
        """
        with self._lock:
            now = time.monotonic()
            for tid, (label, is_known) in tracks.items():
                self._record(tid, label, is_known)
                if tid not in self._seen:
                    self._first_seen[tid] = now
                elif (tid not in self._appeared
                      and tid in self._first_seen
                      and now - self._first_seen[tid] > self._appear_threshold):
                    self._appeared.add(tid)
                    self._first_seen.pop(tid, None)
                self._seen[tid] = now
            # 不删除 unseen，不生成事件

    def _record(self, tid: str, label: str, is_known: bool) -> None:
        """记录某 track 的显示名快照与是否认识。"""
        self._label[tid] = label
        self._is_known[tid] = is_known

    def _update_locked(self, tracks: dict[str, tuple[str, bool]]) -> list[PresenceEvent]:
        now = time.monotonic()
        events: list[PresenceEvent] = []
        present = set(tracks.keys())

        for tid, (label, is_known) in tracks.items():
            self._record(tid, label, is_known)
            # 重新出现：清除离开和超时追踪
            if tid in self._gone_since:
                self._gone_since.pop(tid, None)
                self._lost_reported.discard(tid)

            if tid not in self._seen:
                self._first_seen[tid] = now
            elif tid not in self._appeared:
                first = self._first_seen.get(tid)
                if first is not None and now - first > self._appear_threshold:
                    events.append(PresenceEvent(
                        "person_appeared", label, now,
                        is_known=is_known, track_id=tid,
                    ))
                    self._appeared.add(tid)
                    self._first_seen.pop(tid, None)
            self._seen[tid] = now

        for tid in list(self._seen.keys()):
            if tid not in present:
                self._first_seen.pop(tid, None)  # 断连续，重置出现确认
                if now - self._seen[tid] > self._disappear_threshold:
                    del self._seen[tid]
                    self._appeared.discard(tid)
                    events.append(PresenceEvent(
                        "person_left", self._label.get(tid, tid), now,
                        is_known=self._is_known.get(tid, True), track_id=tid,
                    ))
                    self._gone_since[tid] = now

        # 超时追踪：person_left 后 lost_timeout 秒仍未出现
        for tid, gone_at in list(self._gone_since.items()):
            if tid in self._lost_reported:
                continue
            if now - gone_at > self._lost_timeout:
                events.append(PresenceEvent(
                    "person_not_found", self._label.get(tid, tid), now,
                    is_known=self._is_known.get(tid, True), track_id=tid,
                ))
                self._lost_reported.add(tid)
                del self._gone_since[tid]

        return events

    def reset(self, tracks: dict[str, tuple[str, bool]]) -> None:
        """Seed state with currently visible tracks.

        Called when entering idle after motion — marks these tracks as
        "already seen and appeared" so head movement during the previous
        command phase doesn't produce false person_left / person_appeared.

        不清除 _gone_since 和 _lost_reported —— 超时追踪不受运动影响。
        """
        with self._lock:
            now = time.monotonic()
            self._seen.clear()
            self._first_seen.clear()
            self._appeared.clear()
            for tid, (label, is_known) in tracks.items():
                self._record(tid, label, is_known)
                self._seen[tid] = now
                self._appeared.add(tid)
                # track 重新出现了，清除离开/超时状态
                self._gone_since.pop(tid, None)
                self._lost_reported.discard(tid)
