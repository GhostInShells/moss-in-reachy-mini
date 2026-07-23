import threading
import time
from dataclasses import dataclass


@dataclass
class PresenceEvent:
    type: str  # "person_appeared" | "person_left" | "person_not_found" | "gesture_<shape>"
    name: str  # 显示名快照（display_label），用于人看的文案
    timestamp: float
    is_known: bool = True  # 是否认识
    face_id: str = ""      # vision_infer 分配的 face_id；手势事件为空


class PresenceDetector:
    """根据视觉 face 判断人物的出现和消失。

    - 熟人连续看到超过 appear_threshold 秒 → person_appeared
    - 陌生人须「持续靠近停留」超过 stranger_appear_threshold 秒 → person_appeared
    - 某 face 消失超过 disappear_threshold 秒 → person_left
    - 同一个 face 只在出现/离开时各触发一次

    以 ``face_id`` 为 key。输入为 ``{face_id: (display_label, is_known)}``。
    """

    def __init__(
        self,
        disappear_threshold: float = 8.0,
        appear_threshold: float = 2.0,
        stranger_appear_threshold: float | None = None,
    ):
        self._disappear_threshold = disappear_threshold
        self._appear_threshold = appear_threshold
        # 陌生人停留门；None 退化为与熟人相同（向后兼容旧行为/旧测试）
        self._stranger_appear_threshold = (
            stranger_appear_threshold if stranger_appear_threshold is not None else appear_threshold
        )
        self._seen: dict[str, float] = {}            # face_id → last_seen_time
        self._first_seen: dict[str, float] = {}      # face_id → first_seen_time
        self._appeared: set[str] = set()             # 已触发 appeared 的 face
        self._is_known: dict[str, bool] = {}         # face_id → 是否认识
        self._label: dict[str, str] = {}             # face_id → 最近显示名快照
        self._lock = threading.Lock()

    def _appear_threshold_for(self, is_known: bool) -> float:
        return self._appear_threshold if is_known else self._stranger_appear_threshold

    @staticmethod
    def _gate_ok(fid: str, is_known: bool, engaged: set[str] | None) -> bool:
        return is_known or engaged is None or fid in engaged

    def update(
        self,
        faces: dict[str, tuple[str, bool]],
        engaged: set[str] | None = None,
    ) -> list[PresenceEvent]:
        """faces: {face_id: (display_label, is_known)}。"""
        with self._lock:
            return self._update_locked(faces, engaged)

    def update_silent(
        self,
        faces: dict[str, tuple[str, bool]],
        engaged: set[str] | None = None,
    ) -> None:
        with self._lock:
            now = time.monotonic()
            for fid, (label, is_known) in faces.items():
                self._record(fid, label, is_known)
                gate_ok = self._gate_ok(fid, is_known, engaged)
                if fid not in self._seen:
                    self._first_seen[fid] = now
                elif not gate_ok:
                    self._first_seen[fid] = now
                elif (fid not in self._appeared
                      and fid in self._first_seen
                      and now - self._first_seen[fid] > self._appear_threshold_for(is_known)):
                    self._appeared.add(fid)
                    self._first_seen.pop(fid, None)
                self._seen[fid] = now

    def resume_after_motion(self) -> None:
        with self._lock:
            now = time.monotonic()
            for fid in self._seen:
                self._seen[fid] = now

    def _record(self, fid: str, label: str, is_known: bool) -> None:
        self._label[fid] = label
        self._is_known[fid] = is_known

    def _update_locked(
        self,
        faces: dict[str, tuple[str, bool]],
        engaged: set[str] | None = None,
    ) -> list[PresenceEvent]:
        now = time.monotonic()
        events: list[PresenceEvent] = []
        present = set(faces.keys())

        for fid, (label, is_known) in faces.items():
            self._record(fid, label, is_known)
            gate_ok = self._gate_ok(fid, is_known, engaged)

            if fid not in self._seen:
                self._first_seen[fid] = now
            elif not gate_ok:
                self._first_seen[fid] = now
            elif fid not in self._appeared:
                first = self._first_seen.get(fid)
                if first is not None and now - first > self._appear_threshold_for(is_known):
                    events.append(PresenceEvent(
                        "person_appeared", label, now,
                        is_known=is_known, face_id=fid,
                    ))
                    self._appeared.add(fid)
                    self._first_seen.pop(fid, None)
            self._seen[fid] = now

        for fid in list(self._seen.keys()):
            if fid not in present:
                self._first_seen.pop(fid, None)
                if now - self._seen[fid] > self._disappear_threshold:
                    del self._seen[fid]
                    self._appeared.discard(fid)
                    events.append(PresenceEvent(
                        "person_left", self._label.get(fid, fid), now,
                        is_known=self._is_known.get(fid, True), face_id=fid,
                    ))

        return events

    def reset(self, faces: dict[str, tuple[str, bool]]) -> None:
        with self._lock:
            now = time.monotonic()
            self._seen.clear()
            self._first_seen.clear()
            self._appeared.clear()
            for fid, (label, is_known) in faces.items():
                self._record(fid, label, is_known)
                self._seen[fid] = now
                self._appeared.add(fid)
