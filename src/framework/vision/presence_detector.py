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
    """根据视觉 track 判断人物的出现和消失。

    - 熟人连续看到超过 appear_threshold 秒 → person_appeared（即时、宽松）
    - 陌生人须「持续靠近停留」超过 stranger_appear_threshold 秒 → person_appeared
      （更长时长门 + 距离门，见下），滤掉背景里横穿而过的路人
    - 某 track 消失超过 disappear_threshold 秒 → person_left
    - 同一个 track 只在出现/离开时各触发一次

    陌生人双门（时长 + 距离）：陌生人 appeared 太灵敏——路人在画面 2s 就误报。
    机器人真正该注意的是「走近、想互动」的陌生人。因此陌生人需同时满足：
    (1) 人脸够近（``engaged`` 集合由上游按人脸占画面比例算，距离代理）；
    (2) 在「近」的状态下**连续停留** stranger_appear_threshold 秒。
    不满足距离门时停留计时被重置——快速贴近横穿也不会触发。熟人不受距离门约束。
    ``engaged=None`` 表示上游未提供距离信息，退化为「全部视为够近」（向后兼容）。

    「在场」= track 生命周期存活（visible 或 temporarily_lost），由上游
    ``Perceiver`` 喂 ``FaceTracker.lifecycle_snapshot()``，而非本帧是否检测到人脸；
    因此间歇丢帧（转头/逆光/距离）不会误判离开，离开去抖从 track 真正结束起算。

    ``person_not_found`` 不再由本检测器的计时器产生——「找人」已改为
    ghost 用现有头部命令（set_idle/head_move/can_see/branch）自主重新捕获，
    本检测器只报纯事实（appeared/left），不含找人语义。

    visual-track-foundation Phase 2：以稳定 ``track_id`` 为 key（不再用显示名）。
    陌生人被识别为已知人时 track_id 不变，因此无需迁移状态——旧的 ``replace_id``
    路径随之删除。输入为 ``{track_id: (display_label, is_known)}``，事件携带
    display_label 快照供文案使用。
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
        self._seen: dict[str, float] = {}            # track_id → last_seen_time
        self._first_seen: dict[str, float] = {}      # track_id → first_seen_time（出现确认用）
        self._appeared: set[str] = set()             # 已触发 appeared 的 track（去重）
        self._is_known: dict[str, bool] = {}         # track_id → 是否认识
        self._label: dict[str, str] = {}             # track_id → 最近显示名快照
        self._lock = threading.Lock()

    def _appear_threshold_for(self, is_known: bool) -> float:
        return self._appear_threshold if is_known else self._stranger_appear_threshold

    @staticmethod
    def _gate_ok(tid: str, is_known: bool, engaged: set[str] | None) -> bool:
        """距离门：熟人恒过；陌生人须在 engaged（够近）集合内。engaged=None 视为全过。"""
        return is_known or engaged is None or tid in engaged

    def update(
        self,
        tracks: dict[str, tuple[str, bool]],
        engaged: set[str] | None = None,
    ) -> list[PresenceEvent]:
        """处理一帧 track 结果。tracks: {track_id: (display_label, is_known)}。
        engaged: 本帧「够近」的 track_id 集合（距离门，仅约束陌生人）；None 表示不约束。"""
        with self._lock:
            return self._update_locked(tracks, engaged)

    def update_silent(
        self,
        tracks: dict[str, tuple[str, bool]],
        engaged: set[str] | None = None,
    ) -> None:
        """运动门控：仅更新时间戳和出现状态，不产生任何事件。

        运动期间忽略人脸消失（头部运动导致短暂丢失属正常现象），
        但继续追踪 seen 时间戳。运动结束后下一次 update() 自然产生该产生的事件。
        """
        with self._lock:
            now = time.monotonic()
            for tid, (label, is_known) in tracks.items():
                self._record(tid, label, is_known)
                gate_ok = self._gate_ok(tid, is_known, engaged)
                if tid not in self._seen:
                    self._first_seen[tid] = now
                elif not gate_ok:
                    self._first_seen[tid] = now  # 距离门不过，重置停留计时
                elif (tid not in self._appeared
                      and tid in self._first_seen
                      and now - self._first_seen[tid] > self._appear_threshold_for(is_known)):
                    self._appeared.add(tid)
                    self._first_seen.pop(tid, None)
                self._seen[tid] = now
            # 不删除 unseen，不生成事件

    def resume_after_motion(self) -> None:
        """运动结束后把所有在世 track 的消失计时从此刻重新起算。

        运动期间机器人自身转头会把人扫出画面，update_silent 只给「本帧在画面里」的
        track 刷新 _seen；缺席 track 的 _seen 停在运动前。一旦运动门撤除，累积的缺席
        会让下一次 update() 立刻 now - _seen > disappear_threshold 而突刺出假 person_left
        （此时头还没转回来、脸还没被重新检到）。这里把消失计时重置到运动结束时刻，给
        人脸一个重新被检到的宽限窗口（disappear_threshold）；真正离开的人只是延后该阈值
        才判定 left。_appeared / _first_seen 不动，故返回画面的人不会误报 person_appeared。
        """
        with self._lock:
            now = time.monotonic()
            for tid in self._seen:
                self._seen[tid] = now

    def _record(self, tid: str, label: str, is_known: bool) -> None:
        """记录某 track 的显示名快照与是否认识。"""
        self._label[tid] = label
        self._is_known[tid] = is_known

    def _update_locked(
        self,
        tracks: dict[str, tuple[str, bool]],
        engaged: set[str] | None = None,
    ) -> list[PresenceEvent]:
        now = time.monotonic()
        events: list[PresenceEvent] = []
        present = set(tracks.keys())

        for tid, (label, is_known) in tracks.items():
            self._record(tid, label, is_known)
            gate_ok = self._gate_ok(tid, is_known, engaged)

            if tid not in self._seen:
                self._first_seen[tid] = now
            elif not gate_ok:
                # 陌生人不够近：重置停留计时，要求「近」的连续停留才播报
                self._first_seen[tid] = now
            elif tid not in self._appeared:
                first = self._first_seen.get(tid)
                if first is not None and now - first > self._appear_threshold_for(is_known):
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

        return events

    def reset(self, tracks: dict[str, tuple[str, bool]]) -> None:
        """Seed state with currently visible tracks.

        Called when entering idle after motion — marks these tracks as
        "already seen and appeared" so head movement during the previous
        command phase doesn't produce false person_left / person_appeared.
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
