"""契约③ 交互状态机 — 纯状态迁移逻辑, 无 IO, 可离线单测。

primary listener 是唯一发布者: 它同时握有 mic 按键(契约②)、ASR 事件、
TTS 播放态三路输入, 在源头聚合为单一状态流, 消费方无需重演聚合。

迁移表(非法/无效迁移返回 None, 不发布):

    mic_open        -> listening   (任意态; 记录 turn_id)
    mic_mute        -> idle        (任意态; 清 turn_id)
    speech_started  -> listening   (idle 时兜底进入 —— 无按键部署也有状态流;
                                    listening 中保持, 不重复发布)
    final           -> thinking    (仅 listening 中)
    tts_started     -> speaking    (任意态)
    tts_ended       -> listening   (开麦窗口内) / idle (窗口外)
    interrupt       -> interrupted (F1 打断预留, 本轮无真实触发方)

seq 在每次成功迁移时递增; ``snapshot()`` 供心跳重发当前态, **seq 不变**,
消费方以 seq 去重。
"""
from framework.audio import InteractionStateTopic

__all__ = ["InteractionStateMachine"]


class InteractionStateMachine:
    def __init__(self) -> None:
        self._state: str = "idle"
        self._turn_id: str = ""
        self._seq: int = 0

    @property
    def state(self) -> str:
        return self._state

    @property
    def turn_id(self) -> str:
        return self._turn_id

    def apply(self, trigger: str, turn_id: str = "") -> InteractionStateTopic | None:
        """按迁移表推进状态。成功迁移返回待发布 topic, 无效迁移返回 None。"""
        if trigger == "mic_open":
            if self._state == "listening" and self._turn_id == turn_id:
                return None
            self._turn_id = turn_id
            return self._transition("listening", trigger)
        if trigger == "mic_mute":
            self._turn_id = ""
            if self._state == "idle":
                return None
            return self._transition("idle", trigger)
        if trigger == "speech_started":
            if self._state != "idle":
                return None
            return self._transition("listening", trigger)
        if trigger == "final":
            if self._state != "listening":
                return None
            return self._transition("thinking", trigger)
        if trigger == "tts_started":
            if self._state == "speaking":
                return None
            return self._transition("speaking", trigger)
        if trigger == "tts_ended":
            if self._state != "speaking":
                return None
            target = "listening" if self._turn_id else "idle"
            return self._transition(target, trigger)
        if trigger == "interrupt":
            if self._state == "interrupted":
                return None
            return self._transition("interrupted", trigger)
        return None

    def snapshot(self) -> InteractionStateTopic:
        """心跳: 重发当前态, seq 不变(消费方据此识别为非迁移)。"""
        return InteractionStateTopic(
            state=self._state,
            trigger="heartbeat",
            turn_id=self._turn_id,
            seq=self._seq,
        )

    def _transition(self, state: str, trigger: str) -> InteractionStateTopic:
        self._state = state
        self._seq += 1
        return InteractionStateTopic(
            state=state,
            trigger=trigger,
            turn_id=self._turn_id,
            seq=self._seq,
        )
