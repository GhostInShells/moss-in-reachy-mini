"""交互状态机 — listener 进程内部实现, 纯状态迁移逻辑, 无 IO, 可离线单测。

**不是总线契约**(原契约③ InteractionStateTopic 已于 2026-07-16 撤回):
耳朵只对外发布物理观测(MicKey/AudioRuntime/Transcript/SpeakingState),
心智状态由 Ghost 层自报(GhostStateTopic, 待有发布者)。本状态机仅剩一个
进程内消费者: backchannel pacer 的状态门(仅 listening 态应和)。

迁移表(非法/无效迁移返回 None):

    mic_open        -> listening   (任意态; 记录 turn_id)
    mic_mute        -> idle        (任意态; 清 turn_id)
    speech_started  -> listening   (idle 时兜底进入 —— 无按键部署也有状态流;
                                    listening 中保持, 返回 None)
                    -> interrupted (speaking 中 —— F1 开口让位; 成因用 trigger
                                    区分: speech_started=让位, interrupt=停下热词)
    final           -> thinking    (listening / interrupted 中 —— 被打断句的
                                    final 照常放行, 慢脑回短确认)
    tts_started     -> speaking    (任意态)
    tts_ended       -> listening (开麦窗口内) / idle (窗口外)
                                    (speaking / interrupted 中 —— 打断后的
                                    确认音播完由此收尾)
    interrupt       -> interrupted (任意态; 基3 fast_command 命中触发)
"""

__all__ = ["InteractionStateMachine"]


class InteractionStateMachine:
    def __init__(self) -> None:
        self._state: str = "idle"
        self._turn_id: str = ""

    @property
    def state(self) -> str:
        return self._state

    @property
    def turn_id(self) -> str:
        return self._turn_id

    def apply(self, trigger: str, turn_id: str = "") -> str | None:
        """按迁移表推进状态。成功迁移返回新状态, 无效迁移返回 None。"""
        if trigger == "mic_open":
            if self._state == "listening" and self._turn_id == turn_id:
                return None
            self._turn_id = turn_id
            return self._transition("listening")
        if trigger == "mic_mute":
            self._turn_id = ""
            if self._state == "idle":
                return None
            return self._transition("idle")
        if trigger == "speech_started":
            # 让位: 播放中开口 → interrupted。inline apply 在首个带字 partial
            # 时刻, 早于抢占停声(+18~22ms)和 100ms poll 的 tts_ended —— 此刻
            # 状态必然还是 speaking, interrupted 在插话瞬间生效(同基3 哲学)。
            if self._state == "speaking":
                return self._transition("interrupted")
            if self._state != "idle":
                return None
            return self._transition("listening")
        if trigger == "final":
            if self._state not in ("listening", "interrupted"):
                return None
            return self._transition("thinking")
        if trigger == "tts_started":
            if self._state == "speaking":
                return None
            return self._transition("speaking")
        if trigger == "tts_ended":
            if self._state not in ("speaking", "interrupted"):
                return None
            return self._transition("listening" if self._turn_id else "idle")
        if trigger == "interrupt":
            if self._state == "interrupted":
                return None
            return self._transition("interrupted")
        return None

    def _transition(self, state: str) -> str:
        self._state = state
        return state
