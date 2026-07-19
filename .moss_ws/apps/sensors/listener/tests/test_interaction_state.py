"""InteractionStateMachine(listener 内部状态机)的离线单测: 迁移表。

原契约③ topic 已撤回, apply 返回新状态字符串(无效迁移返回 None),
seq/心跳/turn_id 字段断言随之删除(turn_id 仍可经 sm.turn_id 观察)。
"""
from interaction_state import InteractionStateMachine


def test_full_conversation_cycle():
    sm = InteractionStateMachine()
    assert sm.state == "idle"

    assert sm.apply("mic_open", turn_id="t1") == "listening"
    assert sm.turn_id == "t1"

    # 说话中保持 listening, 无迁移
    assert sm.apply("speech_started") is None

    assert sm.apply("final") == "thinking"
    assert sm.apply("tts_started") == "speaking"

    # 开麦窗口内 TTS 播完回 listening
    assert sm.apply("tts_ended") == "listening"
    assert sm.turn_id == "t1"

    assert sm.apply("mic_mute") == "idle"
    assert sm.turn_id == ""


def test_tts_ended_outside_turn_goes_idle():
    sm = InteractionStateMachine()
    assert sm.apply("tts_started") == "speaking"
    assert sm.apply("tts_ended") == "idle"


def test_speech_started_promotes_idle_without_mic_key():
    # 无按键部署: speech_started 兜底进 listening
    sm = InteractionStateMachine()
    assert sm.apply("speech_started") == "listening"
    assert sm.turn_id == ""


def test_consecutive_open_open():
    sm = InteractionStateMachine()
    assert sm.apply("mic_open", turn_id="t1") == "listening"
    # 同 turn 重复 open 无迁移
    assert sm.apply("mic_open", turn_id="t1") is None
    # 新 turn 的 open 视为迁移(turn_id 换代)
    assert sm.apply("mic_open", turn_id="t2") == "listening"
    assert sm.turn_id == "t2"


def test_invalid_transitions_return_none():
    sm = InteractionStateMachine()
    assert sm.apply("final") is None          # idle 中无 final
    assert sm.apply("tts_ended") is None      # 没在 speaking
    assert sm.apply("mic_mute") is None       # 已经 idle
    sm.apply("mic_open", turn_id="t1")
    assert sm.apply("final") == "thinking"    # listening -> thinking
    assert sm.apply("final") is None          # thinking 中再 final 无效


def test_interrupt_hook():
    sm = InteractionStateMachine()
    sm.apply("mic_open", turn_id="t1")
    sm.apply("final")
    sm.apply("tts_started")
    assert sm.apply("interrupt") == "interrupted"
    assert sm.turn_id == "t1"
    assert sm.apply("interrupt") is None
    # interrupted 后 mic_open 可重新进入对话
    assert sm.apply("mic_open", turn_id="t2") == "listening"


def _interrupted_sm(turn_id: str = "t1") -> InteractionStateMachine:
    sm = InteractionStateMachine()
    if turn_id:
        sm.apply("mic_open", turn_id=turn_id)
        sm.apply("final")
    sm.apply("tts_started")
    assert sm.apply("interrupt") == "interrupted"
    return sm


def test_interrupted_exit_tts_ended_by_turn():
    # 确认音播完收尾: 开麦窗口内回 listening
    sm = _interrupted_sm()
    assert sm.apply("tts_ended") == "listening"
    assert sm.turn_id == "t1"
    # 窗口外回 idle
    sm = _interrupted_sm(turn_id="")
    assert sm.apply("tts_ended") == "idle"


def test_interrupted_exit_final_to_thinking():
    # 被打断句的 final 照常放行 → thinking
    sm = _interrupted_sm()
    assert sm.apply("final") == "thinking"


def test_interrupted_exit_tts_started_and_mute():
    # 任意态出口回归: 新 TTS 直接进 speaking
    sm = _interrupted_sm()
    assert sm.apply("tts_started") == "speaking"
    # mic_mute 直接回 idle
    sm = _interrupted_sm()
    assert sm.apply("mic_mute") == "idle"
    assert sm.turn_id == ""


def test_barge_in_speech_started_while_speaking():
    # F1 开口让位: speaking 中 speech_started → interrupted
    sm = InteractionStateMachine()
    sm.apply("mic_open", turn_id="t1")
    sm.apply("final")
    assert sm.apply("tts_started") == "speaking"

    assert sm.apply("speech_started") == "interrupted"
    assert sm.turn_id == "t1"


def test_barge_in_full_sequence_to_thinking():
    # 让位全链路态序: interrupted →(poll 检出停声) listening →(说完) thinking
    sm = InteractionStateMachine()
    sm.apply("mic_open", turn_id="t1")
    sm.apply("final")
    sm.apply("tts_started")
    assert sm.apply("speech_started") == "interrupted"
    assert sm.apply("tts_ended") == "listening"
    assert sm.turn_id == "t1"
    assert sm.apply("final") == "thinking"


def test_speech_started_in_listening_still_none():
    # 既有行为回归: listening 中 speech_started 保持无迁移
    sm = InteractionStateMachine()
    sm.apply("mic_open", turn_id="t1")
    assert sm.apply("speech_started") is None


def test_speech_started_in_interrupted_none():
    # 连续插话无重复迁移: 已 interrupted 再 speech_started 无效
    sm = _interrupted_sm()
    assert sm.apply("speech_started") is None
