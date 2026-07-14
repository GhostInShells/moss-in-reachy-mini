"""契约③ InteractionStateMachine 的离线单测: 迁移表、seq 单调、心跳同 seq。"""
from interaction_state import InteractionStateMachine


def test_full_conversation_cycle():
    sm = InteractionStateMachine()
    assert sm.state == "idle"

    t = sm.apply("mic_open", turn_id="t1")
    assert t is not None and t.state == "listening" and t.turn_id == "t1" and t.seq == 1

    # 说话中保持 listening, 不重复发布
    assert sm.apply("speech_started") is None

    t = sm.apply("final")
    assert t is not None and t.state == "thinking" and t.seq == 2

    t = sm.apply("tts_started")
    assert t is not None and t.state == "speaking" and t.seq == 3

    # 开麦窗口内 TTS 播完回 listening
    t = sm.apply("tts_ended")
    assert t is not None and t.state == "listening" and t.turn_id == "t1"

    t = sm.apply("mic_mute")
    assert t is not None and t.state == "idle" and t.turn_id == ""


def test_tts_ended_outside_turn_goes_idle():
    sm = InteractionStateMachine()
    t = sm.apply("tts_started")
    assert t is not None and t.state == "speaking"
    t = sm.apply("tts_ended")
    assert t is not None and t.state == "idle"


def test_speech_started_promotes_idle_without_mic_key():
    # 无按键部署: speech_started 兜底进 listening
    sm = InteractionStateMachine()
    t = sm.apply("speech_started")
    assert t is not None and t.state == "listening" and t.turn_id == ""


def test_consecutive_open_open():
    sm = InteractionStateMachine()
    assert sm.apply("mic_open", turn_id="t1") is not None
    # 同 turn 重复 open 不发布
    assert sm.apply("mic_open", turn_id="t1") is None
    # 新 turn 的 open 视为迁移(turn_id 换代)
    t = sm.apply("mic_open", turn_id="t2")
    assert t is not None and t.turn_id == "t2"


def test_invalid_transitions_return_none():
    sm = InteractionStateMachine()
    assert sm.apply("final") is None          # idle 中无 final
    assert sm.apply("tts_ended") is None      # 没在 speaking
    assert sm.apply("mic_mute") is None       # 已经 idle
    sm.apply("mic_open", turn_id="t1")
    assert sm.apply("final") is not None      # listening -> thinking
    assert sm.apply("final") is None          # thinking 中再 final 无效


def test_seq_monotonic_and_heartbeat_same_seq():
    sm = InteractionStateMachine()
    seqs = []
    for trigger, kw in [
        ("mic_open", {"turn_id": "t1"}),
        ("final", {}),
        ("tts_started", {}),
        ("tts_ended", {}),
        ("mic_mute", {}),
    ]:
        topic = sm.apply(trigger, **kw)
        assert topic is not None
        seqs.append(topic.seq)
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)

    hb1 = sm.snapshot()
    hb2 = sm.snapshot()
    assert hb1.seq == hb2.seq == seqs[-1]
    assert hb1.trigger == "heartbeat" and hb1.state == "idle"


def test_interrupt_hook():
    sm = InteractionStateMachine()
    sm.apply("mic_open", turn_id="t1")
    sm.apply("final")
    sm.apply("tts_started")
    t = sm.apply("interrupt")
    assert t is not None and t.state == "interrupted"
    assert sm.apply("interrupt") is None
    # interrupted 后 mic_open 可重新进入对话
    t = sm.apply("mic_open", turn_id="t2")
    assert t is not None and t.state == "listening"
