"""Listening-feedback decision contract — speaking > listening > thinking > idle, plus the two watermarks.

Same origin as `bodies/avatar/tests/test_mood.py`: the core guards the colors on the sphere,
here we guard the head's pose, but the decision and watermarks are the same set (see the header
of src/voice_pose.py). These assertions guard four things:

1. role split: in the window, `role="user"` = listening; this process's `Speech.on_clause` = speaking;
2. **speaking > listening** — while speaking, the listening side yields (a hard rule, and also
   the gate against "own TTS being picked back up by the body mic");
3. the clause watermark is estimated from character count, and **only stamped when the latest
   sentence changes speaker** — churn from other windows must not renew it (otherwise the
   watermark is refreshed endlessly while speaking and the pose never falls back);
4. thinking holdoff: no flicker between segments, but must fall back after ended.

The watermark seconds are real-device feel parameters; the assertions here only pin behavior
(except the clamping one).
"""

from dataclasses import dataclass

import reachy_node.voice_pose as vp
from reachy_node.voice_pose import VoicePoseEvaluator

# long enough sentence: char count × 4.5 chars/sec hits the 15s clamp.
LONG = "这是一句很长的句子," * 8
SHORT = "嗯。"


@dataclass
class FakeClause:
    role: str = ""
    text: str = ""


@dataclass
class FakeThinking:
    kind: str = ""


class FakeWindow:
    """Window double: `changed_at` is tracked by push, simulating a real window's arrival time."""

    def __init__(self, topics=None, changed_at=0.0):
        self._topics = list(topics or [])
        self._changed_at = changed_at

    def values(self):
        return list(self._topics)

    def changed_at(self):
        return self._changed_at

    def push(self, topic, at):
        self._topics.append(topic)
        self._changed_at = at


def _freeze(monkeypatch, t: float) -> list:
    """Replace time.monotonic in the voice_pose module with a controllable clock, and return that clock."""
    clock = [t]
    monkeypatch.setattr(vp.time, "monotonic", lambda: clock[0])
    return clock


def _evaluator(clause_window=None, thinking_window=None) -> VoicePoseEvaluator:
    return VoicePoseEvaluator(clause_window, thinking_window)


def test_idle_without_any_input(monkeypatch):
    _freeze(monkeypatch, 100.0)
    assert _evaluator().eval() == vp.IDLE


def test_sound_alone_makes_listening(monkeypatch):
    """The sound-level path (onset/hold): must be able to pose even without a clause — onset
    can't wait for the ASR to finalize.

    It fixes two problems measured on the real device: the clause is a finalized event so onset
    is slow; and the gap between two finalized sentences makes the pose drop back to breathing
    mid-sentence (measured over five rounds, holds of 9.2/6.8/8.4/18.4/6.8 s == 1.2+chars/4.5).
    """
    _freeze(monkeypatch, 100.0)
    ev = _evaluator()
    assert ev.eval(sound_active=True) == vp.LISTENING
    assert ev.eval(sound_active=False) == vp.IDLE


def test_speaking_beats_sound(monkeypatch):
    """speaking > listening also holds for sound level — my own voice must not drag me into listening while I speak."""
    _freeze(monkeypatch, 100.0)
    ev = _evaluator()
    ev.note_ghost_clause("我说一句话。", at=100.0)
    assert ev.eval(sound_active=True) == vp.SPEAKING


def test_sound_does_not_extend_the_clause_watermark(monkeypatch):
    """Two accounts are kept separate: sound-level activity does not change the clause watermark (otherwise its expiry would be pushed back indefinitely)."""
    clock = _freeze(monkeypatch, 100.0)
    window = FakeWindow()
    ev = _evaluator(clause_window=window)
    window.push(FakeClause(role="user", text="嗯。"), 100.0)
    hold = vp.clause_hold("嗯。")

    clock[0] = 100.0 + hold - 0.01
    assert ev.eval(sound_active=True) == vp.LISTENING
    clock[0] = 100.0 + hold + 0.01
    assert ev.pending_expiry() is None          # watermark still expires as before
    assert ev.eval(sound_active=False) == vp.IDLE


def test_user_clause_is_listening_then_expires(monkeypatch):
    clock = _freeze(monkeypatch, 100.0)
    window = FakeWindow()
    ev = _evaluator(clause_window=window)

    window.push(FakeClause(role="user", text="你听得见我说话吗"), 100.0)
    assert ev.eval() == vp.LISTENING

    clock[0] = 100.0 + vp.clause_hold("你听得见我说话吗") - 0.01
    assert ev.eval() == vp.LISTENING
    clock[0] = 100.0 + vp.clause_hold("你听得见我说话吗") + 0.01
    assert ev.eval() == vp.IDLE


def test_speaking_beats_listening(monkeypatch):
    """speaking > listening: while my own sentence isn't finished, the listening-side clause must not flip the pose to listening."""
    clock = _freeze(monkeypatch, 100.0)
    window = FakeWindow()
    ev = _evaluator(clause_window=window)

    ev.note_ghost_clause("好。", at=100.0)                  # speaking: short watermark
    window.push(FakeClause(role="user", text=LONG), 100.5)  # listening: long watermark (hits the 15s clamp)
    speak_hold = vp.clause_hold("好。")
    assert vp.clause_hold(LONG) == vp._CLAUSE_HOLD_MAX

    clock[0] = 101.0
    assert ev.eval() == vp.SPEAKING
    # once the speaking watermark passes, the listening one still lives → my turn to listen
    clock[0] = 100.0 + speak_hold + 0.01
    assert ev.eval() == vp.LISTENING
    # only when the listening side also expires do we fall back to idle
    clock[0] = 100.5 + vp.clause_hold(LONG) + 0.01
    assert ev.eval() == vp.IDLE


def test_clause_watermark_is_not_renewed_by_other_window_churn(monkeypatch):
    """The watermark is stamped only when the latest sentence changes speaker — repeated eval must not renew it."""
    clock = _freeze(monkeypatch, 100.0)
    window = FakeWindow()
    ev = _evaluator(clause_window=window)

    window.push(FakeClause(role="user", text="嗯。"), 100.0)
    hold = vp.clause_hold("嗯。")
    for t in (100.0, 100.5, 101.0, 101.4):
        clock[0] = t
        assert ev.eval() == vp.LISTENING
    clock[0] = 100.0 + hold + 0.01
    assert ev.eval() == vp.IDLE


def test_local_ghost_clause_marks_speaking(monkeypatch):
    """The speaking side goes through this process's Speech.on_clause — the watermark must be recorded even without the bus."""
    clock = _freeze(monkeypatch, 100.0)
    ev = _evaluator()
    ev.note_ghost_clause("我说了一句话。", at=100.0)

    clock[0] = 100.2
    assert ev.eval() == vp.SPEAKING
    clock[0] = 100.0 + vp.clause_hold("我说了一句话。") + 0.01
    assert ev.eval() == vp.IDLE


def test_window_ghost_clause_also_marks_speaking(monkeypatch):
    """If elsewhere (the host-side bridge) really emits role=ghost, the window path also recognizes it."""
    clock = _freeze(monkeypatch, 100.0)
    window = FakeWindow()
    ev = _evaluator(clause_window=window)
    window.push(FakeClause(role="ghost", text="你好呀。"), 100.0)
    clock[0] = 100.1
    assert ev.eval() == vp.SPEAKING


def test_thinking_refreshes_while_started_and_releases_on_ended(monkeypatch):
    clock = _freeze(monkeypatch, 100.0)
    window = FakeWindow()
    ev = _evaluator(thinking_window=window)

    window.push(FakeThinking(kind="started"), 100.0)
    clock[0] = 100.0
    assert ev.eval() == vp.THINKING
    # started is still the latest → no flicker between segments (each eval renews the holdoff)
    clock[0] = 110.0
    assert ev.eval() == vp.THINKING

    window.push(FakeThinking(kind="ended"), 110.0)
    assert ev.eval() == vp.THINKING  # still counts as thinking within holdoff
    clock[0] = 110.0 + vp._THINKING_HOLDOFF + 0.01
    assert ev.eval() == vp.IDLE


def test_listening_beats_thinking(monkeypatch):
    clock = _freeze(monkeypatch, 100.0)
    clause_window = FakeWindow()
    thinking_window = FakeWindow()
    ev = _evaluator(clause_window=clause_window, thinking_window=thinking_window)

    thinking_window.push(FakeThinking(kind="started"), 100.0)
    assert ev.eval() == vp.THINKING

    clause_window.push(FakeClause(role="user", text="我说一句"), 100.0)
    clock[0] = 100.0
    assert ev.eval() == vp.LISTENING


def test_unknown_role_is_ignored(monkeypatch):
    clock = _freeze(monkeypatch, 100.0)
    window = FakeWindow()
    ev = _evaluator(clause_window=window)
    window.push(FakeClause(role="", text="谁来着"), 100.0)
    clock[0] = 100.0
    assert ev.eval() == vp.IDLE


def test_pending_expiry_points_at_the_earliest_live_watermark(monkeypatch):
    """The consumer schedules self-wakeups by this time — an early exit or missed scheduling leaves the pose stuck at the last value forever."""
    clock = _freeze(monkeypatch, 100.0)
    window = FakeWindow()
    ev = _evaluator(clause_window=window)
    assert ev.pending_expiry() is None

    ev.note_ghost_clause(LONG, at=100.0)                       # 15s clamp
    window.push(FakeClause(role="user", text="嗯。"), 100.0)    # expires earlier
    ev.eval()
    assert ev.pending_expiry() == 100.0 + vp.clause_hold("嗯。")

    # after it passes, only the speaking-side one remains
    clock[0] = 100.0 + vp.clause_hold("嗯。") + 0.01
    ev.eval()
    assert ev.pending_expiry() == 100.0 + vp._CLAUSE_HOLD_MAX

    clock[0] = 100.0 + vp._CLAUSE_HOLD_MAX + 0.01
    ev.eval()
    assert ev.pending_expiry() is None
