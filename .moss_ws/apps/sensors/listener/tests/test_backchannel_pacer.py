"""句中应和单测: _BackchannelPacer 的首触发窗 / 重触发窗 / 状态门 / 重置。"""
import random

from main import _BackchannelPacer


def _pacer(seed: int = 42) -> _BackchannelPacer:
    return _BackchannelPacer(rng=random.Random(seed))


def test_no_fire_before_start():
    p = _pacer()
    assert not p.should_fire(100.0, "listening")


def test_no_fire_before_first_window():
    p = _pacer()
    p.start(0.0)
    assert not p.should_fire(2.9, "listening")


def test_first_fire_within_3_to_5s():
    # 首触发落在 [3, 5]: 3s 前必不触发, 5s 后必触发。
    for seed in range(50):
        p = _pacer(seed)
        p.start(0.0)
        assert not p.should_fire(2.999, "listening")
        p2 = _pacer(seed)
        p2.start(0.0)
        assert p2.should_fire(5.0, "listening")


def test_refire_interval_within_6_to_10s():
    for seed in range(50):
        p = _pacer(seed)
        p.start(0.0)
        assert p.should_fire(5.0, "listening")
        # 重触发窗 [6, 10]: 触发后 6s 内必不再触发, 10s 后必触发。
        assert not p.should_fire(5.0 + 5.999, "listening")
        p2 = _pacer(seed)
        p2.start(0.0)
        assert p2.should_fire(5.0, "listening")
        assert p2.should_fire(5.0 + 10.0, "listening")


def test_count_increments_per_fire():
    p = _pacer()
    p.start(0.0)
    assert p.count == 0
    assert p.should_fire(5.0, "listening")
    assert p.count == 1
    assert p.should_fire(15.0, "listening")
    assert p.count == 2


def test_non_listening_state_blocks_without_advancing_due():
    p = _pacer()
    p.start(0.0)
    # speaking/thinking/interrupted 时不触发, due 不推进 —— 状态恢复后立即补上。
    for state in ("speaking", "thinking", "interrupted", "idle"):
        assert not p.should_fire(5.0, state)
    assert p.should_fire(5.0, "listening")


def test_none_state_treated_as_listening():
    # 单实例(role="")无状态机, state=None 视同 listening。
    p = _pacer()
    p.start(0.0)
    assert p.should_fire(5.0, None)


def test_reset_clears_due_and_count():
    p = _pacer()
    p.start(0.0)
    assert p.should_fire(5.0, "listening")
    p.reset()
    assert p.count == 0
    assert not p.should_fire(100.0, "listening")


def test_start_resets_count_for_new_utterance():
    p = _pacer()
    p.start(0.0)
    assert p.should_fire(5.0, "listening")
    p.start(20.0)
    assert p.count == 0
    assert not p.should_fire(20.0, "listening")
