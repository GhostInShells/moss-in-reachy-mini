"""麦克风闸门测试:三态状态机真值表 + is_open 边沿。

mic-key-retirement 后: MicGate 不再发布 MicKeyTopic, 只是 listener 进程内的
状态机。调用方(_gate_loop)在 apply 前后对比 is_open 检测边沿, 触发
gate_open_event / gate_close_event。测试直接验证状态机真值表。
"""
from __future__ import annotations

import logging

from gate import passive, active, ptt_active, MicGate

_logger = logging.getLogger("test.mic_gate")


def _gate(initial_open: bool = False) -> MicGate:
    return MicGate(_logger, initial_open=initial_open)


# -- 初始态(listener.yml mic_mode 声明) --

def test_initial_ptt_is_passive():
    gate = _gate(initial_open=False)
    assert gate.state == passive
    assert not gate.is_open


def test_initial_always_open_is_active():
    gate = _gate(initial_open=True)
    assert gate.state == active
    assert gate.is_open


# -- 真值表迁移 --

def test_open_key_opens_gate_from_passive():
    gate = _gate()
    gate.apply("open_key")
    assert gate.state == active and gate.is_open


def test_mute_key_closes_gate_from_active():
    gate = _gate()
    gate.apply("open_key")
    gate.apply("mute_key")
    assert gate.state == passive and not gate.is_open


def test_ptt_press_in_open_transitions_to_ptt_open():
    """active 态按 PTT: 闸门仍开, 状态切到 ptt_active(松键时用得到)。"""
    gate = _gate()
    gate.apply("open_key")
    gate.apply("ptt_press")
    assert gate.state == ptt_active and gate.is_open


def test_ptt_release_punches_through_always_open():
    """打穿常开: 松开就是静音, 不管麦是谁打开的。"""
    gate = _gate()
    gate.apply("open_key")
    gate.apply("ptt_press")
    gate.apply("ptt_release")
    assert gate.state == passive and not gate.is_open


def test_ptt_cycle_from_passive():
    gate = _gate()
    gate.apply("ptt_press")
    assert gate.state == ptt_active and gate.is_open
    gate.apply("ptt_release")
    assert gate.state == passive and not gate.is_open


def test_open_key_while_open_is_noop_state():
    """active 态再按 open_key: 状态保持 active, 闸门保持开。"""
    gate = _gate()
    gate.apply("open_key")
    gate.apply("open_key")
    assert gate.state == active and gate.is_open


def test_ptt_release_in_passive_is_noop():
    """防御分支: 去重失效时 passive 收 release 原地不动。"""
    gate = _gate()
    gate.apply("ptt_release")
    assert gate.state == passive and not gate.is_open


def test_unknown_command_ignored():
    gate = _gate()
    gate.apply("bogus")
    assert gate.state == passive and not gate.is_open
