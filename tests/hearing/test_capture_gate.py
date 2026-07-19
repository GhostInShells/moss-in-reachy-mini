"""麦克风源头闸门测试:三态状态机真值表 + 布尔边沿发布 + 源头丢帧。

真链路口径:MicGate 的发布边界就是 publish 回调(装配方传 matrix.session.topics.pub),
测试直接收回调即为真实边界;GatedRoleAudioTransport 的边界是 Matrix 总线,
用记录 pub_stream_delta 的假 matrix 站在边界外收包。
"""
from __future__ import annotations

import logging

from framework.audio import MicKeyTopic
from framework.hearing.capture.gate import MUTED, OPEN, PTT_OPEN, GatedRoleAudioTransport, MicGate

_logger = logging.getLogger("test.mic_gate")


def _gate(initial_open: bool = False) -> tuple[MicGate, list[MicKeyTopic]]:
    published: list[MicKeyTopic] = []
    return MicGate(published.append, _logger, initial_open=initial_open), published


# -- 初始态(hearing/capture.yml mic_mode 声明, 不发初始事件) --

def test_initial_ptt_is_muted_and_silent():
    gate, published = _gate(initial_open=False)
    assert gate.state == MUTED
    assert not gate.is_open
    assert published == []  # 启动不发初始事件


def test_initial_always_open_is_open_and_silent():
    gate, published = _gate(initial_open=True)
    assert gate.state == OPEN
    assert gate.is_open
    assert published == []  # always_open 等价于"未部署按键", 下游兼容空窗口


# -- 真值表迁移 + 边沿发布 --

def test_open_key_publishes_mic_open_with_new_turn_id():
    gate, published = _gate()
    gate.apply("open_key")
    assert gate.state == OPEN and gate.is_open
    assert [t.event for t in published] == ["mic_open"]
    assert published[0].turn_id  # 闭→开必带新 turn_id


def test_mute_key_publishes_mic_mute_with_current_turn_id():
    gate, published = _gate()
    gate.apply("open_key")
    turn_id = published[0].turn_id
    gate.apply("mute_key")
    assert gate.state == MUTED and not gate.is_open
    assert [t.event for t in published] == ["mic_open", "mic_mute"]
    assert published[1].turn_id == turn_id  # mic_mute 携当前 turn_id


def test_ptt_press_in_open_keeps_turn_id_no_event():
    """turn_id 是"开麦窗口"属性: OPEN 态按 PTT 闸门未变边, 不发事件不换 turn。"""
    gate, published = _gate()
    gate.apply("open_key")
    gate.apply("ptt_press")
    assert gate.state == PTT_OPEN and gate.is_open
    assert len(published) == 1  # 只有最初的 mic_open


def test_ptt_release_punches_through_always_open():
    """打穿常开: 松开就是静音, 不管麦是谁打开的。"""
    gate, published = _gate()
    gate.apply("open_key")
    gate.apply("ptt_press")
    gate.apply("ptt_release")
    assert gate.state == MUTED and not gate.is_open
    assert [t.event for t in published] == ["mic_open", "mic_mute"]


def test_ptt_cycle_from_muted():
    gate, published = _gate()
    gate.apply("ptt_press")
    gate.apply("ptt_release")
    assert gate.state == MUTED
    assert [t.event for t in published] == ["mic_open", "mic_mute"]
    assert published[1].turn_id == published[0].turn_id


def test_turn_id_rotates_per_window():
    gate, published = _gate()
    gate.apply("open_key")
    gate.apply("mute_key")
    gate.apply("open_key")
    opens = [t for t in published if t.event == "mic_open"]
    assert len(opens) == 2
    assert opens[0].turn_id != opens[1].turn_id


def test_open_key_while_open_does_not_republish():
    """mic_open 是 T2-5 onset 锚点, 只在边沿发一条, 不得重发。"""
    gate, published = _gate()
    gate.apply("open_key")
    gate.apply("open_key")
    assert len(published) == 1
    assert published[0].turn_id  # turn_id 也不换


def test_ptt_release_in_muted_is_noop():
    """防御分支: 去重失效时 MUTED 收 release 原地不动, 不发事件。"""
    gate, published = _gate()
    gate.apply("ptt_release")
    assert gate.state == MUTED
    assert published == []


def test_unknown_command_ignored():
    gate, published = _gate()
    gate.apply("bogus")
    assert gate.state == MUTED
    assert published == []


# -- GatedRoleAudioTransport: 静音 = 帧在源头丢弃, 总线零流量 --

class _FakeSession:
    def __init__(self):
        self.deltas: list[tuple[str, bytes]] = []

    def pub_stream_delta(self, key: str, chunk: bytes) -> None:
        self.deltas.append((key, chunk))


class _FakeMatrix:
    logger = None

    def __init__(self):
        self.session = _FakeSession()


def test_gated_transport_drops_pcm_at_source_when_muted():
    gate, _ = _gate(initial_open=False)
    matrix = _FakeMatrix()
    transport = GatedRoleAudioTransport(matrix=matrix, role="primary", gate=gate)

    transport.pub_pcm(b"\x01\x02")
    assert matrix.session.deltas == []  # 静音态无音频进系统, 物理事实

    gate.apply("open_key")
    transport.pub_pcm(b"\x03\x04")
    assert matrix.session.deltas == [("audio/pcm/primary", b"\x03\x04")]

    gate.apply("mute_key")
    transport.pub_pcm(b"\x05\x06")
    assert len(matrix.session.deltas) == 1
