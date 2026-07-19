"""ContextualVolcengineASR 错误韧性离线单测（volcengine-asr-resilience 第一阶段）。

纯离线、不连网络：monkeypatch ``volcengine_ctx_asr.connect`` 用脚本化假 WebSocket
回放服务端帧，验证三件事：

1. 错误契约：server error / 建连失败永不穿出 ``recognize()``——空 final 收尾，
   pipeline 存活（回归 2026-07-17 故障：_ServerError 穿出杀死 listener）。
2. 真错误码可观测：error 帧按火山真实布局绕读（wheel 偏移错位），日志见真码。
3. 空文本 partial 吞掉不 yield（init 握手假触发 SPEECH_STARTED）；空 final 保留。

第二阶段（真机错误码定案后）：

4. 懒建连：首帧音频到手才 connect；整句无音频则不建连、空 final 收尾（45000081
   空闲超时对策——实测建连后 ~10-15s 不发音频即被服务端断会话）。
5. 尾帧合法空 gzip：wheel ``gzip_compress(b"")`` 短路返回 b"" 而帧头标 GZIP，
   服务端 ungzip EOF 报 45000000；is_last 帧 payload 必须可 ungzip。
6. 降级重连收紧：45000081/45000000 与 context 无关，不再触发去 context 重试；
   其余错误码保留降级兜底。

Run: uv run pytest tests/test_volcengine_resilience.py -v
"""
import asyncio
import gzip
import json
import logging

import numpy as np
import pytest
import websockets

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import volcengine_ctx_asr  # noqa: E402
from volcengine_ctx_asr import (  # noqa: E402
    ContextualVolcengineASR,
    ContextualVolcengineASRConfig,
    _true_server_error,
)
from ghoshell_moss.host.speech.volcengine_asr.protocol import _Protocol  # noqa: E402

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------- 帧构造 --

def _error_frame(code: int, message: dict) -> bytes:
    """火山 error 帧真实布局: header(4) + error_code(4) + payload_size(4) + payload。"""
    payload = json.dumps(message, ensure_ascii=False).encode("utf-8")
    header = _Protocol.get_header(
        _Protocol.SERVER_ERROR_RESPONSE,
        0,
        _Protocol.JSON,
        _Protocol.NO_COMPRESSION,
    )
    return header + code.to_bytes(4, "big") + len(payload).to_bytes(4, "big") + payload


def _result_frame(text: str, definite: bool = False) -> bytes:
    """普通识别结果帧: header(4) + sequence(4) + payload_size(4) + gzip(json)。"""
    payload = {"result": {"text": text, "utterances": [{"definite": definite}]}}
    body = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    header = _Protocol.get_header(
        _Protocol.FULL_SERVER_RESPONSE,
        _Protocol.POS_SEQUENCE,
        _Protocol.JSON,
        _Protocol.GZIP,
    )
    return header + (1).to_bytes(4, "big") + len(body).to_bytes(4, "big") + body


class _FakeWS:
    """脚本化假 WebSocket：recv 按序回放帧，耗尽后正常断连。"""

    def __init__(self, frames: list[bytes]):
        self._frames = list(frames)
        self.sent: list[bytes] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        await asyncio.sleep(0)  # 让 send loop 有机会跑
        if self._frames:
            return self._frames.pop(0)
        raise websockets.exceptions.ConnectionClosedOK(None, None)


def _patch_connect(monkeypatch, ws_per_call: list[_FakeWS]) -> list[_FakeWS]:
    """按调用次序返回预置假连接，记录实际建连次数。"""
    used: list[_FakeWS] = []

    async def fake_connect(config, connection_id=""):
        ws = ws_per_call[len(used)]
        used.append(ws)
        return ws

    monkeypatch.setattr(volcengine_ctx_asr, "connect", fake_connect)
    monkeypatch.setattr(volcengine_ctx_asr, "_CONNECT_FAIL_BACKOFF", 0.0)
    return used


async def _audio(n: int = 2):
    for _ in range(n):
        yield np.zeros(160, dtype=np.int16)
        await asyncio.sleep(0)


async def _collect(asr, audio):
    return [r async for r in asr.recognize(audio)]


def _make_asr(enable_context: bool = True) -> ContextualVolcengineASR:
    return ContextualVolcengineASR(
        config=ContextualVolcengineASRConfig(hotwords=["莫斯"]),
        enable_context=enable_context,
        logger=logging.getLogger("test_vasr"),
    )


# ------------------------------------------------------------ 错误契约 --

async def test_server_error_never_escapes_recognize(monkeypatch):
    """两条连接（带 context + 降级重连）都报 server error：不抛异常，空 final 收尾。

    回归 2026-07-17 故障：降级重连再抛的 _ServerError 穿出 ASR contract，
    整条 pipeline 退出、listener 永久失聪。
    """
    used = _patch_connect(
        monkeypatch,
        [
            _FakeWS([_error_frame(45000001, {"error": "idle timeout"})]),
            _FakeWS([_error_frame(45000002, {"error": "concurrency limit"})]),
        ],
    )
    results = await _collect(_make_asr(), _audio())

    assert len(used) == 2, "带 context 失败后应降级重连一次"
    assert results == [r for r in results if not r.text], "失败路径不应产出文本"
    assert results[-1].is_final and results[-1].text == "", "应以空 final 收尾"


async def test_server_error_without_context_yields_empty_final(monkeypatch):
    """enable_context=False：一条连接失败即丢句，不降级、不抛异常。"""
    used = _patch_connect(
        monkeypatch, [_FakeWS([_error_frame(45000001, {"error": "x"})])]
    )
    results = await _collect(_make_asr(enable_context=False), _audio())

    assert len(used) == 1
    assert results[-1].is_final and results[-1].text == ""


async def test_connect_failure_never_escapes_recognize(monkeypatch):
    """建连失败（网络不可达等）同样丢句不丢 pipeline，对齐 funasr 口径。"""

    async def broken_connect(config, connection_id=""):
        raise OSError("network unreachable")

    monkeypatch.setattr(volcengine_ctx_asr, "connect", broken_connect)
    monkeypatch.setattr(volcengine_ctx_asr, "_CONNECT_FAIL_BACKOFF", 0.0)

    results = await _collect(_make_asr(), _audio())
    assert results[-1].is_final and results[-1].text == ""


# ---------------------------------------------------------- 真错误码 --

async def test_true_server_error_parses_real_layout():
    frame = _error_frame(45000081, {"error": "quota exceeded", "code": 45000081})
    code, msg = _true_server_error(frame)
    assert code == 45000081
    assert json.loads(msg)["error"] == "quota exceeded"


async def test_true_server_error_survives_garbage():
    """残帧不抛异常——可观测代码自己不能成为新的崩溃点。"""
    code, msg = _true_server_error(b"\x00\x01\x02")
    assert isinstance(code, int) and isinstance(msg, str)


async def test_true_error_code_logged(monkeypatch, caplog):
    """日志必须出现火山真实错误码，而非 wheel 错位解出的假码。"""
    _patch_connect(
        monkeypatch,
        [
            _FakeWS([_error_frame(45000081, {"error": "quota exceeded"})]),
            _FakeWS([_error_frame(45000081, {"error": "quota exceeded"})]),
        ],
    )
    with caplog.at_level(logging.ERROR, logger="test_vasr"):
        await _collect(_make_asr(), _audio())

    joined = " ".join(r.getMessage() for r in caplog.records)
    assert "45000081" in joined, "真实错误码应出现在日志里"
    assert "quota exceeded" in joined, "火山错误 JSON 应出现在日志里"


# ------------------------------------------------------ 空 partial 吞掉 --

async def test_empty_partial_swallowed_empty_final_kept(monkeypatch):
    """init 握手空响应不 yield（假触发 SPEECH_STARTED 的源头）；带字 partial 与
    definite final 正常透传。"""
    _patch_connect(
        monkeypatch,
        [
            _FakeWS(
                [
                    _result_frame(""),  # init 握手响应：空文本非 final
                    _result_frame("你好"),
                    _result_frame("你好莫斯", definite=True),
                ]
            )
        ],
    )
    results = await _collect(_make_asr(), _audio())

    assert all(r.text or r.is_final for r in results), "空文本非 final 不应被 yield"
    assert [r.text for r in results] == ["你好", "你好莫斯"]
    assert results[-1].is_final


# ---------------------------------------------------------- 懒建连 --

async def test_lazy_connect_skips_connection_when_no_audio(monkeypatch):
    """整句零音频（上游 mute flush 排空等）：不建连、空 final 收尾。

    45000081 对策的一半：没有音频就不该有云端连接在空耗超时。"""
    used = _patch_connect(monkeypatch, [_FakeWS([])])
    results = await _collect(_make_asr(), _audio(0))

    assert used == [], "零音频不应建立任何连接"
    assert len(results) == 1
    assert results[0].is_final and results[0].text == ""


async def test_lazy_connect_waits_for_first_chunk(monkeypatch):
    """connect 发生在首帧音频到手之后——建连前的等待期不占云端连接。"""
    used = _patch_connect(
        monkeypatch, [_FakeWS([_result_frame("好", definite=True)])]
    )
    connected_before_first_chunk = []

    async def _slow_audio():
        connected_before_first_chunk.append(bool(used))
        yield np.zeros(160, dtype=np.int16)

    results = await _collect(_make_asr(), _slow_audio())

    assert connected_before_first_chunk == [False], "首帧产出前不应已建连"
    assert len(used) == 1
    assert [r.text for r in results] == ["好"]


# ------------------------------------------------------ 尾帧合法 gzip --

async def test_last_frame_payload_is_valid_gzip(monkeypatch):
    """is_last 帧 payload 必须可 ungzip（45000000 回归：wheel gzip_compress(b"")
    短路返回 b""，帧头却标 GZIP，服务端 ungzip EOF 拒帧）。"""
    used = _patch_connect(
        monkeypatch, [_FakeWS([_result_frame("好", definite=True)])]
    )
    await _collect(_make_asr(), _audio())

    # sent[0] 是 init 请求；最后一帧是 is_last 尾帧：header(4)+seq(4)+size(4)+payload
    last = used[0].sent[-1]
    payload = last[12:]
    assert payload, "尾帧 payload 不应为空"
    assert gzip.decompress(payload) == b"", "尾帧应是合法空 gzip"


# ---------------------------------------------------- 降级重连收紧 --

async def test_no_context_retry_for_timeout_and_protocol_codes(monkeypatch):
    """45000081（超时）/45000000（协议）与 context 无关：不降级重连，直接丢句。"""
    for code in (45000081, 45000000):
        used = _patch_connect(
            monkeypatch,
            [
                _FakeWS([_error_frame(code, {"error": "unrelated to context"})]),
                _FakeWS([]),  # 若误触发降级会用到，断言其未被消耗
            ],
        )
        results = await _collect(_make_asr(), _audio())

        assert len(used) == 1, f"code={code} 不应触发降级重连"
        assert results[-1].is_final and results[-1].text == ""
