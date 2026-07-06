"""带上下文的火山大模型 ASR（listener app 自包含实现）。

wheel 里的 ``ghoshell_moss.host.speech.volcengine_asr`` 发给火山的初始化请求
写死、不带任何上下文，人名/领域词/机器人名字经常识别错。本模块在 app 内实现一个
``ContextualVolcengineASR``，在 ``request.corpus`` 下注入：

  - ``corpus.context`` —— 内联热词 / 纠错词 / 最近对话（JSON 字符串）
  - ``corpus.boosting_table_id`` —— 控制台预建热词表 ID（可选）

除 init 请求组装外，其余协议逻辑（建连、发音频、收结果、解包）全部复用 wheel 的
``volcengine_asr.protocol`` 公共函数，不改 wheel（wheel 由 uv sync 管理，改了会被覆盖）。

火山 ``corpus.context`` 的精确 schema 来自二手资料、官方文档域名当前不可达，故：
上下文可通过 ``LISTENER_ASR_ENABLE_CONTEXT`` 关闭；带 context 建连若在**尚未产出任何
文本前**收到 server error，会自动**降级为不带 context 重连一次**，保证识别不因 context
格式问题整体挂掉。
"""
import asyncio
import json
import logging
from typing import AsyncIterable, Optional

import numpy as np
import websockets
from ghoshell_common.contracts import LoggerItf
from ghoshell_common.helpers import uuid

from ghoshell_moss.contracts.asr import ASR, ASRResult
from ghoshell_moss.host.speech.volcengine_asr import VolcengineASRConfig
from ghoshell_moss.host.speech.volcengine_asr.protocol import (
    ResponseMessageType,
    connect,
    nparray_to_bytes,
    parse_response,
    send_audio,
)

# 复用 wheel 内部的协议原语来自己拼 init 请求（加 corpus）。
from ghoshell_moss.host.speech.volcengine_asr.protocol import _Protocol

__all__ = ["ContextualVolcengineASR", "ContextualVolcengineASRConfig"]


class ContextualVolcengineASRConfig(VolcengineASRConfig):
    """在 wheel 的火山 ASR 配置上追加上下文字段。

    ``hotwords`` / ``recent_dialogue`` 是动态字段，由 listener 每轮识别前刷新；
    ``correct_words`` / ``boosting_table_id`` 一般静态，启动时配一次。
    """

    hotwords: list[str] = []
    correct_words: dict[str, str] = {}
    boosting_table_id: str = ""
    recent_dialogue: list[str] = []
    # 上限，防 payload 膨胀。热词去重后截断到该数量；context JSON 超长则丢最近对话。
    context_max_hotwords: int = 100
    context_max_chars: int = 2000


def _dedup_keep_order(words: list[str]) -> list[str]:
    """去重并保序，剔除空白。"""
    seen: set[str] = set()
    out: list[str] = []
    for w in words:
        w = (w or "").strip()
        if w and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _build_corpus(cfg: ContextualVolcengineASRConfig) -> dict:
    """把 config 里的热词/纠错词/最近对话组装成火山 request.corpus。

    空上下文时返回 ``{}`` —— 调用方据此决定是否写入 request，保证与原始（无 corpus）
    请求逐字节兼容。
    """
    hotwords = _dedup_keep_order(cfg.hotwords)[: cfg.context_max_hotwords]

    context: dict = {}
    if hotwords:
        context["hotwords"] = [{"word": w} for w in hotwords]
    if cfg.correct_words:
        context["correct_words"] = cfg.correct_words
    # 最近对话：火山 context 主设计给热词/纠错，这里作为附加提示尽力注入；
    # 若被服务端忽略则无害，若被采纳则帮助消歧。JSON 过长时优先丢它。
    if cfg.recent_dialogue:
        context["history"] = list(cfg.recent_dialogue)

    corpus: dict = {}
    if context:
        context_str = json.dumps(context, ensure_ascii=False)
        if len(context_str) > cfg.context_max_chars and "history" in context:
            context.pop("history")
            context_str = json.dumps(context, ensure_ascii=False)
        corpus["context"] = context_str
    if cfg.boosting_table_id:
        corpus["boosting_table_id"] = cfg.boosting_table_id
    return corpus


def create_init_request(
    uid: str, config: ContextualVolcengineASRConfig, *, with_context: bool
) -> bytes:
    """构造带（或不带）corpus 的 full-client 初始化请求。

    与 wheel ``protocol.create_init_request`` 等价，仅在 ``with_context`` 时于
    ``request`` 下追加 ``corpus``。
    """
    request: dict = {
        "model_name": config.model_name,
        "enable_punc": config.enable_punc,
        "end_window_size": config.end_window_size,
        "force_to_speech_time": 1000,
        "show_utterances": True,
    }
    if with_context:
        corpus = _build_corpus(config)
        if corpus:
            request["corpus"] = corpus

    payload = {
        "user": {"uid": uid},
        "audio": {
            "format": "pcm",
            "sample_rate": config.sample_rate,
            "bits": config.bits,
            "channel": config.channel,
            "codec": "raw",
        },
        "request": request,
    }
    payload_bytes = _Protocol.gzip_compress(json.dumps(payload).encode("utf-8"))
    seq_bytes = _Protocol.int_to_bytes(1)
    header = _Protocol.get_header(
        _Protocol.FULL_CLIENT_REQUEST,
        _Protocol.POS_SEQUENCE,
        _Protocol.JSON,
        _Protocol.GZIP,
    )
    payload_size = _Protocol.int_to_bytes(len(payload_bytes))
    return header + seq_bytes + payload_size + payload_bytes


class _ServerError(Exception):
    """内部信号：火山返回 server error，用于触发无 context 降级重连。"""


class ContextualVolcengineASR(ASR):
    """火山大模型 ASR + 上下文注入。每次 recognize 独立建立 WebSocket 连接。"""

    def __init__(
        self,
        config: ContextualVolcengineASRConfig,
        *,
        enable_context: bool = True,
        logger: Optional[LoggerItf] = None,
    ):
        self._config = config
        self._enable_context = enable_context
        self._logger = logger or logging.getLogger("moss")
        self._log_prefix = "[ContextualVolcengineASR]"
        self._closed = False

    def update_context(
        self,
        *,
        hotwords: Optional[list[str]] = None,
        recent_dialogue: Optional[list[str]] = None,
    ) -> None:
        """刷新动态上下文。listener 每轮 recognize 前调用。"""
        if hotwords is not None:
            self._config.hotwords = hotwords
        if recent_dialogue is not None:
            self._config.recent_dialogue = recent_dialogue

    async def recognize(
        self,
        audio_chunks: AsyncIterable[np.ndarray],
    ) -> AsyncIterable[ASRResult]:
        if self._closed:
            raise RuntimeError("ASR is closed")

        with_context = self._enable_context

        # audio_chunks 是一次性生成器；带 context 尝试若要降级重连，需要把音频重放，
        # 故边喂边缓冲这一句。缓冲只在真正触发降级时用到，识别结束即释放。
        buffered: list[np.ndarray] = []

        async def _buffering() -> AsyncIterable[np.ndarray]:
            async for chunk in audio_chunks:
                buffered.append(chunk)
                yield chunk

        try:
            async for result in self._recognize_once(_buffering(), with_context):
                yield result
        except _ServerError:
            if with_context:
                self._logger.warning(
                    "%s server error with context — retrying once WITHOUT context (%d buffered chunks)",
                    self._log_prefix,
                    len(buffered),
                )

                async def _replay() -> AsyncIterable[np.ndarray]:
                    for chunk in buffered:
                        yield chunk

                async for result in self._recognize_once(_replay(), False):
                    yield result
            else:
                # 无 context 仍报错：交给上层兜底，产出空 final 收尾。
                self._logger.error("%s server error without context", self._log_prefix)
                yield ASRResult(text="", is_final=True)

    async def _recognize_once(
        self,
        audio_chunks: AsyncIterable[np.ndarray],
        with_context: bool,
    ) -> AsyncIterable[ASRResult]:
        connection_id = uuid()
        self._logger.info(
            "%s starting recognition, connection=%s, context=%s",
            self._log_prefix,
            connection_id,
            with_context,
        )

        result_queue: asyncio.Queue[Optional[ASRResult]] = asyncio.Queue()
        server_error = asyncio.Event()
        yielded_text = False

        async with await connect(self._config, connection_id) as ws:
            await ws.send(create_init_request(connection_id, self._config, with_context=with_context))

            send_task = asyncio.create_task(self._send_loop(ws, audio_chunks, connection_id))
            receive_task = asyncio.create_task(
                self._receive_loop(ws, result_queue, server_error, connection_id)
            )

            try:
                while True:
                    result = await result_queue.get()
                    if result is None:
                        break
                    yield result
                    if result.text:
                        yielded_text = True
                    if result.is_final:
                        break
            finally:
                send_task.cancel()
                receive_task.cancel()
                for task in (send_task, receive_task):
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

        # 只在尚未产出任何文本时才把 server error 上抛去触发降级重连；
        # 已经识别出内容后再重连会导致重复识别，得不偿失。
        if server_error.is_set() and not yielded_text:
            raise _ServerError()

        self._logger.info(
            "%s recognition done, connection=%s", self._log_prefix, connection_id
        )

    async def _send_loop(
        self,
        ws: websockets.ClientConnection,
        audio_chunks: AsyncIterable[np.ndarray],
        connection_id: str,
    ) -> None:
        seq = 1
        try:
            async for audio in audio_chunks:
                compressed = nparray_to_bytes(audio)
                await send_audio(ws, compressed, seq, is_last=False)
                seq += 1
            await send_audio(ws, b"", seq, is_last=True)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._logger.exception(
                "%s send loop error: %s, connection=%s", self._log_prefix, e, connection_id
            )

    async def _receive_loop(
        self,
        ws: websockets.ClientConnection,
        result_queue: asyncio.Queue[Optional[ASRResult]],
        server_error: asyncio.Event,
        connection_id: str,
    ) -> None:
        try:
            while True:
                try:
                    data = await ws.recv()
                except websockets.exceptions.ConnectionClosed:
                    break
                if not data:
                    continue

                response = parse_response(data)
                if response.message_type == ResponseMessageType.server_error:
                    self._logger.error(
                        "%s server error: %s, connection=%s",
                        self._log_prefix,
                        response.error_code,
                        connection_id,
                    )
                    server_error.set()
                    break
                elif response.message_type == ResponseMessageType.server_ack:
                    continue
                elif response.message_type == ResponseMessageType.full_server_response:
                    result = self._parse_result(response.payload)
                    if result is not None:
                        await result_queue.put(result)
                        if result.is_final:
                            break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._logger.exception(
                "%s receive loop error: %s, connection=%s", self._log_prefix, e, connection_id
            )
        finally:
            await result_queue.put(None)

    def _parse_result(self, payload: str) -> Optional[ASRResult]:
        try:
            data = json.loads(payload)
            text = data.get("result", {}).get("text", "")
            utterances = data.get("result", {}).get("utterances", [])
            is_final = any(bool(u.get("definite", False)) for u in utterances)
            return ASRResult(text=text, is_final=is_final)
        except Exception as e:
            self._logger.warning(
                "%s failed to parse result: %s, payload=%s",
                self._log_prefix,
                e,
                payload[:200],
            )
            return None

    async def close(self) -> None:
        self._closed = True
        self._logger.info("%s closed", self._log_prefix)
