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

错误契约对齐 funasr（volcengine-asr-resilience）：异常永不穿出 ``recognize()``——
任何失败（建连失败 / server error / 降级重连仍失败）都在内部日志报错 + backoff
~1s（防 main.py 重试热转）+ yield 空 final 收尾，丢这一句、pipeline 活着。

连接生命周期（第二阶段，真机错误码定案）：**懒建连**——等第一帧音频到手再
connect + init。火山对不发音频的连接有 packet 等待超时（45000081，实测 ~10-15s），
ptt 按键前 / 对话间隙的零 PCM 期不能挂着云端连接。收尾帧发**合法空 gzip**：wheel
``gzip_compress(b"")`` 对空输入短路返回 ``b""``，帧头却标 GZIP，服务端 ungzip EOF
报 45000000 拒帧。
"""
import asyncio
import gzip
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
    """内部信号：火山返回 server error，携带真错误码供降级决策。"""

    def __init__(self, code: int = -1):
        super().__init__(f"volcengine server error {code}")
        self.code = code


# funasr 同款：识别失败丢句前的 backoff，防 main.py 重试循环热转。
_CONNECT_FAIL_BACKOFF = 1.0

# 已证实与 context 无关的错误码——去 context 降级重试无意义，直接丢句：
# 45000081 packet 等待超时（不发音频 ~10-15s 服务端断会话）；
# 45000000 协议解码失败（曾由空尾帧触发，见 _EMPTY_GZIP）。
# 其余错误码保留降级兜底：corpus schema 来自二手资料，被服务端拒绝时的
# 错误码未知，兜底不能丢。
_NO_CONTEXT_RETRY_CODES = frozenset({45000081, 45000000})

# 收尾帧的合法空 gzip payload（~20 字节）。wheel ``gzip_compress(b"")`` 对空输入
# 短路返回 ``b""``，帧头却标 GZIP，服务端 ungzip EOF 报 45000000 拒帧
#（正常句 final 已到手、无害；降级重连重放路径则被它秒杀）。
_EMPTY_GZIP = gzip.compress(b"")


def _true_server_error(data: bytes) -> tuple[int, str]:
    """按火山 error 帧真实布局解出 ``(真错误码, 错误 JSON)``。

    wheel ``parse_response`` 把 error 帧按普通帧解，偏移错位：真错误码落进
    ``sequence`` 字段，``error_code`` 读到错误 JSON 前 4 字节（证据：日志里的
    ``2065851762 == 0x7B226572 == '{"er'``），真实错误信息全部丢失。wheel 由
    uv sync 管理不改，这里在 app 侧按正确布局重解 raw 帧：
    header(4) + error_code(4) + payload_size(4) + payload。
    """
    code = int.from_bytes(data[4:8], "big", signed=False)
    size = int.from_bytes(data[8:12], "big", signed=False)
    payload = data[12 : 12 + size] if len(data) >= 12 + size else data[12:]
    if data[2] & 0x0F == 0x01:  # gzip compression flag
        try:
            payload = gzip.decompress(payload)
        except Exception:
            pass  # 解压失败就按原样打出来，可观测优先
    return code, payload.decode("utf-8", errors="replace")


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

        # 错误契约（对齐 funasr）：异常永不穿出 recognize()。任何失败——建连
        # 失败、server error、降级重连仍失败——都折算成"丢这一句"：日志报错 +
        # backoff（放这里而非 main.py：失败不抛异常，外面的逐句 try 拦不到，
        # 服务端持续拒绝时会热转）+ 空 final 收尾，pipeline 活着。
        try:
            try:
                async for result in self._recognize_once(_buffering(), with_context):
                    yield result
                return
            except _ServerError as e:
                if not with_context:
                    raise
                if e.code in _NO_CONTEXT_RETRY_CODES:
                    # 超时/协议类错误与 context 无关，去 context 重试无意义
                    # 且重放路径会放大故障——直接丢句。
                    raise

            # 带 context 失败且尚未产出文本：降级为不带 context 重连一次，
            # 重放缓冲的音频。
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
            return
        except _ServerError:
            # 真实错误码/错误 JSON 已由 _receive_loop 打过日志。
            self._logger.error(
                "%s server error persists, dropping this utterance", self._log_prefix
            )
        except Exception:
            self._logger.exception(
                "%s recognition failed, dropping this utterance", self._log_prefix
            )
        await asyncio.sleep(_CONNECT_FAIL_BACKOFF)
        yield ASRResult(text="", is_final=True)

    async def _recognize_once(
        self,
        audio_chunks: AsyncIterable[np.ndarray],
        with_context: bool,
    ) -> AsyncIterable[ASRResult]:
        # 懒建连（45000081 对策）：火山对不发音频的连接有 packet 等待超时
        # （实测 ~10-15s），ptt 按键前 / 对话间隙的零 PCM 期不能挂着云端连接。
        # 先等第一帧音频到手，再 connect + init。
        chunk_iter = audio_chunks.__aiter__()
        try:
            first_chunk = await chunk_iter.__anext__()
        except StopAsyncIteration:
            # 一帧音频都没有（上游 mute flush 排空等），无须建连，空 final 收尾。
            self._logger.info(
                "%s no audio for this utterance, skipping connection", self._log_prefix
            )
            yield ASRResult(text="", is_final=True)
            return

        async def _chained() -> AsyncIterable[np.ndarray]:
            yield first_chunk
            async for chunk in chunk_iter:
                yield chunk

        connection_id = uuid()
        self._logger.info(
            "%s starting recognition (first audio ready), connection=%s, context=%s",
            self._log_prefix,
            connection_id,
            with_context,
        )

        result_queue: asyncio.Queue[Optional[ASRResult]] = asyncio.Queue()
        # [0] 为真错误码；非空即 server error（错误码由 _receive_loop 填入）。
        error_code: list[int] = []
        yielded_text = False

        async with await connect(self._config, connection_id) as ws:
            await ws.send(create_init_request(connection_id, self._config, with_context=with_context))

            send_task = asyncio.create_task(self._send_loop(ws, _chained(), connection_id))
            receive_task = asyncio.create_task(
                self._receive_loop(ws, result_queue, error_code, connection_id)
            )

            try:
                while True:
                    result = await result_queue.get()
                    if result is None:
                        break
                    # 空文本 partial 吞掉不 yield（对齐 funasr 硬规则）：init 握手
                    # 的空响应会在建连瞬间假触发 main.py 的 SPEECH_STARTED（其触发
                    # 不检查文本）。代价是 barge-in 推迟到首个带字 partial（晚几百
                    # ms，funasr 同口径）。空 final 保留——失败路径的收尾信号，
                    # main.py 对空 text final 不发布，无副作用。
                    if not result.text and not result.is_final:
                        continue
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

        # 只在尚未产出任何文本时才把 server error 上抛（携带真错误码，由
        # recognize() 决定是否降级重连）；已经识别出内容后再重连会导致重复识别。
        if error_code and not yielded_text:
            raise _ServerError(error_code[0])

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
            # 收尾帧发合法空 gzip 而非裸 b""：wheel gzip_compress(b"") 短路返回
            # b""，帧头却标 GZIP，服务端 ungzip EOF 报 45000000 拒帧。
            await send_audio(ws, _EMPTY_GZIP, seq, is_last=True)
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
        error_code: list[int],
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
                    # wheel 解 error 帧偏移错位（response.error_code 是错误 JSON
                    # 前 4 字节），按真实布局从 raw 帧重解，真错误码可观测。
                    true_code, true_msg = _true_server_error(
                        data if isinstance(data, bytes) else bytes(data)
                    )
                    self._logger.error(
                        "%s server error: code=%s msg=%s (wheel-misparsed=%s), connection=%s",
                        self._log_prefix,
                        true_code,
                        true_msg[:500],
                        response.error_code,
                        connection_id,
                    )
                    error_code.append(true_code)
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
