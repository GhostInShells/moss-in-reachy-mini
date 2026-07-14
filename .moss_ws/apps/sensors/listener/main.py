"""Listener App — ASR consumer (multi backend).

Consumes PCM stream from audio_capture, feeds it to an ASR backend, publishes
SpeechTopic on final recognition, emits AudioSignal to mindflow.

T2 双通道合并版: 一个进程内按 LISTENER_ROLES(默认 "primary,ambient")跑多条
识别 pipeline, 各自订阅 audio/pcm/{role}; ECAPA 声纹模型全进程共享一份(embed
加锁串行), 匿名聚类仍按通道独立(每 pipeline 一个 SpeakerIdentityService)。

The backend is selected at startup by ``LISTENER_ASR_BACKEND``:
  - ``volcengine`` (default) — cloud streaming ASR.
  - ``qwen``                 — on-device Qwen3-ASR (energy-VAD segmentation).
  - ``funasr``               — self-hosted Fun-ASR-Nano streaming WS (LAN).

All implement ``ghoshell_moss.contracts.asr.ASR``, so everything below the
backend construction is backend-agnostic: TTS gating, speaker attribution and
signal emission are shared.

Usage:
    moss apps test sensors/listener
    LISTENER_ASR_BACKEND=qwen moss apps test sensors/listener
    LISTENER_ASR_BACKEND=funasr moss apps test sensors/listener
"""
import asyncio
import logging
import math
import os
import threading
import time
from collections.abc import AsyncIterable

import dotenv
import numpy as np

dotenv.load_dotenv()
from scipy import signal

from ghoshell_moss.contracts.asr import ASR, ASRResult
from ghoshell_moss.contracts.audio import (
    AudioCaptureConfig,
    AudioChunk,
)
from ghoshell_moss.core.mindflow.audio_signal import AudioAction, AudioSignal
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.topics.audio import AudioRuntimeTopic, SpeechTopic
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.miniaudio_capture import MiniAudioCaptureSource
from ghoshell_moss.message import Message
from ghoshell_moss.core.blueprint.mindflow import Signal, Priority, unique_id

from volcengine_ctx_asr import ContextualVolcengineASR, ContextualVolcengineASRConfig
from interaction_state import InteractionStateMachine

from framework.audio import (
    AUDIO_ROLES,
    MicKeyTopic,
    MicLevelTopic,
    RoleAudioTransport,
    SpeakingStateTopic,
    TranscriptTopic,
)

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.speaker import (
    NullEmbeddingBackend,
    RecognizerVoiceprintRepository,
    SpeakerEmbeddingBackend,
    SpeakerIdentityService,
    UtteranceAudio,
    VoiceRecognizer,
)

# ASR 期望的采样率 (16kHz 是语音识别的行业标准)
_ASR_SAMPLE_RATE = 16000


def _pipeline_stale_seconds(role: str) -> float:
    """发给 mindflow 的 ASR signal 保鲜期(秒), 按 role 取值。

    LISTENER_SIGNAL_STALE_SECONDS_{ROLE} > LISTENER_SIGNAL_STALE_SECONDS > role 默认。
    primary 默认 3.0 —— 被高优事件压制后堆积的旧语音超期即丢, 避免占用解除后
    积压的旧语音挨个回放去打扰大脑。ambient 默认 300 —— ambient FINAL 只入
    buffer 等下一个 primary impulse 合并进脑, 信号存活必须分钟级, 否则观众话
    在合并前就过期(原 listener_ambient 薄壳的 setdefault=300)。
    """
    v = os.environ.get(f"LISTENER_SIGNAL_STALE_SECONDS_{role.upper()}") if role else None
    if v is None:
        v = os.environ.get("LISTENER_SIGNAL_STALE_SECONDS")
    if v is None:
        v = "300" if role == "ambient" else "3.0"
    return float(v)

# 声纹归属(ECAPA)最多等这么久(秒)。ECAPA 偶发的慢推理不应阻塞
# SpeechTopic 发布 —— 超时就略过归属,speaker 退为 unknown。
_SPEAKER_ATTRIBUTION_TIMEOUT = float(
    os.environ.get("LISTENER_SPEAKER_ATTRIBUTION_TIMEOUT", "0.5")
)

# -- volcengine ASR 上下文注入(仅 volcengine 后端) --
# 携带热词/人名/最近对话给火山大模型 ASR,降低人名、领域词、机器人名字的识别误差。
# LISTENER_ASR_ENABLE_CONTEXT=0 关闭(回退为不带 corpus 的原始请求)。
_ASR_ENABLE_CONTEXT = os.environ.get("LISTENER_ASR_ENABLE_CONTEXT", "1") != "0"
# 逗号分隔的静态热词/领域词,机器人自己的名字也放这里。
_ASR_STATIC_HOTWORDS = [
    w.strip() for w in os.environ.get("LISTENER_ASR_HOTWORDS", "").split(",") if w.strip()
]
# T2-6: 项目术语默认热词——防 "moss→mos/most"、"莫斯→陌生" 类劣化。
# 启动时与已注册人名合并成默认热词表, funasr/volcengine 两后端共用。
_PROJECT_HOTWORDS = ["莫斯", "幽灵", "MOSS", "Reachy", "Ghost", "CTML"]
# 每轮识别前从 SpeechTopic window 取最近几句对话拼进 context 帮助消歧。0 表示不带对话。
_ASR_CONTEXT_TURNS = int(os.environ.get("LISTENER_ASR_CONTEXT_TURNS", "4"))
# 可选:火山控制台预建热词表 ID。
_ASR_BOOSTING_TABLE_ID = os.environ.get("LISTENER_ASR_BOOSTING_TABLE_ID", "")

# -- T2-5 压制开放麦 --
# primary started 事件的回溯 onset 补偿(秒): 流式 ASR 首个 partial 比真实开口
# 晚 ~1s, 非对话态首句(无 mic_open 锚点)把区间起点往前扩这么多。
_SUPPRESS_LEAD = float(os.environ.get("LISTENER_SUPPRESS_LEAD", "1.0"))

# -- T3 契约① 能量电平 --
# MicLevelTopic 的最小发布间隔(秒), ~10Hz。
_MIC_LEVEL_INTERVAL = 0.1


def _resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """重采样音频到目标采样率。使用 scipy.signal.resample_poly 保证质量。"""
    if orig_sr == target_sr:
        return samples
    # 44100 -> 16000: up=160, down=441
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return signal.resample_poly(samples.astype(np.float32), up, down).astype(np.int16)


async def _audio_generator(
    consumer,
    orig_sr: int,
    target_sr: int,
    runtime_window,
    abort_event: asyncio.Event,
    logger: logging.Logger,
    utterance_chunks: list[np.ndarray] | None = None,
    mic_window=None,
    on_chunk=None,
) -> AsyncIterable[np.ndarray]:
    """Yield resampled np.ndarray samples from AudioSequentialConsumer.

    Uses an internal asyncio.Queue buffer so that ``aclose()`` (called when
    ``asr.recognize()`` finishes) does NOT reach ``consumer.__anext__()``
    and silently drop a chunk.

    Monitors TTS playback state in real time. If TTS starts speaking mid-feed,
    sets ``abort_event`` and stops yielding so ASR receives an early EOF.

    契约② mic_mute 的语义不同于 TTS abort：mute = "我说完了/去对观众说了"，
    停止喂音频（EOF）让 ASR 用已有音频**强制锁 final、照常派发**（不设
    abort_event，结果不丢）——在途 utterance 的 flush 出口。

    When *utterance_chunks* is given, each yielded 16kHz int16 chunk is also
    appended to it so the caller can reconstruct the full utterance audio for
    speaker attribution.
    """
    # Unbounded queue: pump must never block on put(), otherwise cancellation
    # can land inside put() and the None sentinel never reaches the reader.
    buffer: asyncio.Queue[AudioChunk | None] = asyncio.Queue()

    async def _pump() -> None:
        """Read from consumer into buffer. Stops on TTS/mute or cancellation."""
        try:
            async for chunk in consumer:
                if _is_tts_playing(runtime_window, logger):
                    logger.info("TTS started during pump, aborting")
                    abort_event.set()
                    break
                if _mic_muted(mic_window):
                    logger.info("mic_mute during pump — flushing utterance (EOF to ASR)")
                    break
                buffer.put_nowait(chunk)
                if on_chunk is not None:
                    on_chunk(chunk)
        except asyncio.CancelledError:
            pass
        finally:
            # Sentinel so the generator side exits cleanly.
            # put_nowait is used so cancellation cannot intercept us.
            buffer.put_nowait(None)

    pump_task = asyncio.create_task(_pump())
    try:
        while True:
            chunk = await buffer.get()
            if chunk is None:
                break
            resampled = _resample_audio(chunk.samples, orig_sr, target_sr)
            if utterance_chunks is not None:
                utterance_chunks.append(resampled)
            yield resampled
    finally:
        pump_task.cancel()
        try:
            await pump_task
        except asyncio.CancelledError:
            pass


async def _iter_with_silence_timeout(
    agen,
    logger: logging.Logger,
    patience: float = 5.0,
) -> AsyncIterable:
    """Wrap an async generator with a silence timeout.

    After the first non-empty result, if no subsequent non-empty result
    arrives within *patience* seconds, the iteration stops.  Empty-text
    results (server keep-alive / VAD status) do NOT reset the timer.

    If the server never sends ``is_final=True`` before the timeout fires,
    this wrapper synthesizes a final result from the last partial text.
    Without this, the utterance is silently lost — no SpeechTopic published,
    no SPEECH_FINAL emitted — and the next recognition loop starts fresh.
    """
    timeout = None  # No timeout on first iteration (wait for speech)
    last_result: ASRResult | None = None
    try:
        while True:
            try:
                if timeout is not None:
                    result = await asyncio.wait_for(agen.__anext__(), timeout=timeout)
                else:
                    result = await agen.__anext__()
                if result.text:
                    last_result = result
                    timeout = patience
                yield result
            except asyncio.TimeoutError:
                logger.info("ASR silence timeout after %.1fs, finalizing", patience)
                if last_result is not None and not last_result.is_final:
                    logger.info(
                        "Server never sent is_final=True — synthesizing from last partial: %s",
                        last_result.text,
                    )
                    yield ASRResult(text=last_result.text, is_final=True)
                break
            except StopAsyncIteration:
                if last_result is not None and not last_result.is_final:
                    logger.info(
                        "ASR stream ended without is_final=True — synthesizing from last partial: %s",
                        last_result.text,
                    )
                    yield ASRResult(text=last_result.text, is_final=True)
                break
    finally:
        await agen.aclose()


async def _drain_consumer(consumer, timeout: float = 0.1, max_chunks: int = 5) -> int:
    """Discard queued audio chunks to clear TTS residue.

    Limits both timeout-per-read and total chunks to avoid draining user speech.
    Returns the number of chunks drained.
    """
    drained = 0
    while drained < max_chunks:
        try:
            await asyncio.wait_for(consumer.__anext__(), timeout=timeout)
            drained += 1
        except asyncio.TimeoutError:
            break
        except StopAsyncIteration:
            break
    return drained


class _RolePrefixLogger(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return f"[{self.extra['role']}] {msg}", kwargs


def _parse_roles() -> list[str]:
    """解析本进程要跑的识别 role 列表。

    LISTENER_ROLES(逗号分隔) > legacy LISTENER_ROLE(单 role) > 默认双通道。
    解析结果为空(显式设了空串)退回 [""] = 传统单实例(订阅 audio/pcm 无后缀)。
    须与 audio_capture 侧的 AUDIO_CAPTURE_ROLES 对应。
    """
    raw = os.environ.get("LISTENER_ROLES")
    if raw is None:
        raw = os.environ.get("LISTENER_ROLE")
    if raw is None:
        raw = "primary,ambient"
    roles: list[str] = []
    for part in raw.split(","):
        r = part.strip().lower()
        if r in roles:
            continue
        if r not in AUDIO_ROLES:
            raise ValueError(f"unknown listener role {r!r}, expected one of {AUDIO_ROLES}")
        if r:
            roles.append(r)
    return roles or [""]


class _SerializedEmbeddingBackend(SpeakerEmbeddingBackend):
    """embed 加锁串行的包装: 双 pipeline 经 asyncio.to_thread 并发调声纹归属,
    而 torch 模块不保证并发安全 —— 竞争发生在 worker 线程间, 故用 threading.Lock。
    """

    def __init__(self, delegate: SpeakerEmbeddingBackend):
        self._delegate = delegate
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        return self._delegate.dim

    def embed(self, utterance: UtteranceAudio):
        with self._lock:
            return self._delegate.embed(utterance)


def _is_tts_playing(runtime_window, logger: logging.Logger | None = None) -> bool:
    """检查 TTS 扬声器是否正在播放中。

    AudioRuntimeTopic 是状态快照。从最新往最旧查，找到 speaker
    的最新状态即可；旧的状态可能已被 running=False 覆盖。

    环境变量 ``LISTENER_DISABLE_TTS_GATE=1`` 可关闭此门控，
    用于需要 ASR 与 TTS 同时工作的调试或特殊场景。
    """
    if os.environ.get("LISTENER_DISABLE_TTS_GATE") == "1":
        return False
    for topic in reversed(runtime_window.values()):
        if topic.device_name == "speaker":
            if logger and topic.running:
                logger.info("TTS gate: speaker running=%s (window size=%d)", topic.running, len(runtime_window))
            return topic.running
    return False


def _speaker_running(runtime_window) -> bool:
    """契约③ 专用 TTS 播放态: 与 _is_tts_playing 不同, 不受
    LISTENER_DISABLE_TTS_GATE 影响 —— primary 平时就是 gate-disabled 跑的,
    但状态机仍需要真实的 TTS 边沿。"""
    for topic in reversed(runtime_window.values()):
        if topic.device_name == "speaker":
            return topic.running
    return False


def _current_turn_id(mic_window) -> str:
    """契约② 当前开麦窗口 ID: 最新按键为 mic_open 时取其 turn_id, 否则空。"""
    if mic_window is None:
        return ""
    values = mic_window.values()
    if values and values[-1].event == "mic_open":
        return values[-1].turn_id
    return ""


def _pub_interaction(transport, logger, topic) -> None:
    """发布契约③ 状态迁移(None = 无效迁移, 静默跳过)。"""
    if topic is None:
        return
    transport.pub_topic(topic)
    logger.info(
        "契约③ interaction state -> %s (trigger=%s seq=%d)",
        topic.state, topic.trigger, topic.seq,
    )


async def _interaction_state_loop(
    sm: InteractionStateMachine,
    transport,
    mic_window,
    runtime_window,
    logger,
) -> None:
    """契约③ 边沿检测 + 心跳(100ms tick)。

    mic 按键与 TTS 播放态在此聚合; ASR final 在识别主循环里直接 apply
    (那里才知道 final 落定时刻)。心跳同 seq 重发当前态, 供迟到订阅者对齐。
    """
    heartbeat = float(os.environ.get("INTERACTION_STATE_HEARTBEAT", "5.0"))
    last_mic_ts = 0.0
    last_speaker = _speaker_running(runtime_window)
    next_heartbeat = time.time() + heartbeat
    while True:
        if mic_window is not None:
            for topic in mic_window.values():
                if topic.ts > last_mic_ts:
                    last_mic_ts = topic.ts
                    _pub_interaction(
                        transport, logger, sm.apply(topic.event, turn_id=topic.turn_id)
                    )
        speaker = _speaker_running(runtime_window)
        if speaker != last_speaker:
            last_speaker = speaker
            _pub_interaction(
                transport, logger, sm.apply("tts_started" if speaker else "tts_ended")
            )
        if time.time() >= next_heartbeat:
            transport.pub_topic(sm.snapshot())
            next_heartbeat = time.time() + heartbeat
        await asyncio.sleep(0.1)


def _mic_muted(mic_window) -> bool:
    """契约② 逻辑静音闸门：最新按键事件为 mic_mute 即闸门关闭（丢弃 PCM）。

    私有麦物理常开（Mic Air 无可读硬件静音），"静音态无音频进系统"由本闸门
    等价实现。窗口空（还没有任何按键事件）= 闸门开——无 HID/stub 发布者时
    行为与没有闸门完全一致。mic_window=None（非 primary 实例或闸门被关）恒开。
    """
    if mic_window is None:
        return False
    values = mic_window.values()
    if not values:
        return False
    return values[-1].event == "mic_mute"


def _overlaps_primary_speech(state_window, start_ts: float, end_ts: float) -> str:
    """T2-5: [start_ts, end_ts] 与 primary 任一说话区间重叠则返回其 utterance_id。

    从 SpeakingStateTopic window 重建区间: started 开窗(ts 已是回溯 onset),
    ended 关窗; 只有 started 没有 ended = primary 这句还在说, 区间开放。
    窗口空 = 不压制(未部署 primary 或它还没说过话)。
    """
    intervals: dict[str, list[float]] = {}
    for topic in state_window.values():
        if topic.state == "started":
            intervals[topic.utterance_id] = [topic.ts, float("inf")]
        elif topic.utterance_id in intervals:
            intervals[topic.utterance_id][1] = topic.ts
    for utt_id, (p_start, p_end) in intervals.items():
        if start_ts < p_end and p_start < end_ts:
            return utt_id
    return ""


async def main(matrix: Matrix) -> None:
    base_logger = matrix.logger or logging.getLogger("moss.listener")
    base_logger.info("Listener app starting")

    roles = _parse_roles()

    # -- identity(人名解析), 各 pipeline 只读共享 --
    # 持久声纹识别(person:)：从 identity 库只读加载离线录入的声纹。
    # 声纹由 `scripts.enroll_voice` 离线写盘，listener 运行时只 match，从不写入。
    # VoiceRecognizer 启动遍历 persons.jsonl(enabled) 读 embeddings/voice_ecapa.json；
    # 库里没有声纹则 match 恒空，自然只出匿名 cluster。
    identity_storage = matrix.workspace.runtime().sub_storage("identity")
    person_registry = PersonRegistry(identity_storage)
    profile_store = ProfileStore(identity_storage)
    voice_recognizer = VoiceRecognizer(identity_storage, person_registry)
    identity_service = IdentityService(profile_store, [voice_recognizer], person_registry)

    # T2-6: 默认热词 = 已注册人名 + 项目术语 + LISTENER_ASR_HOTWORDS 补充,
    # 去重保序。各 pipeline per-connection 下发同一份。
    static_hotwords: list[str] = []
    for ref in person_registry.list(enabled_only=True):
        name = identity_service.resolve_name(ref.person_id)
        if name:
            static_hotwords.append(name)
    static_hotwords.extend(_PROJECT_HOTWORDS)
    static_hotwords.extend(_ASR_STATIC_HOTWORDS)
    static_hotwords = list(dict.fromkeys(static_hotwords))
    base_logger.info(
        "Default hotwords (%d): %s", len(static_hotwords), ", ".join(static_hotwords)
    )

    # -- speaker attribution (ECAPA 声纹): 全进程只加载一份 --
    # 重模型(~235MB)启动时加载一次, app 合并(5→3)后双 role pipeline 共享;
    # 权重落在 workspace 的 runtime/models/speaker 下(经 Workspace 抽象路由,
    # 不硬编码裸路径),本地优先离线加载。加载失败则优雅降级为
    # NullEmbeddingBackend,listener 仍正常出 ASR,speaker_id 退为 unknown。
    speaker_model_dir = (
        matrix.workspace.runtime().sub_storage("models").sub_storage("speaker").abspath()
    )
    try:
        from framework.speaker.ecapa_backend import EcapaEmbeddingBackend

        speaker_backend: SpeakerEmbeddingBackend = await asyncio.to_thread(
            EcapaEmbeddingBackend, model_dir=str(speaker_model_dir)
        )
        base_logger.info("ECAPA speaker backend loaded")
    except Exception:
        base_logger.exception("ECAPA unavailable — speaker attribution falls back to unknown")
        speaker_backend = NullEmbeddingBackend()
    shared_backend = _SerializedEmbeddingBackend(speaker_backend)
    voiceprint_repo = RecognizerVoiceprintRepository(
        voice_recognizer, identity_service.resolve_name
    )

    # 每 role 一个 SpeakerIdentityService(各自 session_id): 匿名 cluster 按通道
    # 独立聚类, 与合并前双进程语义一致; embedding backend 共享同一份。
    # 一条 pipeline 崩溃只结束自己(pipeline 内已兜 Exception), 不拖死其他。
    await asyncio.gather(
        *(
            run_pipeline(
                matrix=matrix,
                role=role,
                logger=(_RolePrefixLogger(base_logger, {"role": role}) if role else base_logger),
                stale_seconds=_pipeline_stale_seconds(role),
                speaker_service=SpeakerIdentityService(
                    shared_backend, repo=voiceprint_repo, session_id=unique_id()
                ),
                static_hotwords=static_hotwords,
            )
            for role in roles
        ),
        return_exceptions=True,
    )
    base_logger.info("Listener app stopped")


async def run_pipeline(
    *,
    matrix: Matrix,
    role: str,
    logger,
    stale_seconds: float,
    speaker_service: SpeakerIdentityService,
    static_hotwords: list[str],
) -> None:
    """一条 role pipeline: 订阅 audio/pcm/{role} → ASR → SpeechTopic/AudioSignal。

    role 条件行为与合并前的双进程完全一致: primary 才有 mic 闸门/契约③/契约①
    发布与 SpeakingState 广播, ambient 才有 T2-5 压制与匿名观众命名。
    """
    # -- transport & source (consumer only, do not start capture) --
    transport: AudioTransport = RoleAudioTransport(matrix=matrix, role=role)
    if role:
        logger.info("Listener role=%s (subscribing audio/pcm/%s)", role, role)
    capture_config = AudioCaptureConfig()
    source = MiniAudioCaptureSource(transport=transport, config=capture_config)
    consumer = source.new_sequential_consumer(max_queue_frames=128)
    await consumer.start()
    logger.info("Audio sequential consumer started")

    # -- Subscribe to AudioRuntimeTopic for TTS gating --
    runtime_window = transport.topic_window(AudioRuntimeTopic, max_size=10)
    logger.info("Subscribed to AudioRuntimeTopic window for TTS gating")

    # -- 契约②: 私有麦按键事件 → 逻辑静音闸门(仅 primary 实例) --
    # 发布者: sensors/mic_key stub(真机换翻页笔 HID 直读)。无事件时闸门恒开,
    # 部署无按键硬件也零影响。LISTENER_MIC_GATE=0 显式关闭。
    mic_window = None
    if role == "primary" and os.environ.get("LISTENER_MIC_GATE") != "0":
        mic_window = transport.topic_window(MicKeyTopic, max_size=10)
        logger.info("Subscribed to MicKeyTopic window for logical mute gate")

    # -- T2-5: 压制开放麦 —— 主讲同一句话双通道去重 --
    # primary 每个 utterance 发 started/ended 状态; ambient 订阅重建说话区间,
    # 自己的 final 与区间重叠即整句丢弃(结果级, ASR 照跑不动音频流)。
    # LISTENER_SUPPRESS_PRIMARY=0 关闭(ambient 侧)。
    speaking_window = None
    if role == "ambient" and os.environ.get("LISTENER_SUPPRESS_PRIMARY") != "0":
        speaking_window = transport.topic_window(SpeakingStateTopic, max_size=20)
        logger.info("Subscribed to SpeakingStateTopic window for primary-speech suppression")

    # -- T3 契约③: 交互状态机(仅 primary 实例发布单一状态流) --
    # mic/TTS 边沿由 100ms loop 聚合; ASR final 在识别主循环里直接 apply。
    interaction_sm = None
    interaction_task = None
    if role == "primary":
        interaction_sm = InteractionStateMachine()
        interaction_task = asyncio.create_task(
            _interaction_state_loop(interaction_sm, transport, mic_window, runtime_window, logger)
        )
        logger.info("契约③ interaction state machine started")

    # -- T3 契约①: 逐字稿上屏(primary/单实例)。LISTENER_PUBLISH_PARTIALS=0 关闭。 --
    publish_transcripts = (
        role in ("", "primary") and os.environ.get("LISTENER_PUBLISH_PARTIALS") != "0"
    )

    # -- T3 契约①: ~10Hz 麦克风能量电平(primary/单实例)。LISTENER_MIC_LEVEL=0 关闭。 --
    # 挂在 _audio_generator 的 on_chunk 上: 只在识别喂音频期间(开麦且未静音)发布,
    # rms_db 采集端已算好, 零额外计算。
    mic_level_enabled = (
        role in ("", "primary") and os.environ.get("LISTENER_MIC_LEVEL") != "0"
    )
    last_mic_level_ts = 0.0

    def _publish_mic_level(chunk: AudioChunk) -> None:
        nonlocal last_mic_level_ts
        now = time.time()
        if now - last_mic_level_ts < _MIC_LEVEL_INTERVAL:
            return
        last_mic_level_ts = now
        transport.pub_topic(
            MicLevelTopic(rms_db=chunk.meta.rms_db, turn_id=_current_turn_id(mic_window))
        )

    # -- ASR backend selection (all implement the ASR contract) --
    # LISTENER_ASR_BACKEND=volcengine (default, cloud streaming)
    #   | qwen (on-device batch) | funasr (LAN streaming WS).
    backend = os.environ.get("LISTENER_ASR_BACKEND", "volcengine").strip().lower()
    # volcengine_ctx: 非 None 时表示当前后端支持上下文注入,主循环据此刷新 context。
    volcengine_ctx: ContextualVolcengineASR | None = None
    if backend == "qwen":
        # Deferred import: qwen pulls in torch, which the other backends
        # don't need (and may not have installed).
        from qwen_asr_engine import QwenASR

        # Qwen force-language via LANGUAGE ("Chinese"/"English"), else auto-detect.
        language = os.environ.get("LANGUAGE") or None
        asr: ASR = QwenASR(logger=logger, language=language)
        logger.info("ASR backend: qwen (on-device)")
    elif backend == "funasr":
        # Same LANGUAGE variable as qwen; the engine maps values to the
        # server's vocabulary (Chinese→中文) and passes unknown ones through.
        from funasr_asr_engine import FunASRWebSocket

        # 服务器 VAD 锁句要等 2s 静音（不可调），客户端用「partial 连续
        # N 个解码周期不变」提前定稿；0 关闭。默认 1 ≈ 语音结束后 ~1s
        #（实测解码回复间隔 ~1s，见 funasr_asr_engine.py）。
        stable_env = os.environ.get("FUNASR_STABLE_TICKS", "").strip()
        # T2-6: FUNASR_HOTWORDS 是补充不是覆盖——设了一个词不应挤掉默认的
        # 人名/术语表, 合并去重后整表 per-connection 下发。
        funasr_hotwords = [
            w.strip()
            for w in os.environ.get("FUNASR_HOTWORDS", "").split(",")
            if w.strip()
        ]
        funasr_hotwords = list(dict.fromkeys(funasr_hotwords + static_hotwords))
        asr = FunASRWebSocket(
            uri=os.environ.get("FUNASR_WS_URI") or None,
            language=os.environ.get("LANGUAGE") or None,
            hotwords=",".join(funasr_hotwords) or None,
            stable_ticks=int(stable_env) if stable_env else None,
            logger=logger,
        )
        logger.info("ASR backend: funasr (LAN streaming)")
    else:
        # end_window_size: 静音判停阈值。默认 500ms 对对话场景太短，用户稍微换气就被切断。
        # 700ms 允许正常句子间停顿，同时不会让用户等太久。
        asr_config = ContextualVolcengineASRConfig(
            sample_rate=_ASR_SAMPLE_RATE,
            end_window_size=700,
            boosting_table_id=_ASR_BOOSTING_TABLE_ID,
        )
        volcengine_ctx = ContextualVolcengineASR(
            config=asr_config, enable_context=_ASR_ENABLE_CONTEXT, logger=logger
        )
        asr = volcengine_ctx
        logger.info(
            "ASR backend: volcengine (cloud), context=%s", _ASR_ENABLE_CONTEXT
        )

    # -- volcengine 上下文来源:最近对话 window --
    # 静态热词已在 backend 构造前统一生成(人名 + 项目术语 + env 补充)。
    # 最近对话订阅 SpeechTopic window:listener 自己发的 human 语音与 speech_module 发的
    # ghost 语音都在里面,每轮识别前取最近几句拼进 context。
    dialogue_window = None
    if volcengine_ctx is not None:
        dialogue_window = transport.topic_window(SpeechTopic, max_size=8)
        logger.info(
            "ASR context sources ready: %d static hotwords, dialogue window (turns=%d)",
            len(static_hotwords),
            _ASR_CONTEXT_TURNS,
        )

    # -- main recognition loop --
    # T2-5: primary 上一 utterance 的关窗时刻。mic_open.ts 晚于它 = 对话态首句,
    # started 的 onset 直接取按键时刻(零裸奔); 否则退回 SPEECH_STARTED - lead。
    last_speaking_ended_ts = 0.0
    try:
        while True:
            logger.info("Waiting for speech...")

            # Pre-call gate: don't start ASR while TTS is playing, or while the
            # private mic is logically muted (契约② mic_mute — 静音态丢弃 PCM).
            # Drain residual audio while waiting so echoes don't pile up.
            # Limit drain to avoid clearing user's new speech.
            mute_hold_logged = False
            while True:
                muted = _mic_muted(mic_window)
                if not muted and not _is_tts_playing(runtime_window, logger):
                    break
                if muted and not mute_hold_logged:
                    logger.info("Mic gate: logically muted (mic_mute), holding ASR + dropping PCM")
                    mute_hold_logged = True
                logger.debug("Gate hold (tts or mic_mute), draining...")
                drained = await _drain_consumer(consumer, timeout=0.05, max_chunks=3)
                if drained:
                    logger.debug("Drained %d residual chunk(s) while gated", drained)
                await asyncio.sleep(0.05)
            if mute_hold_logged:
                logger.info("Mic gate: mic_open, resuming ASR")

            # Fresh abort flag and utterance id for this utterance.
            abort_event = asyncio.Event()
            utterance_id = unique_id()
            started_emitted = False
            utterance_started_ts = 0.0

            utterance_published = False

            # Each recognize call handles one utterance.
            # The ASR backend (end_window_size) splits on silence.
            # volcengine 后端:识别前刷新上下文(静态热词 + 最近对话),帮助消歧。
            if volcengine_ctx is not None:
                recent_dialogue: list[str] = []
                if dialogue_window is not None and _ASR_CONTEXT_TURNS > 0:
                    for topic in list(dialogue_window.values())[-_ASR_CONTEXT_TURNS:]:
                        if topic.text:
                            recent_dialogue.append(topic.text)
                volcengine_ctx.update_context(
                    hotwords=static_hotwords, recent_dialogue=recent_dialogue
                )

            utterance_chunks: list[np.ndarray] = []
            audio_gen = _audio_generator(
                consumer,
                capture_config.sample_rate,
                _ASR_SAMPLE_RATE,
                runtime_window,
                abort_event,
                logger,
                utterance_chunks,
                mic_window=mic_window,
                on_chunk=_publish_mic_level if mic_level_enabled else None,
            )
            _last_asr_text = None
            transcript_seq = 0
            async for result in _iter_with_silence_timeout(asr.recognize(audio_gen), logger):
                if result.text and (result.text != _last_asr_text or result.is_final):
                    logger.info("ASR partial: %s (final=%s)", result.text, result.is_final)
                    _last_asr_text = result.text
                    # 契约①: partial 上屏(全量替换语义, GUI 直接覆盖上一条)
                    if publish_transcripts and not result.is_final:
                        transcript_seq += 1
                        transport.pub_topic(TranscriptTopic(
                            kind="partial",
                            text=result.text,
                            utterance_id=utterance_id,
                            turn_id=_current_turn_id(mic_window),
                            channel=role or "primary",
                            seq=transcript_seq,
                            ts_start=utterance_started_ts or time.time(),
                        ))

                # Emit SPEECH_STARTED on the first intermediate result for
                # attention preemption (incomplete impulse with interrupt=True).
                # Streaming backends (volcengine) carry partial text here; batch
                # backends (qwen) fire an empty onset marker — the action alone
                # drives barge-in, text arrives with the final.
                if not result.is_final and not started_emitted:
                    started_meta = AudioSignal(action=AudioAction.SPEECH_STARTED)
                    # 契约①: channel=primary|ambient 放 Signal.metadata 顶层
                    # (裸 dict, 不受 AudioSignal 模型约束), nucleus 按它分流。
                    started_md = started_meta.model_dump(exclude_defaults=True, exclude_none=True)
                    if role:
                        started_md["channel"] = role
                    sig = Signal(
                        id=utterance_id,
                        name=started_meta.signal_name(),
                        priority=Priority.WARNING,
                        messages=[Message.new().with_content(result.text)],
                        description=f"Speech: {result.text}",
                        metadata=started_md,
                        complete=False,
                        stale_timeout=stale_seconds,
                    )
                    matrix.session.add_signal(sig)
                    started_emitted = True
                    utterance_started_ts = time.time()
                    logger.info("Emitted SPEECH_STARTED signal (utterance=%s)", utterance_id)

                    # 契约③: 无按键部署时兜底进 listening(有按键时已 listening, no-op)
                    if interaction_sm is not None:
                        _pub_interaction(
                            transport, logger, interaction_sm.apply("speech_started")
                        )

                    # T2-5: 广播说话区间起点。对话态首句锚在 mic_open 按键
                    # 时刻(~0ms 零裸奔), 后续句回溯 lead 补偿 partial 延迟。
                    if role == "primary":
                        onset = utterance_started_ts - _SUPPRESS_LEAD
                        mic_values = mic_window.values() if mic_window is not None else []
                        if (
                            mic_values
                            and mic_values[-1].event == "mic_open"
                            and mic_values[-1].ts > last_speaking_ended_ts
                        ):
                            onset = mic_values[-1].ts
                        transport.pub_topic(
                            SpeakingStateTopic(
                                state="started", utterance_id=utterance_id, ts=onset
                            )
                        )
                        logger.debug(
                            "T2-5: published speaking started (utterance=%s onset=%.3f)",
                            utterance_id,
                            onset,
                        )

                if result.is_final and result.text:
                    # If TTS started mid-feed, the generator aborted early.
                    # The ASR may still return a partial result — drop it.
                    if abort_event.is_set():
                        logger.info(
                            "Gated ASR result — TTS interfered during feed, dropping: %s",
                            result.text,
                        )
                        break

                    # Post-call gate: TTS may have started *after* generator finished
                    # but before result arrived (narrow race).
                    if _is_tts_playing(runtime_window, logger):
                        logger.info(
                            "Gated ASR result — TTS started during recognition, dropping: %s",
                            result.text,
                        )
                        break

                    # T2-5: ambient 的这句若与 primary 说话区间重叠, 即为主讲
                    # 声音漏进开放麦 —— 整句丢弃, 不发 SpeechTopic / SPEECH_FINAL。
                    if speaking_window is not None:
                        overlap_id = _overlaps_primary_speech(
                            speaking_window,
                            utterance_started_ts or (time.time() - _SUPPRESS_LEAD),
                            time.time(),
                        )
                        if overlap_id:
                            logger.info(
                                "T2-5 suppress: overlaps primary utterance %s, dropping: %s",
                                overlap_id,
                                result.text,
                            )
                            break

                    # 1. Speaker attribution from the accumulated utterance audio.
                    #    chunks are already 16kHz int16 — ECAPA's target rate.
                    pcm16 = (
                        np.concatenate(utterance_chunks)
                        if utterance_chunks
                        else np.zeros(0, dtype=np.int16)
                    )
                    pcm_f32 = pcm16.astype(np.float32) / 32768.0
                    # 声纹归属最多等 _SPEAKER_ATTRIBUTION_TIMEOUT 秒;超时则略过,
                    # 退为 unknown。wait_for 超时只是不再等待,后台线程仍会跑完
                    # (无法真正取消 to_thread),但其结果被丢弃,不影响后续。
                    try:
                        attribution = await asyncio.wait_for(
                            asyncio.to_thread(
                                speaker_service.attribute,
                                UtteranceAudio(pcm_f32, _ASR_SAMPLE_RATE),
                            ),
                            timeout=_SPEAKER_ATTRIBUTION_TIMEOUT,
                        )
                        speaker_id = "unknown" if attribution.is_unknown else attribution.speaker_id
                        speaker_name = "" if attribution.is_unknown else attribution.speaker_name
                        logger.info(
                            "Speaker attribution: id=%s name=%s score=%.3f",
                            speaker_id,
                            speaker_name,
                            attribution.score,
                        )
                    except asyncio.TimeoutError:
                        speaker_id = "unknown"
                        speaker_name = ""
                        logger.warning(
                            "Speaker attribution timed out after %.0fms, skipping",
                            _SPEAKER_ATTRIBUTION_TIMEOUT * 1000,
                        )

                    # T2-4: ambient 匿名观众可读命名。匿名 cluster 只有 id,
                    # 消息合并进脑后慢脑分不清"现场旁人"与主讲人 —— 给 ambient
                    # 通道的匿名说话人一个可读名。cluster 序号→现场观众N(同会话
                    # 两个陌生观众自动分开), 无法归属→现场旁人。已登记者保留真名。
                    if role == "ambient" and not speaker_name:
                        if speaker_id.startswith("cluster:"):
                            idx = speaker_id.rsplit(":", 1)[-1]
                            speaker_name = (
                                f"现场观众{int(idx) + 1}" if idx.isdigit() else "现场观众"
                            )
                        else:
                            speaker_name = "现场旁人"

                    # 2. Publish SpeechTopic
                    speech_topic = SpeechTopic(
                        text=result.text,
                        speaker_id=speaker_id,
                        speaker_name=speaker_name,
                        role="human",
                        timestamp=time.monotonic(),
                    )
                    # 契约①: SpeechTopic 是 pydantic extra=ignore, 加不了 channel
                    # 字段(接收端 validate 会丢), 借 meta.creator(自由字符串,
                    # 语义就是 topic 创建者)携带通道标签。
                    if role:
                        speech_topic.meta.creator = f"listener/{role}"
                    transport.pub_topic(speech_topic)
                    logger.info("Published SpeechTopic: %s", result.text)

                    # 契约①: final 定稿, 与 SpeechTopic 同时发出
                    if publish_transcripts:
                        transcript_seq += 1
                        transport.pub_topic(TranscriptTopic(
                            kind="final",
                            text=result.text,
                            utterance_id=utterance_id,
                            turn_id=_current_turn_id(mic_window),
                            channel=role or "primary",
                            seq=transcript_seq,
                            ts_start=utterance_started_ts,
                        ))

                    # 3. Emit AudioSignal (SPEECH_FINAL) to mindflow
                    audio_meta = AudioSignal(
                        action=AudioAction.SPEECH_FINAL,
                        speech_topic=speech_topic,
                    )
                    final_md = audio_meta.model_dump(exclude_defaults=True, exclude_none=True)
                    if role:
                        final_md["channel"] = role
                    sig = Signal(
                        id=utterance_id,
                        name=audio_meta.signal_name(),
                        priority=Priority.WARNING,
                        messages=[Message.new("speech", name=speaker_name or None).with_content(result.text)],
                        description=f"Speech: {result.text}",
                        metadata=final_md,
                        complete=True,
                        stale_timeout=stale_seconds,
                    )
                    matrix.session.add_signal(sig)
                    logger.info("Emitted SPEECH_FINAL signal (utterance=%s)", utterance_id)
                    utterance_published = True

                    # 契约③: final 落定 → thinking
                    if interaction_sm is not None:
                        _pub_interaction(transport, logger, interaction_sm.apply("final"))
                    break

            # T2-5: 关窗 —— final 落定 / TTS abort / mic_mute flush / 静音超时
            # 一律关, 不关会让 ambient 把后续旁人话语全误压。
            if role == "primary" and started_emitted:
                last_speaking_ended_ts = time.time()
                transport.pub_topic(
                    SpeakingStateTopic(
                        state="ended",
                        utterance_id=utterance_id,
                        ts=last_speaking_ended_ts,
                    )
                )
                logger.debug("T2-5: published speaking ended (utterance=%s)", utterance_id)

            # Cooldown: after publishing a speech result, wait briefly for the
            # ghost to start TTS so the pre-call gate can block the next ASR
            # session. Without this, ASR starts before the ghost begins
            # speaking and captures the ghost's own voice for several seconds.
            if utterance_published:
                for _ in range(10):  # up to 500ms
                    if _is_tts_playing(runtime_window, logger):
                        logger.info("TTS detected during post-utterance cooldown, holding")
                        break
                    await asyncio.sleep(0.05)

            # NOTE: We intentionally do NOT drain post-utterance here.
            # Any leftover chunks are either:
            #   - ambient noise (ASR VAD will ignore)
            #   - user's next utterance started early (must NOT discard)
            # Pre-call gate above handles TTS residue when TTS is actually playing.

    except asyncio.CancelledError:
        logger.info("Listener pipeline cancelled")
    except Exception:
        logger.exception("Listener pipeline error")
    finally:
        if interaction_task is not None:
            interaction_task.cancel()
        await consumer.close()
        await asr.close()
        logger.info("Listener pipeline stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
