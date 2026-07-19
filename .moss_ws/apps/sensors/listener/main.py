"""Listener App — ASR consumer (multi backend).

Consumes PCM stream from audio_capture, feeds it to an ASR backend, publishes
SpeechTopic on final recognition, emits AudioSignal to mindflow.

T2 双通道合并版: 一个进程内按 LISTENER_ROLES 跑多条识别 pipeline(缺省由
configs/voice_setup.yml 的 reachy_present 推导: true=primary,ambient / false=
只 primary), 各自订阅 audio/pcm/{role}; ECAPA 声纹模型全进程共享一份(embed
加锁串行), 匿名聚类仍按通道独立(每 pipeline 一个 SpeakerIdentityService)。

The backend is selected at startup by ``voice_setup.yml asr_backend``
(env ``LISTENER_ASR_BACKEND`` overrides):
  - ``funasr``     (default) — self-hosted Fun-ASR-Nano streaming WS (LAN).
  - ``volcengine``           — cloud streaming ASR (needs VOLCENGINE_BM_ASR_*).
  - ``qwen``                 — on-device Qwen3-ASR (energy-VAD segmentation).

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
import random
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
    VoiceSetupConfig,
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

from config import (
    _ASR_BOOSTING_TABLE_ID,
    _ASR_CONTEXT_TURNS,
    _ASR_ENABLE_CONTEXT,
    _ASR_SAMPLE_RATE,
    _ASR_STATIC_HOTWORDS,
    _BACKCHANNEL_ENABLE,
    _BACKCHANNEL_FIRST_WINDOW,
    _BACKCHANNEL_REPEAT_WINDOW,
    _BACKCHANNEL_STALE_SECONDS,
    _FAST_COMMAND_ENABLE,
    _FAST_COMMAND_STALE_SECONDS,
    _FAST_COMMAND_STRIP_RE,
    _FAST_COMMAND_WORDS,
    _MIC_LEVEL_INTERVAL,
    _PROJECT_HOTWORDS,
    _SPEAKER_ATTRIBUTION_TIMEOUT,
    _SUPPRESS_LEAD,
    _pipeline_stale_seconds,
)


def _match_fast_command(text: str) -> str | None:
    """归一化后子串命中停止词表, 返回命中词(未命中返回 None)。"""
    normalized = _FAST_COMMAND_STRIP_RE.sub("", text)
    if not normalized:
        return None
    for word in _FAST_COMMAND_WORDS:
        if word in normalized:
            return word
    return None


class _BackchannelPacer:
    """句中应和的纯计时逻辑: 首触发窗 + 周期重触发窗, 便于离线单测。

    start(ts) 在 utterance 起始调用, 抽首触发时刻; should_fire(now, state)
    在每个 partial 上问询 —— 到点且 state 允许则推进下一次 due 并返回 True;
    state 不允许时不触发也不推进 due(状态恢复 listening 后立即补上)。
    """

    def __init__(
        self,
        first_window: tuple[float, float] = _BACKCHANNEL_FIRST_WINDOW,
        repeat_window: tuple[float, float] = _BACKCHANNEL_REPEAT_WINDOW,
        rng: random.Random | None = None,
    ) -> None:
        self._first_window = first_window
        self._repeat_window = repeat_window
        self._rng = rng or random
        self._due: float | None = None
        self.count = 0

    def start(self, ts: float) -> None:
        self._due = ts + self._rng.uniform(*self._first_window)
        self.count = 0

    def reset(self) -> None:
        self._due = None
        self.count = 0

    def should_fire(self, now: float, state: str | None) -> bool:
        if self._due is None or now < self._due:
            return False
        # 无状态机(单实例 role="")视同 listening。
        if state is not None and state != "listening":
            return False
        self._due = now + self._rng.uniform(*self._repeat_window)
        self.count += 1
        return True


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
    mute_flush: asyncio.Event | None = None,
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
    abort_event，结果不丢）——在途 utterance 的 flush 出口。闸门在
    audio_capture 源头（静音即断流，本进程收到 PCM 就是该听的），逐 chunk
    检查在断流后永远等不到下一帧，故 flush 改为事件驱动：*mute_flush* 由
    mic_mute 边沿回调置位，读端与 buffer.get() race——置位时先排空已到帧
    （mute 前音频照常喂 ASR），再 EOF。None = 非 primary，无 flush 通道。

    When *utterance_chunks* is given, each yielded 16kHz int16 chunk is also
    appended to it so the caller can reconstruct the full utterance audio for
    speaker attribution.
    """
    # Unbounded queue: pump must never block on put(), otherwise cancellation
    # can land inside put() and the None sentinel never reaches the reader.
    buffer: asyncio.Queue[AudioChunk | None] = asyncio.Queue()

    async def _pump() -> None:
        """Read from consumer into buffer. Stops on TTS or cancellation."""
        try:
            async for chunk in consumer:
                if _is_tts_playing(runtime_window, logger):
                    logger.info("TTS started during pump, aborting")
                    abort_event.set()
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

    def _process(chunk: AudioChunk) -> np.ndarray:
        resampled = _resample_audio(chunk.samples, orig_sr, target_sr)
        if utterance_chunks is not None:
            utterance_chunks.append(resampled)
        return resampled

    pump_task = asyncio.create_task(_pump())
    flush_task = (
        asyncio.create_task(mute_flush.wait()) if mute_flush is not None else None
    )
    try:
        flushed = False
        while True:
            if flush_task is not None and flush_task.done():
                flushed = True
                break
            get_task = asyncio.create_task(buffer.get())
            if flush_task is None:
                chunk = await get_task
            else:
                done, _ = await asyncio.wait(
                    {get_task, flush_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if get_task not in done:
                    # Queue.get 的取消不消费元素, 帧不丢 —— 回到循环顶 flush。
                    get_task.cancel()
                    continue
                chunk = get_task.result()
            if chunk is None:
                break
            yield _process(chunk)
        if flushed:
            logger.info("mic_mute edge — flushing utterance (EOF to ASR)")
            # mute 前已到帧照常喂 ASR(保留旧闸门行为), 之后 EOF。
            while True:
                try:
                    chunk = buffer.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if chunk is None:
                    break
                yield _process(chunk)
    finally:
        if flush_task is not None:
            flush_task.cancel()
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


# voice_setup.yml (matrix.configs) 在 main() 启动时载入并覆盖这两个模块级缺省;
# 模块级只是兜底, 让单测/离线调用函数时无需 Matrix。
_VOICE_SETUP = VoiceSetupConfig()
_TTS_GATE_DISABLED = not _VOICE_SETUP.tts_gate


def _parse_roles(default: str = "primary,ambient") -> list[str]:
    """解析本进程要跑的识别 role 列表。

    LISTENER_ROLES(逗号分隔) > legacy LISTENER_ROLE(单 role) >
    default(来自 voice_setup.yml 的 reachy_present)。
    解析结果为空(显式设了空串)退回 [""] = 传统单实例(订阅 audio/pcm 无后缀)。
    须与 audio_capture 侧的 AUDIO_CAPTURE_ROLES 对应。
    """
    raw = os.environ.get("LISTENER_ROLES")
    if raw is None:
        raw = os.environ.get("LISTENER_ROLE")
    if raw is None:
        raw = default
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

    门控默认关闭（voice_setup.yml ``tts_gate: false``，烟2 口径 primary
    gate OFF——基3 热词硬停要求播放中听得见「停下」，Mic Air 近讲回声可
    接受）。``tts_gate: true`` 或 env ``LISTENER_DISABLE_TTS_GATE=0``
    恢复门控（无私有麦、回声严重的部署用）。
    """
    if _TTS_GATE_DISABLED:
        return False
    for topic in reversed(runtime_window.values()):
        if topic.device_name == "speaker":
            if logger and topic.running:
                logger.info("TTS gate: speaker running=%s (window size=%d)", topic.running, len(runtime_window))
            return topic.running
    return False


def _speaker_running(runtime_window) -> bool:
    """交互状态机专用 TTS 播放态: 与 _is_tts_playing 不同, 不受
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


def _apply_interaction(sm, logger, trigger: str, turn_id: str = "") -> None:
    """推进内部交互状态机(None = 无效迁移, 静默跳过), 迁移时记日志。"""
    state = sm.apply(trigger, turn_id=turn_id)
    if state is not None:
        logger.info("interaction state -> %s (trigger=%s)", state, trigger)


async def _interaction_state_loop(
    sm: InteractionStateMachine,
    mic_window,
    runtime_window,
    logger,
) -> None:
    """内部状态机的 mic/TTS 边沿检测(100ms tick)。

    ASR final / speech_started / interrupt 在识别主循环里直接 apply
    (那里才知道落定时刻)。状态机仅供进程内 backchannel 门使用, 不上总线。
    """
    last_mic_ts = 0.0
    last_speaker = _speaker_running(runtime_window)
    while True:
        if mic_window is not None:
            for topic in mic_window.values():
                if topic.ts > last_mic_ts:
                    last_mic_ts = topic.ts
                    _apply_interaction(sm, logger, topic.event, turn_id=topic.turn_id)
        speaker = _speaker_running(runtime_window)
        if speaker != last_speaker:
            last_speaker = speaker
            _apply_interaction(sm, logger, "tts_started" if speaker else "tts_ended")
        await asyncio.sleep(0.1)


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

    # -- voice_setup.yml: 部署级开关(有无机器人/麦克风/ASR 后端/TTS 门控) --
    # 同名 env 仍可临时覆盖 (LISTENER_ROLES / LISTENER_ASR_BACKEND /
    # LISTENER_DISABLE_TTS_GATE)。
    global _VOICE_SETUP, _TTS_GATE_DISABLED
    _VOICE_SETUP = matrix.configs.get_or_create(VoiceSetupConfig())
    env_gate = os.environ.get("LISTENER_DISABLE_TTS_GATE")
    _TTS_GATE_DISABLED = (env_gate == "1") if env_gate is not None else not _VOICE_SETUP.tts_gate
    base_logger.info(
        "voice_setup: reachy_present=%s mic_device=%r asr_backend=%s tts_gate=%s",
        _VOICE_SETUP.reachy_present, _VOICE_SETUP.mic_device,
        _VOICE_SETUP.asr_backend, not _TTS_GATE_DISABLED,
    )

    roles = _parse_roles(_VOICE_SETUP.roles())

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

    # -- 契约②: 私有麦按键事件订阅(仅 primary 实例) --
    # 闸门已前移到 audio_capture 源头(mic-gate-at-source): 静音即断流, 本进程
    # 收到 PCM 就是该听的。订阅仅用于 turn_id / mute flush / 内部状态机边沿。
    # 发布者: sensors/audio_capture 的 mic_gate。
    mic_window = None
    mute_flush: asyncio.Event | None = None
    if role == "primary":
        mic_window = transport.topic_window(MicKeyTopic, max_size=10)
        logger.info("Subscribed to MicKeyTopic window (turn_id / mute flush / state edges)")

        # mute flush 事件驱动化: 源头断流后逐 chunk 检查等不到下一帧, 改由
        # mic_mute 边沿回调置位(on_change 回调来自线程池, 须 threadsafe 投递)。
        # 按 ts 判"新到达", 陈旧窗口内容不误触发; 每 utterance 开始前 clear。
        mute_flush = asyncio.Event()
        pipeline_loop = asyncio.get_running_loop()
        last_flush_ts = time.time()

        def _on_mic_key(window) -> None:
            nonlocal last_flush_ts
            values = window.values()
            if values and values[-1].event == "mic_mute" and values[-1].ts > last_flush_ts:
                last_flush_ts = values[-1].ts
                pipeline_loop.call_soon_threadsafe(mute_flush.set)

        mic_window.on_change(_on_mic_key)

    # -- T2-5: 压制开放麦 —— 主讲同一句话双通道去重 --
    # primary 每个 utterance 发 started/ended 状态; ambient 订阅重建说话区间,
    # 自己的 final 与区间重叠即整句丢弃(结果级, ASR 照跑不动音频流)。
    # LISTENER_SUPPRESS_PRIMARY=0 关闭(ambient 侧)。
    speaking_window = None
    if role == "ambient" and os.environ.get("LISTENER_SUPPRESS_PRIMARY") != "0":
        speaking_window = transport.topic_window(SpeakingStateTopic, max_size=20)
        logger.info("Subscribed to SpeakingStateTopic window for primary-speech suppression")

    # -- 交互状态机(仅 primary): 内部实现, 供 backchannel 门, 不上总线。 --
    # mic/TTS 边沿由 100ms loop 检测; ASR final/speech_started/interrupt 在
    # 识别主循环里直接 apply。原契约③ InteractionStateTopic 已撤回。
    interaction_sm = None
    interaction_task = None
    if role == "primary":
        interaction_sm = InteractionStateMachine()
        interaction_task = asyncio.create_task(
            _interaction_state_loop(interaction_sm, mic_window, runtime_window, logger)
        )
        logger.info("interaction state machine started (internal, backchannel gate)")

    # -- T3 契约①: 逐字稿上屏(primary/单实例)。LISTENER_PUBLISH_PARTIALS=0 关闭。 --
    publish_transcripts = (
        role in ("", "primary") and os.environ.get("LISTENER_PUBLISH_PARTIALS") != "0"
    )

    # -- 基3: 热词硬停(primary/单实例)。 --
    fast_command_enabled = role in ("", "primary") and _FAST_COMMAND_ENABLE

    # -- 句中应和(primary/单实例)。计时逻辑在 _BackchannelPacer。 --
    backchannel_enabled = role in ("", "primary") and _BACKCHANNEL_ENABLE
    backchannel_pacer = _BackchannelPacer()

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
    # voice_setup.yml asr_backend (默认 funasr, 团队标配 LAN streaming WS;
    #   volcengine 需要 VOLCENGINE_BM_ASR_APPID/TOKEN 否则 401; qwen 离线),
    #   env LISTENER_ASR_BACKEND 临时覆盖。
    backend = (os.environ.get("LISTENER_ASR_BACKEND") or _VOICE_SETUP.asr_backend).strip().lower()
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
    # 最近对话订阅 SpeechTopic window。注意:实际只有 listener 自己发的 human 语音——
    # ghost 语音进不来(wheel 的 say 命令路径没有发布逻辑, SpeechChannelModule 的
    # publishing 只作用于未注册的 __content__ 路径), 所以 context 只有用户单侧发言。
    # 若要补 ghost 侧, 可在 PatchedTTSSpeech 挂发布钩子。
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

            # Pre-call gate: don't start ASR while TTS is playing.
            # (契约② 静音已在 audio_capture 源头断流, 本进程不再持闸门 ——
            # 收到 PCM 就是该听的。) Drain residual audio while waiting so
            # echoes don't pile up. Limit drain to avoid clearing user speech.
            while _is_tts_playing(runtime_window, logger):
                logger.debug("Gate hold (tts playing), draining...")
                drained = await _drain_consumer(consumer, timeout=0.05, max_chunks=3)
                if drained:
                    logger.debug("Drained %d residual chunk(s) while gated", drained)
                await asyncio.sleep(0.05)

            # Fresh abort flag and utterance id for this utterance.
            abort_event = asyncio.Event()
            if mute_flush is not None:
                mute_flush.clear()  # 逐 utterance 边沿语义, 陈旧 mute 不误触发
            utterance_id = unique_id()
            started_emitted = False
            utterance_started_ts = 0.0
            fast_command_fired = False
            backchannel_pacer.reset()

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
                mute_flush=mute_flush,
                on_chunk=_publish_mic_level if mic_level_enabled else None,
            )
            _last_asr_text = None
            transcript_seq = 0
            # 逐句 try（volcengine-asr-resilience，纯防御）：任何后端一句识别抛
            # 异常只丢这一句，不让外层 try 终结整条 pipeline（曾发生：volcengine
            # _ServerError 穿出 → listener 永久失聪）。合规后端失败不抛异常
            # （funasr/volcengine 内部有 backoff），这里是未知异常的兜底网，
            # catch 后同样 backoff 防热转。
            utterance_failed = False
            try:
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

                    # 基3: 热词硬停 —— partial 命中即发 fast_command 信号(final 也查:
                    # qwen 后端 partial 无文本, final 兜底)。同 utterance 只触发一次:
                    # FunASR partial 是整段重解码, 命中词会在后续 partial 反复出现。
                    # id 用新值(不复用 utterance_id): 同 id 会被 SPEECH_STARTED 的
                    # attention absorb, absorbed impulse 不触发 shell.clear()。
                    if fast_command_enabled and not fast_command_fired and result.text:
                        matched = _match_fast_command(result.text)
                        if matched:
                            fast_command_fired = True
                            fast_meta = AudioSignal(action=AudioAction.WAKE_WORD)
                            fast_md = fast_meta.model_dump(
                                exclude_defaults=True, exclude_none=True
                            )
                            fast_md["fast_command"] = "stop"
                            fast_md["matched"] = matched
                            if role:
                                fast_md["channel"] = role
                            matrix.session.add_signal(Signal(
                                id=f"{utterance_id}-fast",
                                name=fast_meta.signal_name(),
                                priority=Priority.CRITICAL,
                                messages=[
                                    Message.new().with_content(f"用户喊停：{result.text}")
                                ],
                                description=f"Fast command: {matched}",
                                metadata=fast_md,
                                complete=True,
                                stale_timeout=_FAST_COMMAND_STALE_SECONDS,
                            ))
                            logger.info(
                                "基3 fast_command hit: matched=%s text=%r (utterance=%s mono=%.3f)",
                                matched,
                                result.text,
                                utterance_id,
                                time.monotonic(),
                            )

                            # 命中瞬间进 interrupted —— backchannel 状态门在插话
                            # 瞬间关闭, 不等 TTS 边沿(确认音播完要 ~1-2s)。
                            if interaction_sm is not None:
                                _apply_interaction(interaction_sm, logger, "interrupt")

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

                        if backchannel_enabled:
                            backchannel_pacer.start(utterance_started_ts)

                        # 无按键部署时兜底进 listening(有按键时已 listening, no-op);
                        # speaking 中开口 = F1 让位 → interrupted, backchannel 门关。
                        if interaction_sm is not None:
                            _apply_interaction(interaction_sm, logger, "speech_started")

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

                    # 句中应和: 说话到点且状态机允许则发 backchannel 信号,
                    # ghost 侧 BackchannelNucleus 直发 shell 说短应和。fast_command
                    # 命中的 utterance 已进 interrupted, 状态门自然拦住。
                    if (
                        backchannel_enabled
                        and not result.is_final
                        and started_emitted
                        and backchannel_pacer.should_fire(
                            time.time(),
                            interaction_sm.state if interaction_sm is not None else None,
                        )
                    ):
                        bc_meta = AudioSignal(action=AudioAction.WAKE_WORD)
                        bc_md = bc_meta.model_dump(exclude_defaults=True, exclude_none=True)
                        bc_md["backchannel"] = "1"
                        if role:
                            bc_md["channel"] = role
                        # id 不复用 utterance_id(同 fast_command: 同 id 会被
                        # SPEECH_STARTED 的 attention absorb, nucleus 收不到)。
                        matrix.session.add_signal(Signal(
                            id=f"{utterance_id}-bc{backchannel_pacer.count}",
                            name=bc_meta.signal_name(),
                            priority=Priority.WARNING,
                            messages=[Message.new().with_content("用户仍在说话, 句中应和")],
                            description="Backchannel cue",
                            metadata=bc_md,
                            complete=True,
                            stale_timeout=_BACKCHANNEL_STALE_SECONDS,
                        ))
                        logger.info(
                            "Backchannel cue #%d fired (utterance=%s)",
                            backchannel_pacer.count,
                            utterance_id,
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

                        # final 落定 → thinking(backchannel 门关, 等 TTS 边沿续走)
                        if interaction_sm is not None:
                            _apply_interaction(interaction_sm, logger, "final")
                        break
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Recognition failed for this utterance, dropping (pipeline stays up)"
                )
                utterance_failed = True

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

            # 逐句 try 的 backoff: 后端异常穿出契约(不合规路径)时防热转,
            # 对齐 funasr _CONNECT_FAIL_BACKOFF 口径。
            if utterance_failed:
                await asyncio.sleep(1.0)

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
