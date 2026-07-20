"""Listener App — ASR consumer (multi backend).

Consumes PCM stream from audio_capture, feeds it to an ASR backend, publishes
SpeechTopic on final recognition, emits AudioSignal to mindflow.

T2 双通道合并版: 一个进程内按 LISTENER_ROLES 跑多条识别 pipeline(缺省由
configs/hearing/listener.yml 的 ambient_channel 推导: true=primary,ambient /
false=只 primary), 各自订阅 audio/pcm/{role}; ECAPA 声纹模型全进程共享一份
(embed 加锁串行), 匿名聚类仍按通道独立(每 pipeline 一个 SpeakerIdentityService)。

The backend is selected at startup by ``listener.yml asr_backend``
(env ``LISTENER_ASR_BACKEND`` overrides):
  - ``funasr``     (default) — self-hosted Fun-ASR-Nano streaming WS (LAN).
  - ``volcengine``           — cloud streaming ASR (needs VOLCENGINE_BM_ASR_*).

All implement ``ghoshell_moss.contracts.asr.ASR``, so everything below the
backend construction is backend-agnostic: TTS gating, speaker attribution and
signal emission are shared.

Usage:
    moss apps test sensors/listener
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

from framework.hearing.recognize.backends import (
    ContextualVolcengineASR,
    ContextualVolcengineASRConfig,
)
from interaction_state import InteractionStateMachine

from framework.audio import (
    AUDIO_ROLES,
    MicKeyTopic,
    MicLevelTopic,
    RoleAudioTransport,
    SpeakingStateTopic,
    TranscriptTopic,
)

from listener_config import ListenerConfig

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.hearing.contracts.speaker import UtteranceAudio
from framework.hearing.contracts import UtteranceTopic
from framework.hearing.recognize.attribution import (
    NullEmbeddingBackend,
    RecognizerVoiceprintRepository,
    SpeakerEmbeddingBackend,
    SpeakerIdentityService,
)
from framework.identity import VoiceRecognizer

from config import (
    _ASR_BOOSTING_TABLE_ID,
    _ASR_CONTEXT_TURNS,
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
from pipeline_assembly import _ChunkFeeder, create_pipeline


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


# hearing/listener.yml (matrix.configs) 在 main() 启动时载入并覆盖这两个模块级缺省;
# 模块级只是兜底, 让单测/离线调用函数时无需 Matrix。
_LISTENER_CFG = ListenerConfig()
_TTS_GATE_DISABLED = not _LISTENER_CFG.tts_gate


def _parse_roles(default: str = "primary,ambient") -> list[str]:
    """解析本进程要跑的识别 role 列表。

    LISTENER_ROLES(逗号分隔) > legacy LISTENER_ROLE(单 role) >
    default(来自 hearing/listener.yml 的 ambient_channel)。
    解析结果为空(显式设了空串)退回 [""] = 传统单实例(订阅 audio/pcm 无后缀)。
    须与 audio_capture 侧一致(采集侧 roles 纯由 capture.yml 推导, 无 env)。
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

    门控默认关闭（listener.yml ``tts_gate: false``，烟2 口径 primary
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

    # -- hearing/listener.yml: 部署级开关(有无 ambient 通道/ASR 后端/TTS 门控) --
    # 同名 env 仍可临时覆盖 (LISTENER_ROLES / LISTENER_ASR_BACKEND /
    # LISTENER_DISABLE_TTS_GATE)。
    global _LISTENER_CFG, _TTS_GATE_DISABLED
    _LISTENER_CFG = matrix.configs.get_or_create(ListenerConfig())
    env_gate = os.environ.get("LISTENER_DISABLE_TTS_GATE")
    _TTS_GATE_DISABLED = (env_gate == "1") if env_gate is not None else not _LISTENER_CFG.tts_gate
    base_logger.info(
        "listener config: ambient_channel=%s asr_backend=%s tts_gate=%s",
        _LISTENER_CFG.ambient_channel,
        _LISTENER_CFG.asr_backend, not _TTS_GATE_DISABLED,
    )

    roles = _parse_roles(_LISTENER_CFG.roles())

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
        from framework.hearing.recognize.attribution.ecapa_backend import EcapaEmbeddingBackend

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
    # listener.yml asr_backend (默认 funasr, 团队标配 LAN streaming WS;
    #   volcengine 需要 VOLCENGINE_BM_ASR_APPID/TOKEN 否则 401),
    #   env LISTENER_ASR_BACKEND 临时覆盖。
    backend = (os.environ.get("LISTENER_ASR_BACKEND") or _LISTENER_CFG.asr_backend).strip().lower()
    # volcengine_ctx: 非 None 时表示当前后端支持上下文注入,主循环据此刷新 context。
    volcengine_ctx: ContextualVolcengineASR | None = None
    volcengine_config: ContextualVolcengineASRConfig | None = None
    if backend == "funasr":
        from framework.hearing.recognize.backends import FunASRConfig, FunASRWebSocket

        # T2-6: FUNASR_HOTWORDS 是补充不是覆盖——设了一个词不应挤掉默认的
        # 人名/术语表, 合并去重后整表 per-connection 下发。
        funasr_hotwords = [
            w.strip()
            for w in os.environ.get("FUNASR_HOTWORDS", "").split(",")
            if w.strip()
        ]
        funasr_hotwords = list(dict.fromkeys(funasr_hotwords + static_hotwords))
        # uri/language/stable_ticks/timeouts 从 configs/hearing/funasr.yml 走
        # ConfigStore 读取; hotwords 是运行时合并的,加载后直接设。
        config = matrix.configs.get(FunASRConfig)
        config.hotwords = ",".join(funasr_hotwords)
        asr = FunASRWebSocket(config=config, logger=logger)
        logger.info("ASR backend: funasr (LAN streaming)")
    else:
        # end_window_size: 静音判停阈值。默认 500ms 对对话场景太短，用户稍微换气就被切断。
        # 700ms 允许正常句子间停顿，同时不会让用户等太久。
        volcengine_config = ContextualVolcengineASRConfig(
            sample_rate=_ASR_SAMPLE_RATE,
            end_window_size=700,
            boosting_table_id=_ASR_BOOSTING_TABLE_ID,
        )
        volcengine_ctx = ContextualVolcengineASR(
            config=volcengine_config, logger=logger
        )
        asr = volcengine_ctx
        logger.info("ASR backend: volcengine (cloud)")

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

    # -- Create UtterancePipeline --
    _transcript_seq = 0

    def _on_topic(topic: UtteranceTopic) -> None:
        nonlocal last_speaking_ended_ts, _transcript_seq

        if topic.kind == "started":
            _transcript_seq = 0

            # SPEECH_STARTED Signal (incomplete, mirrors old code)
            started_meta = AudioSignal(action=AudioAction.SPEECH_STARTED)
            started_md = started_meta.model_dump(exclude_defaults=True, exclude_none=True)
            if role:
                started_md["channel"] = role
            matrix.session.add_signal(Signal(
                id=topic.utterance_id,
                name=started_meta.signal_name(),
                priority=Priority.WARNING,
                messages=[Message.new().with_content(topic.text)],
                description=f"Speech: {topic.text}",
                metadata=started_md,
                complete=False,
                stale_timeout=stale_seconds,
            ))
            logger.info("Emitted SPEECH_STARTED signal (utterance=%s)", topic.utterance_id)

            # Backchannel pacer start
            if backchannel_enabled:
                backchannel_pacer.start(topic.ts_start)

            # Interaction state machine
            if interaction_sm is not None:
                _apply_interaction(interaction_sm, logger, "speech_started")

            # T2-5: publish speaking started (primary only)
            if role == "primary":
                onset = topic.ts_start - _SUPPRESS_LEAD
                mic_values = mic_window.values() if mic_window is not None else []
                if (
                    mic_values
                    and mic_values[-1].event == "mic_open"
                    and mic_values[-1].ts > last_speaking_ended_ts
                ):
                    onset = mic_values[-1].ts
                transport.pub_topic(
                    SpeakingStateTopic(
                        state="started", utterance_id=topic.utterance_id, ts=onset,
                    )
                )

        elif topic.kind == "partial" and topic.text:
            _transcript_seq += 1
            if publish_transcripts:
                transport.pub_topic(TranscriptTopic(
                    kind="partial",
                    text=topic.text,
                    utterance_id=topic.utterance_id,
                    turn_id=_current_turn_id(mic_window),
                    channel=role or "primary",
                    seq=_transcript_seq,
                    ts_start=topic.ts_start,
                ))

    pipeline = create_pipeline(
        asr=asr,
        role=role,
        matrix=matrix,
        logger=logger,
        stale_seconds=stale_seconds,
        speaker_service=speaker_service,
        interaction_sm=interaction_sm,
        backchannel_pacer=backchannel_pacer if backchannel_enabled else None,
        fast_command_enabled=fast_command_enabled,
        backchannel_enabled=backchannel_enabled,
        on_topic=_on_topic,
    )

    # -- main recognition loop --
    # T2-5: primary 上一 utterance 的关窗时刻。mic_open.ts 晚于它 = 对话态首句,
    # started 的 onset 直接取按键时刻(零裸奔); 否则退回 SPEECH_STARTED - lead。
    last_speaking_ended_ts = 0.0
    try:
        while True:
            logger.info("Waiting for speech...")

            # Pre-call gate: don't start ASR while TTS is playing.
            while _is_tts_playing(runtime_window, logger):
                drained = await _drain_consumer(consumer, timeout=0.05, max_chunks=3)
                if drained:
                    logger.debug("Drained %d residual chunk(s) while gated", drained)
                await asyncio.sleep(0.05)

            # Refresh volcengine context before each utterance
            if volcengine_ctx is not None:
                recent_dialogue: list[str] = []
                if dialogue_window is not None and _ASR_CONTEXT_TURNS > 0:
                    for topic in list(dialogue_window.values())[-_ASR_CONTEXT_TURNS:]:
                        if topic.text:
                            recent_dialogue.append(topic.text)
                volcengine_config.hotwords = static_hotwords
                volcengine_config.recent_dialogue = recent_dialogue

            # Per-utterance state
            abort_event = asyncio.Event()
            if mute_flush is not None:
                mute_flush.clear()
            utterance_id = unique_id()

            utterance_chunks: list[np.ndarray] = []
            feeder = _ChunkFeeder(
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
            await feeder.start()

            # 逐句 try（volcengine-asr-resilience，纯防御）
            utterance_failed = False
            try:
                topic = await pipeline.run_once(
                    feeder.read,
                    abort_event=abort_event,
                    turn_id=_current_turn_id(mic_window),
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Recognition failed for this utterance, dropping (pipeline stays up)"
                )
                utterance_failed = True
                topic = None
            finally:
                await feeder.stop()

            if utterance_failed:
                await asyncio.sleep(1.0)
                continue

            if topic is None or topic.kind not in ("final", "aborted"):
                continue

            if topic.kind == "aborted":
                logger.info("Utterance aborted: reason=%s", topic.abort_reason)
                # T2-5: close speaking window even on abort
                if role == "primary":
                    last_speaking_ended_ts = time.time()
                    transport.pub_topic(SpeakingStateTopic(
                        state="ended", utterance_id=utterance_id, ts=last_speaking_ended_ts,
                    ))
                continue

            # -- Post-final processing --

            # T2-5: ambient suppression (drop if overlaps primary speech)
            if speaking_window is not None:
                start_ts = topic.ts_start or (time.time() - _SUPPRESS_LEAD)
                overlap_id = _overlaps_primary_speech(speaking_window, start_ts, time.time())
                if overlap_id:
                    logger.info(
                        "T2-5 suppress: overlaps primary utterance %s, dropping: %s",
                        overlap_id, topic.text,
                    )
                    continue

            # Ambient anonymous naming
            speaker_id = topic.speaker_id or "unknown"
            speaker_name = topic.speaker_name or ""
            if role == "ambient" and not speaker_name:
                if speaker_id.startswith("cluster:"):
                    idx = speaker_id.rsplit(":", 1)[-1]
                    speaker_name = (
                        f"现场观众{int(idx) + 1}" if idx.isdigit() else "现场观众"
                    )
                else:
                    speaker_name = "现场旁人"

            # Publish SpeechTopic
            speech_topic = SpeechTopic(
                text=topic.text,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                role="human",
                timestamp=time.monotonic(),
            )
            if role:
                speech_topic.meta.creator = f"listener/{role}"
            transport.pub_topic(speech_topic)
            logger.info("Published SpeechTopic: %s", topic.text)

            # TranscriptTopic (final)
            if publish_transcripts:
                transport.pub_topic(TranscriptTopic(
                    kind="final",
                    text=topic.text,
                    utterance_id=utterance_id,
                    turn_id=_current_turn_id(mic_window),
                    channel=role or "primary",
                    seq=1,
                    ts_start=topic.ts_start,
                ))

            # SPEECH_FINAL Signal
            audio_meta = AudioSignal(action=AudioAction.SPEECH_FINAL, speech_topic=speech_topic)
            final_md = audio_meta.model_dump(exclude_defaults=True, exclude_none=True)
            if role:
                final_md["channel"] = role
            matrix.session.add_signal(Signal(
                id=utterance_id,
                name=audio_meta.signal_name(),
                priority=Priority.WARNING,
                messages=[Message.new("speech", name=speaker_name or None).with_content(topic.text)],
                description=f"Speech: {topic.text}",
                metadata=final_md,
                complete=True,
                stale_timeout=stale_seconds,
            ))
            logger.info("Emitted SPEECH_FINAL signal (utterance=%s)", utterance_id)

            # Interaction state machine → thinking
            if interaction_sm is not None:
                _apply_interaction(interaction_sm, logger, "final")

            # T2-5: close speaking window
            if role == "primary":
                last_speaking_ended_ts = time.time()
                transport.pub_topic(SpeakingStateTopic(
                    state="ended", utterance_id=utterance_id, ts=last_speaking_ended_ts,
                ))

            # Post-utterance cooldown
            for _ in range(10):
                if _is_tts_playing(runtime_window, logger):
                    break
                await asyncio.sleep(0.05)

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
