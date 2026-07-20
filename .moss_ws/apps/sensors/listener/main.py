"""Listener App — ASR consumer (multi backend).

Consumes PCM stream from audio_capture, feeds it to an ASR backend, publishes
SpeechTopic on final recognition, emits UtteranceSignal to mindflow.

Phase 5: 仲裁/停用词/应和决策移入 ghost 进程(HearingNucleus),
listener 只负责 ASR + 声纹 + 话题发布 + UtteranceSignal 信号发布。

T2 双通道合并版: 一个进程内按 ``listener.yml`` 的 ``ambient_channel`` 推导 role
列表(true=primary,ambient / false=只 primary), 各自订阅 audio/pcm/{role};
ECAPA 声纹模型全进程共享一份(embed 加锁串行), 匿名聚类仍按通道独立
(每 pipeline 一个 SpeakerIdentityService)。

The backend is selected at startup by ``listener.yml asr_backend``:
  - ``funasr``     (default) — self-hosted Fun-ASR-Nano streaming WS (LAN).
  - ``volcengine``           — cloud streaming ASR (needs VOLCENGINE_BM_ASR_*).

All implement ``ghoshell_moss.contracts.asr.ASR``, so everything below the
backend construction is backend-agnostic: speaker attribution and
signal emission are shared.

Usage:
    moss apps test sensors/listener
"""
import asyncio
import logging
import threading
import time

import dotenv
dotenv.load_dotenv()

from ghoshell_moss.contracts.asr import ASR
from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.topics.audio import SpeechTopic
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.miniaudio_capture import MiniAudioCaptureSource
from ghoshell_moss.core.blueprint.mindflow import unique_id

from framework.hearing.recognize.backends import (
    ContextualVolcengineASR,
    ContextualVolcengineASRConfig,
)

from framework.audio import (
    RoleAudioTransport,
)

from framework.hearing.capture.gate import MicGate, start_hotkeys, run_stdin_reader

from listener_config import ListenerConfig

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.hearing.contracts.speaker import UtteranceAudio
from framework.hearing.contracts import UtteranceSignal
from framework.topics.utterance import UtteranceTopic
from framework.hearing.recognize.attribution import (
    NullEmbeddingBackend,
    RecognizerVoiceprintRepository,
    SpeakerEmbeddingBackend,
    SpeakerIdentityService,
)
from framework.identity import VoiceRecognizer

from framework.hearing.policy.config import AsrHotwordsConfig

from pipeline_assembly import _ChunkFeeder, create_pipeline


class _RolePrefixLogger(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return f"[{self.extra['role']}] {msg}", kwargs


# listener.yml (cell_workspace configs) 在 main() 启动时载入并覆盖模块级缺省;
# 模块级只是兜底, 让单测/离线调用函数时无需 Matrix。
_LISTENER_CFG = ListenerConfig()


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


def _create_asr_backend(
    *,
    backend: str,
    cfg_store: YamlConfigStore,
    logger,
    static_hotwords: list[str],
) -> ASR:
    """根据配置选择 ASR 后端: funasr (LAN streaming) 或 volcengine (cloud)。

    两后端共享同一份 static_hotwords(人名 + asr_hotwords.yml),行为一致。
    """
    if backend == "funasr":
        from framework.hearing.recognize.backends import FunASRConfig, FunASRWebSocket

        config = cfg_store.get(FunASRConfig)
        logger.info("ASR backend: funasr (LAN streaming)")
        return FunASRWebSocket(
            config=config,
            hotwords=static_hotwords,
            logger=logger,
        )

    volcengine_config = ContextualVolcengineASRConfig(
        sample_rate=16000,
        end_window_size=700,
        hotwords=static_hotwords,
    )
    logger.info("ASR backend: volcengine (cloud)")
    return ContextualVolcengineASR(config=volcengine_config, logger=logger)


async def main(matrix: Matrix) -> None:
    base_logger = matrix.logger or logging.getLogger("moss.listener")
    base_logger.info("Listener app starting")

    cfg_store = YamlConfigStore(matrix.cell_workspace.configs())

    # -- listener.yml: 部署级开关(有无 ambient 通道/ASR 后端) --
    global _LISTENER_CFG
    _LISTENER_CFG = cfg_store.get_or_create(ListenerConfig())
    base_logger.info(
        "listener config: ambient_channel=%s asr_backend=%s",
        _LISTENER_CFG.ambient_channel,
        _LISTENER_CFG.asr_backend,
    )

    roles = _LISTENER_CFG.roles()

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

    # 默认热词 = 已注册人名(PersonRegistry) + asr_hotwords.yml(术语/专名),
    # 去重保序。两后端共享同一份,per-connection 下发。要加词改 asr_hotwords.yml。
    static_hotwords: list[str] = []
    for ref in person_registry.list(enabled_only=True):
        name = identity_service.resolve_name(ref.person_id)
        if name:
            static_hotwords.append(name)
    static_hotwords.extend(matrix.configs.get(AsrHotwordsConfig).words)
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
    attr_timeout = _LISTENER_CFG.attribution_timeout

    # -- mic gate (primary only, mic-key-retirement: audio_capture 闸门已删) --
    # listener 自持三态闸门(软件静音): gate close 边沿直接 set abort_event,
    # pipeline 在下个 ASR segment 边界 abort 当前 utterance。MicKeyTopic 已退役,
    # MicGate 不再发布 topic, 只持内部状态机; 边沿检测在 _gate_loop 内 is_open
    # 前后对比完成。
    gate: MicGate | None = None
    gate_open_event: asyncio.Event | None = None
    gate_close_event: asyncio.Event | None = None
    gate_tasks: list[asyncio.Task] = []
    hotkey_listeners: list = []
    if "primary" in roles:
        gate = MicGate(
            logger=base_logger,
            initial_open=(_LISTENER_CFG.mic_mode == "always_open"),
        )
        loop = asyncio.get_running_loop()
        gate_events: asyncio.Queue[str] = asyncio.Queue()
        gate_open_event = asyncio.Event()
        gate_close_event = asyncio.Event()
        if gate.is_open:
            gate_open_event.set()
        else:
            gate_close_event.set()

        def emit(cmd: str) -> None:
            # pynput 回调在自己线程里, 必须线程安全投递回事件循环。
            loop.call_soon_threadsafe(gate_events.put_nowait, cmd)

        async def _gate_loop() -> None:
            while True:
                cmd = await gate_events.get()
                was_open = gate.is_open
                gate.apply(cmd)
                if gate.is_open != was_open:
                    if gate.is_open:
                        gate_open_event.set()
                        gate_close_event.clear()
                    else:
                        gate_close_event.set()
                        gate_open_event.clear()

        hotkey_listeners = start_hotkeys(emit, base_logger)
        gate_tasks = [
            asyncio.create_task(_gate_loop()),
            asyncio.create_task(run_stdin_reader(emit, base_logger)),
        ]
        base_logger.info(
            "Mic gate (listener): mode=%s, initial state=%s — "
            "F1/page_up=常开, F2/page_down=静音, hold right-Option=PTT, stdin o/m",
            _LISTENER_CFG.mic_mode, gate.state,
        )

    try:
        await asyncio.gather(
            *(
                run_pipeline(
                    matrix=matrix,
                    role=role,
                    logger=(_RolePrefixLogger(base_logger, {"role": role}) if role else base_logger),
                    stale_seconds=3.0 if role == "primary" else 300.0,
                    attribution_timeout=attr_timeout,
                    speaker_service=SpeakerIdentityService(
                        shared_backend, repo=voiceprint_repo, session_id=unique_id()
                    ),
                    static_hotwords=static_hotwords,
                    gate=gate if role == "primary" else None,
                    gate_open_event=gate_open_event if role == "primary" else None,
                    gate_close_event=gate_close_event if role == "primary" else None,
                )
                for role in roles
            ),
            return_exceptions=True,
        )
    finally:
        for task in gate_tasks:
            task.cancel()
        for listener in hotkey_listeners:
            listener.stop()
    base_logger.info("Listener app stopped")


def _handle_final_utterance(
    topic: UtteranceTopic,
    *,
    transport,
    role: str,
    logger,
) -> None:
    """Post-final: ambient 匿名命名 + 发布 SpeechTopic。"""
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


async def run_pipeline(
    *,
    matrix: Matrix,
    role: str,
    logger,
    stale_seconds: float,
    attribution_timeout: float,
    speaker_service: SpeakerIdentityService,
    static_hotwords: list[str],
    gate: MicGate | None = None,
    gate_open_event: asyncio.Event | None = None,
    gate_close_event: asyncio.Event | None = None,
) -> None:
    """一条 role pipeline: 订阅 audio/pcm/{role} → ASR → SpeechTopic/UtteranceSignal。

    Phase 5: 仲裁/停用词/应和决策移入 ghost 进程。listener 只负责 ASR + 声纹 +
    UtteranceSignal 发布(ghost 侧 HearingNucleus 消费后翻译为 wheel Impulse)。
    role 条件行为: primary 才持 mic 闸门(软件静音, gate close 边沿 set abort_event),
    ambient 才有匿名观众命名。双麦同收不去重——开放麦收到就发,佩戴者说话双发
    由 ghost 侧处理(或后续声纹预筛根治)。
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

    # -- ASR backend selection (all implement the ASR contract) --
    backend = _LISTENER_CFG.asr_backend.strip().lower()
    asr = _create_asr_backend(
        backend=backend, cfg_store=cfg_store, logger=logger, static_hotwords=static_hotwords,
    )

    def _on_signal(sig: UtteranceSignal) -> None:
        """将 UtteranceSignal 发布到 mindflow 信号总线,
        ghost 侧 HearingNucleus 消费后翻译为 wheel Impulse。"""
        signal = sig.to_signal(stale_timeout=stale_seconds)
        matrix.session.add_signal(signal)

    pipeline = create_pipeline(
        asr=asr,
        role=role,
        speaker_service=speaker_service,
        attribution_timeout=attribution_timeout,
        on_signal=_on_signal,
    )

    # -- main recognition loop --
    try:
        while True:
            logger.info("Waiting for speech...")

            # 闸门关时阻塞, 不消费 PCM(primary only, 软件静音)
            if gate is not None and not gate.is_open:
                logger.info(
                    "Mic gate closed — waiting for open "
                    "(F1/page_up=常开, hold right-Option=PTT)"
                )
                await gate_open_event.wait()
                logger.info("Mic gate opened — starting utterance cycle")

            # Per-utterance state
            abort_event = asyncio.Event()
            close_watcher: asyncio.Task | None = None
            if gate is not None:
                # gate close 边沿直接 set abort_event, pipeline 在下个 ASR
                # segment 边界 abort 当前 utterance(reason="gate_closed")。
                # 替代旧 MicKeyTopic mic_mute 边沿 + feeder flush 机制。
                # 每 utterance 起新 watcher, 结束 cancel。
                async def _watch_close() -> None:
                    await gate_close_event.wait()
                    abort_event.set()

                close_watcher = asyncio.create_task(_watch_close())

            feeder = _ChunkFeeder(
                consumer,
                capture_config.sample_rate,
                abort_event,
                logger,
            )
            await feeder.start()

            # 逐句 try（volcengine-asr-resilience，纯防御）
            utterance_failed = False
            try:
                topic = await pipeline.run_once(
                    feeder.read,
                    abort_event=abort_event,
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
                if close_watcher is not None:
                    close_watcher.cancel()
                await feeder.stop()

            if utterance_failed:
                await asyncio.sleep(1.0)
                continue

            if topic is None or topic.kind not in ("final", "aborted"):
                continue

            if topic.kind == "aborted":
                logger.info("Utterance aborted: reason=%s", topic.abort_reason)
                continue

            _handle_final_utterance(
                topic,
                transport=transport,
                role=role,
                logger=logger,
            )

    except asyncio.CancelledError:
        logger.info("Listener pipeline cancelled")
    except Exception:
        logger.exception("Listener pipeline error")
    finally:
        await consumer.close()
        await asr.close()
        logger.info("Listener pipeline stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
