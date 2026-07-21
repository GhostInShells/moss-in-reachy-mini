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

import dotenv

from ghoshell_moss.contracts.asr import ASR
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import unique_id
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport

from recognize.backends import (
    ContextualVolcengineASR,
    ContextualVolcengineASRConfig,
)

from gate import MicGate

from listener_config import ListenerConfig

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.identity.attribution import (
    NullEmbeddingBackend,
    RecognizerVoiceprintRepository,
    SpeakerEmbeddingBackend,
    SpeakerIdentityService,
    UtteranceAudio,
)
from framework.identity import VoiceRecognizer

from policy.asr_hotwords import AsrHotwordsConfig

from _pcm import _resample, _unpack_pcm
from recognize.pipeline import UtterancePipeline
from recognize.turn_policy import SilenceThresholdPolicy


class _RolePrefixLogger(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return f"[{self.extra['role']}] {msg}", kwargs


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
    person_registry: PersonRegistry,
    resolve_name,
) -> ASR:
    """根据配置选择 ASR 后端: funasr (LAN streaming) 或 volcengine (cloud)。

    两后端共享同一份 hotwords(已注册人名 + asr_hotwords.yml),内部构造。
    """
    hotwords: list[str] = []
    for ref in person_registry.list(enabled_only=True):
        name = resolve_name(ref.person_id)
        if name:
            hotwords.append(name)
    hotwords.extend(cfg_store.get(AsrHotwordsConfig).words)
    hotwords = list(dict.fromkeys(hotwords))
    logger.info("Hotwords (%d): %s", len(hotwords), ", ".join(hotwords))

    if backend == "funasr":
        from recognize.backends import FunASRConfig, FunASRWebSocket

        config = cfg_store.get(FunASRConfig)
        logger.info("ASR backend: funasr (LAN streaming)")
        return FunASRWebSocket(
            config=config,
            hotwords=hotwords,
            logger=logger,
        )

    volcengine_config = ContextualVolcengineASRConfig(
        sample_rate=16000,
        end_window_size=700,
        hotwords=hotwords,
    )
    logger.info("ASR backend: volcengine (cloud)")
    return ContextualVolcengineASR(config=volcengine_config, logger=logger)


async def main(matrix: Matrix) -> None:
    dotenv.load_dotenv()

    base_logger = matrix.logger or logging.getLogger("moss.listener")
    base_logger.info("Listener app starting")

    cfg_store = YamlConfigStore(matrix.cell_workspace.configs())

    # -- listener.yml: 部署级开关(有无 ambient 通道/ASR 后端) --
    listener_cfg = cfg_store.get_or_create(ListenerConfig())
    base_logger.info(
        "listener config: ambient_channel=%s asr_backend=%s",
        listener_cfg.ambient_channel,
        listener_cfg.asr_backend,
    )

    roles = listener_cfg.roles()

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

    # -- speaker attribution (ECAPA 声纹): 全进程只加载一份 --
    # 重模型(~235MB)启动时加载一次, app 合并(5→3)后双 role pipeline 共享;
    # 权重落在 workspace 的 runtime/models/speaker 下(经 Workspace 抽象路由,
    # 不硬编码裸路径),本地优先离线加载。加载失败则优雅降级为
    # NullEmbeddingBackend,listener 仍正常出 ASR,speaker_id 退为 unknown。
    speaker_model_dir = (
        matrix.workspace.runtime().sub_storage("models").sub_storage("speaker").abspath()
    )
    try:
        from framework.identity.attribution.ecapa_backend import EcapaEmbeddingBackend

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
    attr_timeout = listener_cfg.attribution_timeout

    # -- mic gate (primary only, mic-key-retirement: audio_capture 闸门已删) --
    # listener 自持三态闸门(软件静音): gate close 边沿直接 set abort_event,
    # pipeline 在下个 ASR segment 边界 abort 当前 utterance。MicKeyTopic 已退役,
    # MicGate 不再发布 topic, 只持内部状态机; 边沿检测在 _gate_loop 内 is_open
    # 前后对比完成。
    gate: MicGate | None = None
    if "primary" in roles:
        gate = MicGate(
            logger=base_logger,
            initial_open=(listener_cfg.mic_mode == "always_open"),
        )
        await gate.start()
        base_logger.info(
            "Mic gate (listener): mode=%s, initial state=%s — "
            "F1/page_up=常开, F2/page_down=静音, hold right-Option=PTT, stdin o/m",
            listener_cfg.mic_mode, gate.state,
        )

    try:
        await asyncio.gather(
            *(
                run_pipeline(
                    matrix=matrix,
                    role=role,
                    listener_cfg=listener_cfg,
                    cfg_store=cfg_store,
                    logger=(_RolePrefixLogger(base_logger, {"role": role}) if role else base_logger),
                    stale_seconds=3.0 if role == "primary" else 300.0,
                    attribution_timeout=attr_timeout,
                    speaker_service=SpeakerIdentityService(
                        shared_backend, repo=voiceprint_repo, session_id=unique_id()
                    ),
                    person_registry=person_registry,
                    resolve_name=identity_service.resolve_name,
                    gate=gate if role == "primary" else None,
                )
                for role in roles
            ),
            return_exceptions=True,
        )
    finally:
        if gate:
            gate.stop()
    base_logger.info("Listener app stopped")


async def run_pipeline(
    *,
    matrix: Matrix,
    role: str,
    listener_cfg: ListenerConfig,
    cfg_store: YamlConfigStore,
    logger,
    stale_seconds: float,
    attribution_timeout: float,
    speaker_service: SpeakerIdentityService,
    person_registry: PersonRegistry,
    resolve_name,
    gate: MicGate | None = None,
) -> None:
    """一条 role pipeline: 订阅 audio/pcm/{role} → ASR → SpeechTopic/UtteranceSignal。

    Phase 5: 仲裁/停用词/应和决策移入 ghost 进程。listener 只负责 ASR + 声纹 +
    UtteranceSignal 发布(ghost 侧 HearingNucleus 消费后翻译为 wheel Impulse)。
    role 条件行为: primary 才持 mic 闸门(软件静音, gate close 边沿 set abort_event),
    ambient 才有匿名观众命名。双麦同收不去重——开放麦收到就发,佩戴者说话双发
    由 ghost 侧处理(或后续声纹预筛根治)。
    """
    # -- PCM stream: 直接订阅 audio_capture 发布的流 --
    stream_key = f"audio/pcm/{role}" if role else "audio/pcm"
    logger.info("Listener role=%s (subscribing %s)", role, stream_key)
    stream = matrix.session.get_stream(stream_key, maxsize=128)
    await stream.__aenter__()

    # -- ASR backend selection (all implement the ASR contract) --
    backend = listener_cfg.asr_backend.strip().lower()
    asr = _create_asr_backend(
        backend=backend, cfg_store=cfg_store, logger=logger,
        person_registry=person_registry, resolve_name=resolve_name,
    )

    # -- transport for SpeechTopic publishing only (PCM stream is stream above) --
    pub_transport = MatrixAudioTransport(matrix=matrix)

    pipeline = UtterancePipeline(
        asr=asr,
        turn_policy=SilenceThresholdPolicy(),
        attributor=speaker_service,
        transport=pub_transport,
        session=matrix.session,
        channel=role or "primary",
        stale_seconds=stale_seconds,
        silence_timeout=5.0,
        attribution_timeout=attribution_timeout,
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
                await gate.wait_open()
                logger.info("Mic gate opened — starting utterance cycle")

            # Per-utterance state
            abort_event = asyncio.Event()
            if gate is not None:
                gate.on_close(lambda: abort_event.set())

            async def read_chunk():
                try:
                    sample = await stream.__anext__()
                except StopAsyncIteration:
                    return None
                samples, rate = _unpack_pcm(sample.payload)
                return _resample(samples, rate)

            # 逐句 try（volcengine-asr-resilience，纯防御）
            # run_once 期间 pipeline 内部直接发 SpeechTopic + Signal;
            # 返回值仅用于判断 continue。
            utterance_failed = False
            try:
                await pipeline.run_once(
                    read_chunk,
                    abort_event=abort_event,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Recognition failed for this utterance, dropping (pipeline stays up)"
                )
                utterance_failed = True
            finally:
                if gate is not None:
                    gate.on_close(None)

            if utterance_failed:
                await asyncio.sleep(1.0)

    except asyncio.CancelledError:
        logger.info("Listener pipeline cancelled")
    except Exception:
        logger.exception("Listener pipeline error")
    finally:
        await stream.__aexit__(None, None, None)
        await asr.close()
        logger.info("Listener pipeline stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
