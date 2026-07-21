"""Listener App — ASR consumer (multi backend).

Consumes PCM streams from audio sources, feeds them to an ASR backend, publishes
SpeechTopic on final recognition, emits UtteranceSignal to mindflow.

Phase 5: 仲裁/停用词/应和决策移入 ghost 进程(HearingNucleus),
listener 只负责 ASR + 声纹 + 话题发布 + UtteranceSignal 信号发布。

deliberate-speech-model: 所有音频源平等对待，按 listener.yml 的 sources 列表
订阅 audio/pcm/{source} 流；ECAPA 声纹模型全进程共享一份(embed 加锁串行)，
匿名聚类仍按 source 独立(每 pipeline 一个 SpeakerIdentityService)。

The backend is selected at startup by listener.yml asr_backend:
  - funasr     (default) — self-hosted Fun-ASR-Nano streaming WS (LAN).
  - volcengine           — cloud streaming ASR (needs VOLCENGINE_BM_ASR_*).

All implement ghoshell_moss.contracts.asr.ASR, so everything below the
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


class _SourcePrefixLogger(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return f"[{self.extra['source']}] {msg}", kwargs


class _SerializedEmbeddingBackend(SpeakerEmbeddingBackend):
    """embed 加锁串行的包装: 多 pipeline 经 asyncio.to_thread 并发调声纹归属,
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

    # -- listener.yml: 部署级开关(订阅源列表/ASR 后端) --
    listener_cfg = cfg_store.get_or_create(ListenerConfig())
    base_logger.info(
        "listener config: sources=%s asr_backend=%s",
        listener_cfg.sources,
        listener_cfg.asr_backend,
    )

    sources = listener_cfg.sources

    # -- identity(人名解析), 各 pipeline 只读共享 --
    identity_storage = matrix.workspace.runtime().sub_storage("identity")
    person_registry = PersonRegistry(identity_storage)
    profile_store = ProfileStore(identity_storage)
    voice_recognizer = VoiceRecognizer(identity_storage, person_registry)
    identity_service = IdentityService(profile_store, [voice_recognizer], person_registry)

    # -- speaker attribution (ECAPA 声纹): 全进程只加载一份 --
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

    attr_timeout = listener_cfg.attribution_timeout

    # -- mic gate (listener 级共享, 所有 source pipeline 共同服从) --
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
                    source=source,
                    listener_cfg=listener_cfg,
                    cfg_store=cfg_store,
                    logger=_SourcePrefixLogger(base_logger, {"source": source}),
                    stale_seconds=3.0,
                    attribution_timeout=attr_timeout,
                    speaker_service=SpeakerIdentityService(
                        shared_backend, repo=voiceprint_repo, session_id=unique_id()
                    ),
                    person_registry=person_registry,
                    resolve_name=identity_service.resolve_name,
                    gate=gate,
                )
                for source in sources
            ),
            return_exceptions=True,
        )
    finally:
        gate.stop()
    base_logger.info("Listener app stopped")


async def run_pipeline(
    *,
    matrix: Matrix,
    source: str,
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
    """一条 source pipeline: 订阅 audio/pcm/{source} → ASR → SpeechTopic/UtteranceSignal。

    deliberate-speech-model: 所有音频源平等，不做 role 区分。闸门为 listener 级共享，
    所有 source pipeline 共同服从同一个闸门——gate 关时阻塞 PCM 消费(软件静音)，
    gate 开时所有 source 同等识别。声纹匿名聚类按 source 独立。
    """
    stream_key = f"audio/pcm/{source}"
    logger.info("Listener source=%s (subscribing %s)", source, stream_key)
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
        source=source,
        stale_seconds=stale_seconds,
        silence_timeout=5.0,
        attribution_timeout=attribution_timeout,
    )

    # -- main recognition loop --
    try:
        while True:
            logger.info("Waiting for speech...")

            # 闸门关时阻塞, 不消费 PCM(软件静音)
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
