"""Listener App — ASR consumer (multi backend).

Consumes PCM streams from audio sources, feeds them to an ASR backend, publishes
SpeechTopic on final recognition, emits UtteranceSignal to mindflow.

Phase 5: 仲裁/停用词/应和决策移入 ghost 进程(HearingNucleus),
listener 只负责 ASR + 声纹 + 话题发布 + UtteranceSignal 信号发布。

deliberate-speech-model: 所有音频源平等对待，按 listener.yml 的 sources 列表
订阅 audio/pcm/{source} 流；ECAPA 声纹模型全进程共享一份(embed 加锁串行)，
匿名聚类仍按 source 独立(每 pipeline 一个 VoiceprintSpeakerAttributor)。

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
    SpeakerEmbeddingBackend,
    UtteranceAudio,
    VoiceprintSpeakerAttributor,
    VoiceprintStore,
)

from policy.asr_hotwords import AsrHotwordsConfig

from recognize.pipeline import UtterancePipeline
from recognize.turn_policy import SilenceThresholdPolicy


class _SourcePrefixLogger(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return f"[{self.extra['source']}] {msg}", kwargs


class _SerializedEmbeddingBackend(SpeakerEmbeddingBackend):
    """embed 加锁串行: 多 pipeline 经 asyncio.to_thread 并发调声纹归属,
    torch 模块不保证并发安全, 故用 threading.Lock。"""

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
    hotwords: list[str],
    logger,
) -> ASR:
    """ASR 后端工厂: funasr (LAN streaming) 或 volcengine (cloud)。
    热词由调用方构建好传入——不感知 PersonRegistry/resolve_name。
    """
    if backend == "funasr":
        from recognize.backends import FunASRConfig, FunASRWebSocket

        config = cfg_store.get(FunASRConfig)
        logger.info("ASR backend: funasr (LAN streaming)")
        return FunASRWebSocket(config=config, hotwords=hotwords, logger=logger)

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

    # -- listener.yml --
    listener_cfg = cfg_store.get_or_create(ListenerConfig())
    base_logger.info(
        "listener config: sources=%s asr_backend=%s",
        listener_cfg.sources,
        listener_cfg.asr_backend,
    )

    # -- identity --
    identity_storage = matrix.workspace.runtime().sub_storage("identity")
    person_registry = PersonRegistry(identity_storage)
    profile_store = ProfileStore(identity_storage)
    voiceprint_store = VoiceprintStore(identity_storage, person_registry)
    identity_service = IdentityService(profile_store, registry=person_registry)

    # -- hotwords --
    hotwords: list[str] = []
    for ref in person_registry.list(enabled_only=True):
        name = identity_service.resolve_name(ref.person_id)
        if name:
            hotwords.append(name)
    hotwords.extend(cfg_store.get(AsrHotwordsConfig).words)
    hotwords = list(dict.fromkeys(hotwords))
    base_logger.info("Hotwords (%d): %s", len(hotwords), ", ".join(hotwords))

    # -- ECAPA --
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

    # -- mic gate --
    gate = MicGate(
        logger=base_logger,
        initial_open=(listener_cfg.deliberate_mode != "ptt"),
    )
    await gate.start()
    base_logger.info(
        "Mic gate (listener): deliberate_mode=%s, initial state=%s — "
        "F1/page_up=常开, F2/page_down=静音, hold right-Option=PTT, stdin o/m",
        listener_cfg.deliberate_mode, gate.state,
    )

    # -- 装配: 每个 source 一条 pipeline(自持 stream/ASR/gate 生命周期) --
    pipelines: list[UtterancePipeline] = []
    for source in listener_cfg.sources:
        logger = _SourcePrefixLogger(base_logger, {"source": source})
        asr = _create_asr_backend(
            backend=listener_cfg.asr_backend.strip().lower(),
            cfg_store=cfg_store,
            hotwords=hotwords,
            logger=logger,
        )
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(),
            config=listener_cfg,
            source=source,
            attributor=VoiceprintSpeakerAttributor(
                shared_backend, repo=voiceprint_store
            ),
            transport=MatrixAudioTransport(matrix=matrix),
            session=matrix.session,
            gate=gate,
        )
        await pipeline.__aenter__()
        pipelines.append(pipeline)

    # -- 运行: 所有 pipeline 并发 run --
    try:
        await asyncio.gather(*(p.run() for p in pipelines))
    finally:
        for p in pipelines:
            await p.__aexit__(None, None, None)
        gate.stop()
    base_logger.info("Listener app stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
