"""Listener App — ASR consumer (multi backend).

Consumes PCM streams from audio sources, feeds them to an ASR backend, publishes
SpeechTopic on final recognition, emits HearingSignal to mindflow.

Phase 5: 仲裁/停用词/应和决策移入 ghost 进程(HearingNucleus),
listener 只负责 ASR + 声纹 + 话题发布 + HearingSignal 信号发布。

deliberate-speech-model: 所有音频源平等对待，通过 session cache 探测就位源
再订阅 audio/pcm/{source} 流；ECAPA 声纹模型全进程共享一份(embed 加锁串行)，
匿名聚类仍按 source 独立(每 pipeline 一个 VoiceprintSpeakerAttributor)。

The backend is selected at startup by listener.yml asr_backend:
  - volcengine (default) — cloud streaming ASR (needs VOLCENGINE_BM_ASR_*).
  - funasr               — self-hosted Fun-ASR-Nano streaming WS (LAN).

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

from recognize.backends import (
    ContextualVolcengineASR,
    ContextualVolcengineASRConfig,
)

from gate import MicGate

from listener_config import ListenerConfig

from framework.audio.role_transport import SourceAudioTransport
from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.identity.attribution import (
    NullEmbeddingBackend,
    SpeakerEmbeddingBackend,
    UtteranceAudio,
    VoiceprintSpeakerAttributor,
    VoiceprintStore,
)

from policy.asr_hotwords import AsrHotwordsConfig

from recognize.pipeline import HearingPipeline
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

    volcengine_config = cfg_store.get(ContextualVolcengineASRConfig)
    logger.info("ASR backend: volcengine (cloud), end_window_size=%s", volcengine_config.end_window_size)
    return ContextualVolcengineASR(config=volcengine_config, hotwords=hotwords, logger=logger)


async def main(matrix: Matrix) -> None:
    dotenv.load_dotenv()

    base_logger = matrix.logger or logging.getLogger("moss.listener")
    base_logger.info("Listener app starting")

    cfg_store = YamlConfigStore(matrix.cell_workspace.configs())

    # -- listener.yml --
    listener_cfg = cfg_store.get_or_create(ListenerConfig())
    base_logger.info("listener config: asr_backend=%s", listener_cfg.asr_backend)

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
        "F1/page_up=attentive, F2/page_down=passive, hold right-Option=PTT, stdin o/m",
        listener_cfg.deliberate_mode, gate.state,
    )

    # -- 装配: 从 cache 探测就位音频源, 每个 source 一条 pipeline --
    _SOURCE_CACHE_KEYS: dict[str, str] = {
        "apps/sensors/audio_capture/online": "mac",
        "apps/bodies/reachy_mini/online": "reachy_mini",
    }
    cache = matrix.session.cache
    sources: list[str] = []
    for cache_key, source_name in _SOURCE_CACHE_KEYS.items():
        if cache.get(cache_key) is not None:
            sources.append(source_name)
    if not sources:
        base_logger.warning("No audio sources detected via cache")
    base_logger.info("Detected audio sources: %s", sources)

    # primary 源的 source name 是 "mac"（来自 audio_capture 私有麦），
    # 其他源（如 "reachy_mini" 板载麦）是 ambient。
    # 仅当多源并存时，ambient 源才强制 non-deliberate；单源时它自己就是主源，正常读 gate。
    _primary_source = _SOURCE_CACHE_KEYS.get("apps/sensors/audio_capture/online", "mac")
    _multi_source = len(sources) > 1

    pipelines: list[HearingPipeline] = []
    for source in sources:
        logger = _SourcePrefixLogger(base_logger, {"source": source})
        asr = _create_asr_backend(
            backend=listener_cfg.asr_backend.strip().lower(),
            cfg_store=cfg_store,
            hotwords=hotwords,
            logger=logger,
        )
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(),
            config=listener_cfg,
            source=source,
            attributor=VoiceprintSpeakerAttributor(
                shared_backend, repo=voiceprint_store
            ),
            transport=SourceAudioTransport(matrix=matrix, source_name=source),
            session=matrix.session,
            gate=gate,
            force_nondeliberate=(_multi_source and source != _primary_source),
            logger=logger,
        )
        await pipeline.start()
        pipelines.append(pipeline)

    # -- 运行: 所有 pipeline 并发 run --
    try:
        await asyncio.gather(*(p.run() for p in pipelines))
    finally:
        for p in pipelines:
            await p.stop()
        gate.stop()
    base_logger.info("Listener app stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
