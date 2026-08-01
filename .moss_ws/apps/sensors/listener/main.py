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
from ghoshell_moss.core.blueprint.matrix import CellType, Matrix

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


def compute_nondeliberate_map(
    *,
    active_sources: set[str],
    primary_source: str,
) -> dict[str, bool]:
    """给定活跃源集合和主源名，返回每个源的 force_nondeliberate 值。

    规则: 单源时不强制（自己就是主源）；多源时只有 primary_source 是 deliberate，
    其余强制 non-deliberate。primary_source 不在 active 中时，所有源都 deliberate。
    """
    multi = len(active_sources) > 1
    return {
        src: (multi and src != primary_source)
        for src in active_sources
    }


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
    person_names: list[str] = []
    for ref in person_registry.list(enabled_only=True):
        name = identity_service.resolve_name(ref.person_id)
        if name:
            person_names.append(name)
    hotwords_cfg = cfg_store.get(AsrHotwordsConfig)
    config_words = hotwords_cfg.flat_words
    app_names: list[str] = []
    for cell in matrix.list_cells().values():
        if cell.type == CellType.app:
            app_names.append(cell.name.split("/")[-1])
    hotwords = list(dict.fromkeys(person_names + config_words + app_names))
    base_logger.info(
        "Hotwords: %d total (persons=%d, config=%d, apps=%d)",
        len(hotwords), len(person_names), len(config_words), len(app_names),
    )
    base_logger.info("  persons: %s", ", ".join(person_names))
    for cat, words in hotwords_cfg.categories.items():
        base_logger.info("  config/%s: %s", cat, ", ".join(words))
    base_logger.info("  apps:    %s", ", ".join(app_names))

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

    # -- 装配: 动态感知音频源上线/下线, 每个 source 一条 pipeline --
    _SOURCE_CACHE_KEYS: dict[str, str] = {
        "apps/sensors/audio_capture/online": "mac",
        "apps/bodies/reachy_mini/online": "reachy_mini",
    }
    # primary 源由 listener.yml primary_source 配置（默认 "reachy_mini"）。
    # 仅当多源并存时，ambient 源才强制 non-deliberate；单源时它自己就是主源，正常读 gate。
    _PRIMARY_SOURCE = listener_cfg.primary_source.strip()
    _POLL_INTERVAL = 2.0

    cache = matrix.session.cache
    pipelines: dict[str, HearingPipeline] = {}
    tasks: dict[str, asyncio.Task] = {}

    def _detect_sources() -> set[str]:
        sources: set[str] = set()
        for cache_key, source_name in _SOURCE_CACHE_KEYS.items():
            if cache.get(cache_key) is not None:
                sources.add(source_name)
        return sources

    def _update_nondeliberate() -> None:
        for src, force in compute_nondeliberate_map(
            active_sources=set(pipelines.keys()),
            primary_source=_PRIMARY_SOURCE,
        ).items():
            pipelines[src].force_nondeliberate = force

    async def _add_source(source: str) -> None:
        base_logger.info("Audio source coming online: %s", source)
        p_logger = _SourcePrefixLogger(base_logger, {"source": source})
        asr = _create_asr_backend(
            backend=listener_cfg.asr_backend.strip().lower(),
            cfg_store=cfg_store,
            hotwords=hotwords,
            logger=p_logger,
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
            force_nondeliberate=False,
            logger=p_logger,
        )
        await pipeline.start()
        pipelines[source] = pipeline
        tasks[source] = asyncio.create_task(_run_pipeline(source, pipeline))
        _update_nondeliberate()
        base_logger.info("Audio source online: %s (total: %d)", source, len(pipelines))

    async def _remove_source(source: str) -> None:
        base_logger.info("Audio source going offline: %s", source)
        task = tasks.pop(source, None)
        pipeline = pipelines.pop(source, None)
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if pipeline is not None:
            await pipeline.stop()
        _update_nondeliberate()
        base_logger.info("Audio source offline: %s (total: %d)", source, len(pipelines))

    async def _run_pipeline(source: str, pipeline: HearingPipeline) -> None:
        try:
            await pipeline.run()
        except asyncio.CancelledError:
            raise
        except Exception:
            base_logger.exception("Pipeline %s exited unexpectedly", source)

    async def _watch_sources() -> None:
        while True:
            current = _detect_sources()
            active = set(pipelines.keys())

            for src in current - active:
                await _add_source(src)

            for src in active - current:
                await _remove_source(src)

            # 清理崩溃的 pipeline task
            for src in list(tasks):
                task = tasks[src]
                if task.done():
                    exc = task.exception()
                    if exc is not None:
                        base_logger.error("Pipeline %s crashed: %s", src, exc)
                    await _remove_source(src)

            await asyncio.sleep(_POLL_INTERVAL)

    try:
        await _watch_sources()
    finally:
        for src in list(pipelines):
            await _remove_source(src)
        gate.stop()
    base_logger.info("Listener app stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
