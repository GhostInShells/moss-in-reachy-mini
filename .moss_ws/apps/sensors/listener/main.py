"""Listener App — ASR consumer (dual backend).

Consumes PCM stream from audio_capture, feeds it to an ASR backend, publishes
SpeechTopic on final recognition, emits AudioSignal to mindflow.

The backend is selected at startup by ``LISTENER_ASR_BACKEND``:
  - ``volcengine`` (default) — cloud streaming ASR.
  - ``qwen``                 — on-device Qwen3-ASR (energy-VAD segmentation).

Both implement ``ghoshell_moss.contracts.asr.ASR``, so everything below the
backend construction is backend-agnostic: TTS gating, speaker attribution and
signal emission are shared.

Usage:
    moss apps test sensors/listener
    LISTENER_ASR_BACKEND=qwen moss apps test sensors/listener
"""
import asyncio
import logging
import math
import os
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
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport
from ghoshell_moss.host.speech.capture.miniaudio_capture import MiniAudioCaptureSource
from ghoshell_moss.message import Message
from ghoshell_moss.core.blueprint.mindflow import Signal, Priority, unique_id

from qwen_asr_engine import QwenASR
from volcengine_ctx_asr import ContextualVolcengineASR, ContextualVolcengineASRConfig

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.speaker import (
    NullEmbeddingBackend,
    RecognizerVoiceprintRepository,
    SpeakerIdentityService,
    UtteranceAudio,
    VoiceRecognizer,
)

# ASR 期望的采样率 (16kHz 是语音识别的行业标准)
_ASR_SAMPLE_RATE = 16000

# 发给 mindflow 的 ASR signal 保鲜期(秒)。被高优事件(如声纹录入的 hold 占用)
# 压制后堆在 nucleus buffer 里的语音包,超过这个时间未被消费就丢弃,
# 避免占用解除后积压的旧语音挨个回放去打扰大脑。
_SIGNAL_STALE_SECONDS = float(os.environ.get("LISTENER_SIGNAL_STALE_SECONDS", "3.0"))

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
# 每轮识别前从 SpeechTopic window 取最近几句对话拼进 context 帮助消歧。0 表示不带对话。
_ASR_CONTEXT_TURNS = int(os.environ.get("LISTENER_ASR_CONTEXT_TURNS", "4"))
# 可选:火山控制台预建热词表 ID。
_ASR_BOOSTING_TABLE_ID = os.environ.get("LISTENER_ASR_BOOSTING_TABLE_ID", "")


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
) -> AsyncIterable[np.ndarray]:
    """Yield resampled np.ndarray samples from AudioSequentialConsumer.

    Uses an internal asyncio.Queue buffer so that ``aclose()`` (called when
    ``asr.recognize()`` finishes) does NOT reach ``consumer.__anext__()``
    and silently drop a chunk.

    Monitors TTS playback state in real time. If TTS starts speaking mid-feed,
    sets ``abort_event`` and stops yielding so ASR receives an early EOF.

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


async def main(matrix: Matrix) -> None:
    logger = matrix.logger or logging.getLogger("moss.listener")
    logger.info("Listener app starting")

    # -- transport & source (consumer only, do not start capture) --
    transport: AudioTransport = MatrixAudioTransport(matrix=matrix)
    capture_config = AudioCaptureConfig()
    source = MiniAudioCaptureSource(transport=transport, config=capture_config)
    consumer = source.new_sequential_consumer(max_queue_frames=128)
    await consumer.start()
    logger.info("Audio sequential consumer started")

    # -- Subscribe to AudioRuntimeTopic for TTS gating --
    runtime_window = transport.topic_window(AudioRuntimeTopic, max_size=10)
    logger.info("Subscribed to AudioRuntimeTopic window for TTS gating")

    # -- ASR backend selection (both implement the ASR contract) --
    # LISTENER_ASR_BACKEND=volcengine (default, cloud streaming) | qwen (on-device).
    backend = os.environ.get("LISTENER_ASR_BACKEND", "volcengine").strip().lower()
    # volcengine_ctx: 非 None 时表示当前后端支持上下文注入,主循环据此刷新 context。
    volcengine_ctx: ContextualVolcengineASR | None = None
    if backend == "qwen":
        # Qwen force-language via LANGUAGE ("Chinese"/"English"), else auto-detect.
        language = os.environ.get("LANGUAGE") or None
        asr: ASR = QwenASR(logger=logger, language=language)
        logger.info("ASR backend: qwen (on-device)")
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

    # -- speaker attribution (ECAPA 声纹) --
    # 重模型只在启动时加载一次;权重落在 workspace 的 runtime/models/speaker 下
    # (经 Workspace 抽象路由,不硬编码裸路径),本地优先离线加载。
    # 加载失败则优雅降级为 NullEmbeddingBackend,listener 仍正常出 ASR,
    # speaker_id 退为 unknown。
    speaker_model_dir = (
        matrix.workspace.runtime().sub_storage("models").sub_storage("speaker").abspath()
    )
    try:
        from framework.speaker.ecapa_backend import EcapaEmbeddingBackend

        speaker_backend = await asyncio.to_thread(
            EcapaEmbeddingBackend, model_dir=str(speaker_model_dir)
        )
        logger.info("ECAPA speaker backend loaded")
    except Exception:
        logger.exception("ECAPA unavailable — speaker attribution falls back to unknown")
        speaker_backend = NullEmbeddingBackend()

    # 持久声纹识别(person:)：从 identity 库只读加载离线录入的声纹。
    # 声纹由 `scripts.enroll_voice` 离线写盘，listener 运行时只 match，从不写入。
    # VoiceRecognizer 启动遍历 persons.jsonl(enabled) 读 embeddings/voice_ecapa.json；
    # 库里没有声纹则 match 恒空，自然只出匿名 cluster。
    identity_storage = matrix.workspace.runtime().sub_storage("identity")
    person_registry = PersonRegistry(identity_storage)
    profile_store = ProfileStore(identity_storage)
    voice_recognizer = VoiceRecognizer(identity_storage, person_registry)
    identity_service = IdentityService(profile_store, [voice_recognizer], person_registry)
    voiceprint_repo = RecognizerVoiceprintRepository(
        voice_recognizer, identity_service.resolve_name
    )
    speaker_service = SpeakerIdentityService(
        speaker_backend, repo=voiceprint_repo, session_id=unique_id()
    )

    # -- volcengine 上下文来源:静态热词 + 最近对话 window --
    # 静态热词 = 已注册人名(PersonRegistry) + 机器人名字/领域词(LISTENER_ASR_HOTWORDS)。
    # 最近对话订阅 SpeechTopic window:listener 自己发的 human 语音与 speech_module 发的
    # ghost 语音都在里面,每轮识别前取最近几句拼进 context。
    static_hotwords: list[str] = []
    dialogue_window = None
    if volcengine_ctx is not None:
        for ref in person_registry.list(enabled_only=True):
            name = identity_service.resolve_name(ref.person_id)
            if name:
                static_hotwords.append(name)
        static_hotwords.extend(_ASR_STATIC_HOTWORDS)
        dialogue_window = transport.topic_window(SpeechTopic, max_size=8)
        logger.info(
            "ASR context sources ready: %d static hotwords, dialogue window (turns=%d)",
            len(static_hotwords),
            _ASR_CONTEXT_TURNS,
        )

    # -- main recognition loop --
    try:
        while True:
            logger.info("Waiting for speech...")

            # Pre-call gate: don't start ASR while TTS is playing.
            # Drain residual audio while waiting so TTS echoes don't pile up.
            # Limit drain to avoid clearing user's new speech.
            while _is_tts_playing(runtime_window, logger):
                logger.debug("TTS is playing, holding ASR...")
                drained = await _drain_consumer(consumer, timeout=0.05, max_chunks=3)
                if drained:
                    logger.debug("Drained %d residual chunk(s) while TTS active", drained)
                await asyncio.sleep(0.05)

            # Fresh abort flag and utterance id for this utterance.
            abort_event = asyncio.Event()
            utterance_id = unique_id()
            started_emitted = False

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
            )
            _last_asr_text = None
            async for result in _iter_with_silence_timeout(asr.recognize(audio_gen), logger):
                if result.text and (result.text != _last_asr_text or result.is_final):
                    logger.info("ASR partial: %s (final=%s)", result.text, result.is_final)
                    _last_asr_text = result.text

                # Emit SPEECH_STARTED on the first intermediate result for
                # attention preemption (incomplete impulse with interrupt=True).
                # Streaming backends (volcengine) carry partial text here; batch
                # backends (qwen) fire an empty onset marker — the action alone
                # drives barge-in, text arrives with the final.
                if not result.is_final and not started_emitted:
                    started_meta = AudioSignal(action=AudioAction.SPEECH_STARTED)
                    sig = Signal(
                        id=utterance_id,
                        name=started_meta.signal_name(),
                        priority=Priority.WARNING,
                        messages=[Message.new().with_content(result.text)],
                        description=f"Speech: {result.text}",
                        metadata=started_meta.model_dump(exclude_defaults=True, exclude_none=True),
                        complete=False,
                        stale_timeout=_SIGNAL_STALE_SECONDS,
                    )
                    matrix.session.add_signal(sig)
                    started_emitted = True
                    logger.info("Emitted SPEECH_STARTED signal (utterance=%s)", utterance_id)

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

                    # 2. Publish SpeechTopic
                    speech_topic = SpeechTopic(
                        text=result.text,
                        speaker_id=speaker_id,
                        speaker_name=speaker_name,
                        role="human",
                        timestamp=time.monotonic(),
                    )
                    transport.pub_topic(speech_topic)
                    logger.info("Published SpeechTopic: %s", result.text)

                    # 3. Emit AudioSignal (SPEECH_FINAL) to mindflow
                    audio_meta = AudioSignal(
                        action=AudioAction.SPEECH_FINAL,
                        speech_topic=speech_topic,
                    )
                    sig = Signal(
                        id=utterance_id,
                        name=audio_meta.signal_name(),
                        priority=Priority.WARNING,
                        messages=[Message.new("speech", name=speaker_name or None).with_content(result.text)],
                        description=f"Speech: {result.text}",
                        metadata=audio_meta.model_dump(exclude_defaults=True, exclude_none=True),
                        complete=True,
                        stale_timeout=_SIGNAL_STALE_SECONDS,
                    )
                    matrix.session.add_signal(sig)
                    logger.info("Emitted SPEECH_FINAL signal (utterance=%s)", utterance_id)
                    utterance_published = True
                    break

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
        logger.info("Listener app cancelled")
    except Exception:
        logger.exception("Listener app error")
    finally:
        await consumer.close()
        await asr.close()
        logger.info("Listener app stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
