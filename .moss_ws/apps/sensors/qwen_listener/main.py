"""Qwen Listener App — on-device ASR consumer.

Drop-in alternative to ``sensors/listener``: consumes the same PCM stream from
``sensors/audio_capture`` and emits the same outputs into the Ghost — only the
ASR backend differs (on-device Qwen3-ASR instead of cloud Volcengine).

Because Qwen3-ASR is not streaming on Mac (real streaming needs vLLM), this app
does its own energy-VAD segmentation: calibrate ambient noise, detect speech
onset, close an utterance after trailing silence, then transcribe the segment.

Outputs (identical to listener):
  - SPEECH_STARTED AudioSignal at VAD onset (attention preemption)
  - SpeechTopic + SPEECH_FINAL AudioSignal once the segment is transcribed

TTS gating: never transcribes while the speaker is playing, so the robot does
not hear its own voice.

Usage:
    moss apps test sensors/qwen_listener
    moss apps start sensors/qwen_listener
"""
import asyncio
import logging
import math
import os
import time

import dotenv
import numpy as np

dotenv.load_dotenv()
from scipy import signal

from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.core.mindflow.audio_signal import AudioAction, AudioSignal
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.topics.audio import AudioRuntimeTopic, SpeechTopic
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport
from ghoshell_moss.host.speech.capture.miniaudio_capture import MiniAudioCaptureSource
from ghoshell_moss.message import Message
from ghoshell_moss.core.blueprint.mindflow import Signal, Priority, unique_id

from qwen_asr_engine import QwenASR, QWEN_SAMPLE_RATE

# --- VAD config (energy-based; ported from the qwen-asr demo) ---
SILENCE_HANG_SEC = 0.8   # close a segment after this much trailing silence
MIN_SPEECH_SEC = 0.3     # ignore blips shorter than this
PREROLL_SEC = 0.2        # keep a little audio before speech starts
ENERGY_MULT = 3.0        # speech threshold = noise_rms * this
CALIBRATION_SEC = 1.0    # ambient-noise calibration window
LANGUAGE = None          # set "Chinese"/"English" to force a language


def _resample_to_16k_float(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample int16 PCM at *orig_sr* to 16 kHz float32 in [-1, 1]."""
    if orig_sr != QWEN_SAMPLE_RATE:
        g = math.gcd(orig_sr, QWEN_SAMPLE_RATE)
        up = QWEN_SAMPLE_RATE // g
        down = orig_sr // g
        samples = signal.resample_poly(samples.astype(np.float32), up, down)
    else:
        samples = samples.astype(np.float32)
    return (samples / 32768.0).astype(np.float32)


def _is_tts_playing(runtime_window, logger: logging.Logger | None = None) -> bool:
    """Whether the TTS speaker is currently playing.

    AudioRuntimeTopic is a state snapshot. Scan newest→oldest and trust the most
    recent ``speaker`` entry. ``QWEN_LISTENER_DISABLE_TTS_GATE=1`` disables the gate.
    """
    if os.environ.get("QWEN_LISTENER_DISABLE_TTS_GATE") == "1":
        return False
    for topic in reversed(runtime_window.values()):
        if topic.device_name == "speaker":
            if logger and topic.running:
                logger.info("TTS gate: speaker running=%s (window size=%d)", topic.running, len(runtime_window))
            return topic.running
    return False


def _emit_speech_started(matrix: Matrix, utterance_id: str, logger: logging.Logger) -> None:
    """Emit an incomplete SPEECH_STARTED signal for attention preemption.

    Qwen gives no partial text, so unlike listener we fire this at VAD onset with
    an empty payload — the action alone drives barge-in preemption.
    """
    meta = AudioSignal(action=AudioAction.SPEECH_STARTED)
    sig = Signal(
        id=utterance_id,
        name=meta.signal_name(),
        priority=Priority.WARNING,
        messages=[Message.new().with_content("")],
        description="Speech detected",
        metadata=meta.model_dump(exclude_defaults=True, exclude_none=True),
        complete=False,
    )
    matrix.session.add_signal(sig)
    logger.info("Emitted SPEECH_STARTED signal (utterance=%s)", utterance_id)


def _publish_final(
    matrix: Matrix,
    transport: AudioTransport,
    utterance_id: str,
    text: str,
    logger: logging.Logger,
) -> None:
    """Publish SpeechTopic and emit the SPEECH_FINAL signal (mirrors listener)."""
    speech_topic = SpeechTopic(
        text=text,
        speaker_id="human",
        speaker_name="User",
        role="human",
        timestamp=time.monotonic(),
    )
    transport.pub_topic(speech_topic)
    logger.info("Published SpeechTopic: %s", text)

    meta = AudioSignal(action=AudioAction.SPEECH_FINAL, speech_topic=speech_topic)
    sig = Signal(
        id=utterance_id,
        name=meta.signal_name(),
        priority=Priority.WARNING,
        messages=[Message.new().with_content(text)],
        description=f"Speech: {text}",
        metadata=meta.model_dump(exclude_defaults=True, exclude_none=True),
        complete=True,
    )
    matrix.session.add_signal(sig)
    logger.info("Emitted SPEECH_FINAL signal (utterance=%s)", utterance_id)


async def main(matrix: Matrix) -> None:
    logger = matrix.logger or logging.getLogger("moss.qwen_listener")
    logger.info("Qwen listener app starting")

    # -- transport & source (consumer only, do not start capture) --
    transport: AudioTransport = MatrixAudioTransport(matrix=matrix)
    capture_config = AudioCaptureConfig()
    source = MiniAudioCaptureSource(transport=transport, config=capture_config)
    consumer = source.new_sequential_consumer(max_queue_frames=128)
    await consumer.start()
    logger.info("Audio sequential consumer started (orig_sr=%d)", capture_config.sample_rate)

    # -- TTS gate via AudioRuntimeTopic snapshot window --
    runtime_window = transport.topic_window(AudioRuntimeTopic, max_size=10)

    # -- load the on-device ASR model --
    asr = QwenASR(logger=logger, language=LANGUAGE)
    await asr.ensure_loaded()

    # -- frame geometry (one bus chunk == one VAD frame) --
    frame_ms = capture_config.frame_duration_ms
    silence_hang_frames = max(1, int(SILENCE_HANG_SEC * 1000 / frame_ms))
    preroll_frames = max(1, int(PREROLL_SEC * 1000 / frame_ms))
    min_speech_frames = max(1, int(MIN_SPEECH_SEC * 1000 / frame_ms))
    calibration_frames = max(1, int(CALIBRATION_SEC * 1000 / frame_ms))

    # -- VAD state --
    threshold: float | None = None
    noise_samples: list[float] = []
    preroll: list[np.ndarray] = []
    speech: list[np.ndarray] = []
    in_speech = False
    silence_count = 0
    utterance_id: str | None = None

    logger.info("Calibrating ambient noise (~%.1fs of quiet)...", CALIBRATION_SEC)

    try:
        async for chunk in consumer:
            frame = _resample_to_16k_float(chunk.samples, capture_config.sample_rate)
            rms = float(np.sqrt(np.mean(frame ** 2)) + 1e-10)

            # Phase 1: calibrate ambient noise floor.
            if threshold is None:
                noise_samples.append(rms)
                if len(noise_samples) >= calibration_frames:
                    noise = float(np.median(noise_samples))
                    threshold = noise * ENERGY_MULT
                    logger.info("Noise RMS=%.5f, speech threshold=%.5f", noise, threshold)
                continue

            # TTS gate: while the robot speaks, drop everything and reset.
            if _is_tts_playing(runtime_window, logger):
                if in_speech:
                    logger.info("TTS started mid-utterance, dropping segment")
                in_speech = False
                speech = []
                preroll = []
                silence_count = 0
                utterance_id = None
                continue

            is_speech = rms > threshold

            if not in_speech:
                # Keep a short pre-roll so we don't clip the word onset.
                preroll.append(frame)
                if len(preroll) > preroll_frames:
                    preroll.pop(0)
                if is_speech:
                    in_speech = True
                    speech = list(preroll)
                    preroll = []
                    silence_count = 0
                    utterance_id = unique_id()
                    _emit_speech_started(matrix, utterance_id, logger)
            else:
                speech.append(frame)
                if is_speech:
                    silence_count = 0
                else:
                    silence_count += 1
                    if silence_count >= silence_hang_frames:
                        # End of utterance.
                        segment_frames = speech
                        seg_id = utterance_id
                        in_speech = False
                        speech = []
                        silence_count = 0
                        utterance_id = None

                        if len(segment_frames) < min_speech_frames:
                            logger.debug("Segment too short (%d frames), ignoring", len(segment_frames))
                            continue

                        wav = np.concatenate(segment_frames)
                        t0 = time.time()
                        text, lang = await asr.transcribe(wav)
                        dt = time.time() - t0
                        dur = len(wav) / QWEN_SAMPLE_RATE
                        logger.info("Transcribed [%s | %.1fs audio / %.1fs infer]: %s", lang, dur, dt, text)

                        if not text:
                            continue

                        # Post-transcription gate: TTS may have started during inference.
                        if _is_tts_playing(runtime_window, logger):
                            logger.info("Gated result — TTS active after inference, dropping: %s", text)
                            continue

                        _publish_final(matrix, transport, seg_id, text, logger)

    except asyncio.CancelledError:
        logger.info("Qwen listener app cancelled")
    except Exception:
        logger.exception("Qwen listener app error")
    finally:
        await consumer.close()
        logger.info("Qwen listener app stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
