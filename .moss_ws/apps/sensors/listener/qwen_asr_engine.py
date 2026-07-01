"""Qwen3-ASR engine — on-device ASR that implements the MOSS ``ASR`` contract.

Loads Qwen/Qwen3-ASR-0.6B once and exposes ``recognize()`` matching
``ghoshell_moss.contracts.asr.ASR`` — a drop-in peer of ``VolcengineASR``.

Qwen3-ASR is NOT streaming on Mac (real streaming hard-codes the vLLM backend,
which does not run on Apple Silicon). So this class owns its own energy-VAD
segmentation: it calibrates the ambient noise floor once, detects speech onset,
closes an utterance after trailing silence, then transcribes the whole segment.

To stay faithful to the streaming contract's semantics, ``recognize()`` yields
an empty ``ASRResult(text="", is_final=False)`` at VAD onset (a content-free
"speech started" marker for barge-in), then one ``ASRResult(text, is_final=True)``
once the segment is transcribed. It is a *degraded* stream: zero text-bearing
partials, one final — which the ABC explicitly permits.

One ``recognize()`` call handles ONE utterance (mirroring how the app re-opens
recognition per utterance for Volcengine). The ambient-noise calibration is done
lazily on the first call and persisted on the instance across calls.
"""
import os

# Let unsupported MPS ops fall back to CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Quiet down transformers' per-generation info logs.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import asyncio
import logging
from collections.abc import AsyncIterable

import numpy as np
import torch
from transformers.utils import logging as hf_logging
from qwen_asr import Qwen3ASRModel

from ghoshell_moss.contracts.asr import ASR, ASRResult

hf_logging.set_verbosity_error()

# Qwen3-ASR expects 16 kHz audio (speech-recognition standard).
QWEN_SAMPLE_RATE = 16000
_MODEL_ID = "Qwen/Qwen3-ASR-0.6B"

# --- energy-VAD config (ported from the qwen-asr demo) ---
SILENCE_HANG_SEC = 0.8   # close a segment after this much trailing silence
MIN_SPEECH_SEC = 0.3     # ignore blips shorter than this
PREROLL_SEC = 0.2        # keep a little audio before speech starts
ENERGY_MULT = 3.0        # speech threshold = noise_rms * this
CALIBRATION_SEC = 1.0    # ambient-noise calibration window


def _pick_device() -> tuple[str, "torch.dtype"]:
    """CUDA → MPS (Mac GPU) → CPU, with the dtype each backend prefers."""
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class QwenASR(ASR):
    """On-device Qwen3-ASR wrapped behind the MOSS ``ASR`` contract.

    One instance owns one model and one persisted ambient-noise threshold. The
    heavy model call runs in the default thread executor so the Matrix event
    loop keeps servicing the audio bus.
    """

    def __init__(self, logger: logging.Logger | None = None, language: str | None = None) -> None:
        self._logger = logger or logging.getLogger("moss.listener.qwen_asr")
        # Force a language ("Chinese"/"English") or None to auto-detect.
        self._language = language
        self._model: Qwen3ASRModel | None = None
        self._device: str | None = None
        # Ambient-noise calibration is done once and persisted across calls.
        self._threshold: float | None = None
        self._noise_rms: list[float] = []

    # -- model lifecycle -------------------------------------------------

    def load(self) -> None:
        """Load the model. Blocking — call once (or via ``ensure_loaded``)."""
        if self._model is not None:
            return
        device, dtype = _pick_device()
        self._device = device
        self._logger.info("Loading %s on %s (dtype=%s)...", _MODEL_ID, device, dtype)
        self._model = Qwen3ASRModel.from_pretrained(
            _MODEL_ID,
            dtype=dtype,
            device_map=device,
            max_inference_batch_size=32,
            max_new_tokens=256,
        )
        self._logger.info("Qwen3-ASR model loaded on %s", device)

    async def ensure_loaded(self) -> None:
        """Load the model off the event loop if not already loaded."""
        if self._model is not None:
            return
        await asyncio.get_running_loop().run_in_executor(None, self.load)

    # -- ASR contract ----------------------------------------------------

    async def recognize(
        self,
        audio_chunks: AsyncIterable[np.ndarray],
    ) -> AsyncIterable[ASRResult]:
        """Recognize ONE utterance from a 16 kHz int16 PCM stream.

        Consumes frames until an utterance completes, then returns. The stream
        is expected already resampled to 16 kHz int16 by the caller (matching
        what ``VolcengineASR`` is fed). Yields an empty non-final marker at VAD
        onset, then the final transcription.

        If the stream ends before a segment completes (e.g. the caller's TTS
        gate cut the feed), the partial segment is dropped and nothing final is
        yielded.
        """
        await self.ensure_loaded()

        preroll: list[np.ndarray] = []
        preroll_samples = 0
        speech: list[np.ndarray] = []
        in_speech = False
        silence_sec = 0.0
        started = False

        preroll_budget = int(PREROLL_SEC * QWEN_SAMPLE_RATE)

        async for chunk in audio_chunks:
            frame = self._to_float32(chunk)
            frame_sec = len(frame) / QWEN_SAMPLE_RATE
            rms = float(np.sqrt(np.mean(frame ** 2)) + 1e-10)

            # Phase 1: calibrate the ambient noise floor once, then persist it.
            if self._threshold is None:
                self._noise_rms.append(rms)
                if self._calibrated(frame_sec):
                    noise = float(np.median(self._noise_rms))
                    self._threshold = noise * ENERGY_MULT
                    self._logger.info(
                        "Noise RMS=%.5f, speech threshold=%.5f", noise, self._threshold
                    )
                continue

            is_speech = rms > self._threshold

            if not in_speech:
                # Keep a short pre-roll so we don't clip the word onset.
                preroll.append(frame)
                preroll_samples += len(frame)
                while preroll_samples > preroll_budget and len(preroll) > 1:
                    preroll_samples -= len(preroll.pop(0))
                if is_speech:
                    in_speech = True
                    speech = list(preroll)
                    preroll = []
                    preroll_samples = 0
                    silence_sec = 0.0
                    if not started:
                        started = True
                        # Content-free onset marker → barge-in preemption.
                        yield ASRResult(text="", is_final=False)
            else:
                speech.append(frame)
                if is_speech:
                    silence_sec = 0.0
                else:
                    silence_sec += frame_sec
                    if silence_sec >= SILENCE_HANG_SEC:
                        wav = np.concatenate(speech)
                        # Reset for a possible next utterance within this call.
                        in_speech = False
                        speech = []
                        silence_sec = 0.0

                        if len(wav) / QWEN_SAMPLE_RATE < MIN_SPEECH_SEC:
                            self._logger.debug(
                                "Segment too short (%.2fs), ignoring", len(wav) / QWEN_SAMPLE_RATE
                            )
                            continue

                        text = await self._transcribe(wav)
                        yield ASRResult(text=text, is_final=True)
                        return

    async def close(self) -> None:
        """Release the model. The instance can no longer recognize afterwards."""
        self._model = None

    # -- internals -------------------------------------------------------

    def _calibrated(self, frame_sec: float) -> bool:
        """Whether enough ambient-noise audio has been gathered."""
        # len(self._noise_rms) frames each ~frame_sec long.
        return len(self._noise_rms) * frame_sec >= CALIBRATION_SEC

    @staticmethod
    def _to_float32(chunk: np.ndarray) -> np.ndarray:
        """int16 PCM → float32 in [-1, 1]; pass float arrays through."""
        if np.issubdtype(chunk.dtype, np.floating):
            return chunk.astype(np.float32)
        return chunk.astype(np.float32) / 32768.0

    async def _transcribe(self, wav: np.ndarray) -> str:
        """Transcribe a 16 kHz float32 mono segment in a thread executor."""
        t0 = asyncio.get_running_loop().time()
        text, lang = await asyncio.get_running_loop().run_in_executor(
            None, self._transcribe_sync, wav
        )
        dt = asyncio.get_running_loop().time() - t0
        dur = len(wav) / QWEN_SAMPLE_RATE
        self._logger.info("Transcribed [%s | %.1fs audio / %.1fs infer]: %s", lang, dur, dt, text)
        return text

    def _transcribe_sync(self, wav: np.ndarray) -> tuple[str, str | None]:
        assert self._model is not None
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        results = self._model.transcribe(audio=(wav, QWEN_SAMPLE_RATE), language=self._language)
        if not results:
            return "", None
        r = results[0]
        return (r.text or "").strip(), getattr(r, "language", None)
