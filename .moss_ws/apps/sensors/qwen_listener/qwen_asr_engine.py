"""Qwen3-ASR engine wrapper — on-device speech recognition.

Loads Qwen/Qwen3-ASR-0.6B once and exposes an async ``transcribe`` that runs the
blocking model call in a thread executor so the Matrix event loop is never
stalled.

Real streaming (``streaming_transcribe``) is intentionally NOT used: qwen_asr
hard-codes it to the vLLM backend, which does not run on Apple Silicon. Callers
do their own VAD segmentation and hand whole utterances here.
"""
import os

# Let unsupported MPS ops fall back to CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Quiet down transformers' per-generation info logs.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import asyncio
import logging

import numpy as np
import torch
from transformers.utils import logging as hf_logging
from qwen_asr import Qwen3ASRModel

hf_logging.set_verbosity_error()

# Qwen3-ASR expects 16 kHz audio (speech-recognition standard).
QWEN_SAMPLE_RATE = 16000
_MODEL_ID = "Qwen/Qwen3-ASR-0.6B"


def _pick_device() -> tuple[str, "torch.dtype"]:
    """CUDA → MPS (Mac GPU) → CPU, with the dtype each backend prefers."""
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class QwenASR:
    """Thin async wrapper over a loaded Qwen3-ASR model.

    One instance owns one model. ``transcribe`` is safe to await from the
    asyncio loop — the heavy call runs in the default thread executor.
    """

    def __init__(self, logger: logging.Logger | None = None, language: str | None = None) -> None:
        self._logger = logger or logging.getLogger("moss.qwen_listener.asr")
        # Force a language ("Chinese"/"English") or None to auto-detect.
        self._language = language
        self._model: Qwen3ASRModel | None = None
        self._device: str | None = None

    def load(self) -> None:
        """Load the model. Blocking — call once at startup (or via ``ensure_loaded``)."""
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

    async def transcribe(self, wav: np.ndarray) -> tuple[str, str | None]:
        """Transcribe a 16 kHz float32 mono segment.

        Returns ``(text, detected_language)``. Runs the blocking model call in a
        thread so the Matrix loop keeps servicing the audio bus.
        """
        await self.ensure_loaded()
        return await asyncio.get_running_loop().run_in_executor(None, self._transcribe_sync, wav)

    def _transcribe_sync(self, wav: np.ndarray) -> tuple[str, str | None]:
        assert self._model is not None
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        results = self._model.transcribe(audio=(wav, QWEN_SAMPLE_RATE), language=self._language)
        if not results:
            return "", None
        r = results[0]
        return (r.text or "").strip(), getattr(r, "language", None)
