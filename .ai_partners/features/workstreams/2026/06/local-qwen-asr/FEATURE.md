---
created: 2026-06-26
depends: []
description: On-device ASR sibling of sensors/listener — Qwen3-ASR-0.6B replaces cloud
  Volcengine, same audio_capture bus in, same SpeechTopic + AudioSignal out.
milestone: null
priority: P1
status: completed
status_note: Drop-in on-device ASR app shipped; real streaming deferred to qwen-asr-real-streaming
  (blocked on vLLM/Apple Silicon).
title: Local Qwen ASR Listener
updated: '2026-06-26'
---

# Local Qwen ASR Listener

> Use `moss features set-status local-qwen-asr <status> -m "note"` to update state.

## Update (2026-07-01): merged into `sensors/listener`

The standalone `sensors/qwen_listener` app described below has been **retired**.
Its on-device backend now lives inside `sensors/listener` as one of two ASR
backends selectable at startup by `LISTENER_ASR_BACKEND` (`volcengine` | `qwen`).
`QwenASR` was refactored to implement the `ghoshell_moss.contracts.asr.ASR`
contract (energy-VAD segmentation moved inside `recognize()`), so `main.py` is
backend-agnostic and the qwen path now also gets ECAPA speaker attribution for
free. The sections below record the original design as-shipped; where they
describe operational steps (mode wiring, env names, file paths), see the notes
inline for the current form.

## Motivation

`sensors/listener` depends on cloud Volcengine streaming ASR — it needs network
and an API key, and ships speech audio off-device. We want a fully **on-device**
alternative that runs the same perception role: consume the shared microphone
stream and feed recognized speech into the Ghost's mindflow. This unblocks
offline / privacy-sensitive deployments and removes the cloud dependency from the
listening path.

The new app `sensors/qwen_listener` is a **drop-in alternative** to
`sensors/listener`: identical bus input and identical signal output, only the
ASR backend differs.

## Key Decisions

- **Reuse the `sensors/audio_capture` bus, not its own microphone.** The
  reference demo (`/Users/wangshiqi/projects/demo/qwen-asr`) opened the mic
  directly via `sounddevice`. We rejected that: it would fight `audio_capture`
  for the input device and only works on a local Mac. Consuming the Matrix PCM
  stream (like `listener`) keeps it MOSS-native and deployable.

- **Full output alignment with `listener`.** Publishes `SpeechTopic` and emits
  `AudioSignal` (SPEECH_STARTED for attention preemption, SPEECH_FINAL with the
  utterance) into mindflow, and reuses the TTS gate so the robot never
  transcribes its own voice. This makes it a true drop-in — no ghost-side change.

- **Pseudo-streaming via energy VAD, because real streaming needs vLLM.**
  `qwen_asr`'s `streaming_transcribe()` is hard-coded to require the vLLM backend,
  which does not run on Apple Silicon. So we segment locally: calibrate ambient
  noise, detect speech onset by RMS energy, and close an utterance after a
  trailing-silence hang, then run the batch `transcribe()` on the segment.
  Ported from the demo's VAD (`mic_stream.py`).

- **SPEECH_STARTED fires at VAD onset, not on a partial.** Qwen's batch
  `transcribe()` yields no intermediate text, so unlike `listener` (which emits
  STARTED on the first non-empty partial) we emit STARTED the moment VAD detects
  speech onset — text is filled in later by SPEECH_FINAL. Preserves barge-in
  preemption despite the non-streaming backend.

- **Isolated venv with heavy ML deps.** `pyproject.toml` mirrors `bodies/g1_sim`
  (local `ghoshell-moss` wheel + editable `moss-in-reachy-mini`) plus
  `qwen-asr==0.0.6` + `torch`. Kept out of the shared runtime so transformers /
  torch versions can't collide with the main project.
  *(Now: after the merge, deps come from the workspace `qwen_asr` extra — there
  is no per-app pyproject; `sensors/listener` runs on the shared venv.)*

- **Not auto-wired into a mode.** Running `qwen_listener` *and* `listener`
  together would double-publish SpeechTopic. Mode integration is a manual
  one-line swap in `bringup_apps` (replace `sensors/listener` with
  `sensors/qwen_listener`), documented in the app's CLAUDE.md.
  *(Now obsolete: there is a single `sensors/listener` app; select the on-device
  backend with `LISTENER_ASR_BACKEND=qwen` instead of swapping apps. No
  double-publish risk.)*

## Implementation Notes

- Bus delivers 44.1 kHz `pcm_s16le` int16 (`AudioCaptureConfig` defaults). Qwen
  wants 16 kHz float32 in [-1, 1]. Resample int16 44.1k→16k via
  `scipy.signal.resample_poly` (reusing `listener`'s helper), then `/ 32768`.
- `model.transcribe()` is blocking CPU/GPU work — run it via
  `loop.run_in_executor` so the Matrix event loop isn't stalled.
- Device pick mirrors the demo: CUDA → MPS (float16, with
  `PYTORCH_ENABLE_MPS_FALLBACK=1`) → CPU.
- `QWEN_LISTENER_DISABLE_TTS_GATE=1` disables the TTS gate (debugging).
  *(Now unified to `LISTENER_DISABLE_TTS_GATE=1` in the merged app.)*
- VAD knobs live at the top of `qwen_asr_engine.py` /
  `main.py`: silence-hang, energy multiplier, min-speech, preroll, forced language.
  *(Now: VAD knobs live at the top of `sensors/listener/qwen_asr_engine.py`,
  which owns the segmentation; forced language via `LANGUAGE`.)*