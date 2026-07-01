---
title: Qwen ASR Real Streaming (vLLM backend)
status: blocked
priority: P2
created: 2026-06-26
updated: 2026-06-26
depends: [local-qwen-asr]
milestone:
description: >-
  Replace the energy-VAD pseudo-streaming compromise in sensors/qwen_listener
  with qwen-asr's real streaming_transcribe(), which requires the vLLM backend.
---

# Qwen ASR Real Streaming (vLLM backend)

> Use `moss features set-status qwen-asr-real-streaming <status> -m "note"` to update state.

## Update (2026-07-01): target moved into `sensors/listener`

Still blocked (vLLM / Apple Silicon), unchanged in intent. Note the code has
moved: `sensors/qwen_listener` was merged into `sensors/listener` as the `qwen`
backend (`LISTENER_ASR_BACKEND=qwen`). The energy-VAD segmentation to replace
now lives in `sensors/listener/qwen_asr_engine.py` inside `QwenASR.recognize()`
(which implements the `ASR` contract). When streaming lands, `recognize()` would
yield real text-bearing partials instead of the single empty onset marker, and
`main.py`'s SPEECH_STARTED logic already handles both (fires on the first
`is_final=False` result).

## Motivation

`sensors/qwen_listener` (see `local-qwen-asr`) recognizes speech with Qwen3-ASR
but does **not** stream. It segments utterances locally with an energy-based VAD
and then runs the **batch** `model.transcribe()` on each closed segment. This is a
deliberate compromise: it yields no intermediate partials and adds latency equal
to the trailing-silence hang before any text appears.

The real fix is `qwen_asr`'s `streaming_transcribe()`, which emits incremental
text as audio arrives — the same UX as the cloud `sensors/listener` (partials →
final). That would let `qwen_listener` emit `SPEECH_STARTED` on a true first
partial (like `listener`) instead of firing it speculatively at VAD onset.

## Why this is blocked

`streaming_transcribe()` is **hard-coded to require the vLLM backend**. vLLM does
not run on Apple Silicon (the current dev machine is a Mac), so real streaming is
unavailable on-device here. This is a hardware/runtime constraint, not a code gap
— it unblocks only on a CUDA host (or whenever qwen-asr ships a non-vLLM streaming
path).

## Key Decisions

- **Shipped the VAD pseudo-streaming compromise first** (`local-qwen-asr`) rather
  than blocking the whole on-device ASR effort on vLLM. Getting a working
  drop-in alternative to the cloud listener mattered more than streaming UX.

- **`SPEECH_STARTED` fires at VAD onset in the compromise**, because batch
  `transcribe()` produces no partials. When this feature lands, STARTED should
  move back to the first non-empty partial, matching `listener`'s semantics.

## Implementation Notes

- Entry point when unblocked: swap the batch `transcribe()` call in
  `sensors/listener/qwen_asr_engine.py` (`QwenASR._transcribe` /
  `_transcribe_sync`) for `streaming_transcribe()`, and remove (or keep as a CPU
  fallback) the local energy-VAD segmentation in `recognize()` — real streaming
  makes the trailing-silence hang unnecessary.
- Requires deploying the `qwen` backend on a CUDA host with vLLM installed;
  verify qwen-asr's vLLM backend version compatibility at that time.
- The reference demo (`/Users/wangshiqi/projects/demo/qwen-asr`) also never
  exercised `streaming_transcribe()` for this reason — no prior art to port.
