---
created: 2026-06-02
depends: []
description: Refactor recorder from active-intrusion to passive-subscription topology,
  and make the pipeline testable.
milestone: null
priority: P2
status: blocked
status_note: Waiting for real-hardware verification. 23/23 unit tests pass.
title: Recording Architecture
updated: '2026-06-04'
---

# Recording Architecture

## Motivation

The original recorder was "active-intrusion": `ReachyMiniStreamPlayer` directly called `recorder.push_output_audio()`, the worker's `_loop()` was a god-loop polling three queues, and three separate integration points (IoC, Player, Channel) each had to be manually wired — one missed and recording silently broke.

The root cause is a topological problem: the recorder pulled data from everywhere instead of subscribing to data streams that already exist (Mixer for output audio, MicHub for input audio, FrameSource for video).

## What Was Done

### Phase 1 — Topology Decoupling

Recorder changed from active-intrusion to passive-subscription:

- **Mixer now supports output subscribers** (`subscribe_output()` → `OutputSubscription`), mirroring MicHub's input-side pattern.
- **Player no longer knows about the recorder.** `_audio_stream_write()` only calls `mixer.push()`.
- **Single integration point**: `main.py` does `force_fetch(VideoRecorderWorker)` → `VideoRecorder` → `MossInReachyMini`.
- **Simpler output audio path**: mixer provides continuous stream (silence included), no timestamp-based gap filling needed.

### Phase 2 — Testability

- `_loop()` split into 7 overridable sub-methods (`_output_params`, `_snapshot_sources`, `_collect_chunks`, `_mix_chunks`, `_output_to_hardware`, `_fanout_to_subscribers`, `_sleep_till_next`)
- `_mix_chunks()` extracted as **pure static method** (sum/gain/clip, zero hardware dependency)
- `float32_to_int16_bytes()` extracted as **pure module-level function**
- 23 unit tests across 3 files, all passing

```
tests/audio/test_mix_chunks.py       12 tests  (pure mixing logic)
tests/video/test_audio_format.py      7 tests  (float32 → int16 conversion)
tests/audio/test_subscription.py      4 tests  (subscribe/drain/unsub/fan-out)
```

### What Was NOT Changed

- Two-pass ffmpeg (video → tmp mp4, then mux with audio WAVs)
- Mic input path (already used MicHub subscription correctly)

## Topology

```
Agent ──→ VideoRecorder(async) ──→ VideoRecorderWorker
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          ▼                           ▼                           ▼
    FrameSource              OutputSubscription              MicHub
    (get_frame)              (from Mixer)                  (subscribe)
          │                       │                           │
          ▼                       ▼                           ▼
    ffmpeg stdin             audio_out.wav              audio_in.wav
          │                       │                           │
          └───────────────────────┼───────────────────────────┘
                                  ▼
                          ffmpeg mux → .mp4

TTS ──→ Player ──→ Mixer.push("tts") ──→ Mixer._loop() ──┬──→ Hardware
                   Mixer.push("music")                    └──→ OutputSubscription(s)
```

## Key Decisions

- **KD1: Output audio via Mixer subscription, not Player push.** The mixer is the single choke point where all audio converges. Subscribing there captures the fully mixed output, not just one producer's stream.
- **KD2: Keep two-pass ffmpeg.** Single-pass requires multi-pipe with real-time silence pumping. Not worth the complexity yet.
- **KD3: Test via subclass override, not mock injection.** `_output_to_hardware()` is overridden to no-op in `_TestMixer`; no mocking framework needed.

## Known Issues

### KI1: TTS audio bypasses Mixer — not captured in recordings

`ReachyMiniStreamPlayer` (used by the Ghost/main cell for TTS) writes audio **directly to hardware** via `self.mini.media.push_audio_sample(data)` — it never pushes to `AudioMixer`. The mixer's `_loop()` is the sole fan-out point for `OutputSubscription`, which the recorder depends on.

**Impact**: Recorded .mp4 files will be **missing TTS/robot voice audio**. Only sound-file/music playback (via `ReachyMiniAudioFilePlayer`, which correctly pushes to the mixer) would be captured.

**Cross-process concern**: `ReachyMiniStreamPlayer` runs in the main/Ghost cell's process (its Provider is registered there), while `AudioMixer` runs in the app cell (reachy_mini body app). Even if we wanted `ReachyMiniStreamPlayer` to push to the mixer, the two objects live in different processes and a direct Python method call across cells is not possible.

**Affected code**:
- `src/moss_in_reachy_mini/audio/player.py:64-65` — `_audio_stream_write()` writes direct to hardware
- `src/moss_in_reachy_mini/audio/player.py:72-80` — Provider registered in main cell IoC
- `src/moss_in_reachy_mini/audio/mixer.py:344-359` — `_fanout_to_subscribers()` is the only path to recorder

**Possible directions** (not decided):
- Have `ReachyMiniStreamPlayer` also push to a mixer — but needs cross-process mixer access
- Have the Ghost cell push TTS audio through a Matrix channel to the app cell, where it enters the mixer
- Run the stream player in the app cell instead of the main cell
- Record hardware output at a lower level (ALSA loopback or similar)

**Note**: FEATURE.md previously stated "`_audio_stream_write()` only calls `mixer.push()`" — this is incorrect for `ReachyMiniStreamPlayer`. It is only true for `ReachyMiniAudioFilePlayer` (which is a different class in a different process).

## Verification — Real Hardware Test

> Assignee: human engineer. All code changes pass CI (23/23 unit tests). These checks require physical Reachy Mini hardware.

### Setup

```bash
git checkout moss-upgrade
uv sync
```

### Smoke Test: Recording Start/Stop

- [ ] Start the app (`uv run moss apps test body/reachy_mini` or equivalent)
- [ ] Agent calls `reachy_mini.video_recorder.start_recording`
  - Expected: returns filename like `reachy_mini_20260603_HHMMSS.mp4`
- [ ] Agent calls `reachy_mini.video_recorder.status`
  - Expected: shows "recording" with elapsed time
- [ ] Agent speaks some TTS (triggers output audio)
- [ ] Agent calls `reachy_mini.video_recorder.stop_recording`
  - Expected: returns absolute path to saved .mp4

### Output Audio Verification

- [ ] Play the saved .mp4 — verify **robot TTS voice is audible**
- [ ] Check audio/video sync — voice should align with lip/head movements in video
- [ ] Start recording, stay silent (no TTS), stop — verify the file still has valid audio track (silence) and video

### Mic Audio Verification

- [ ] Speak near the robot during recording — verify **external microphone audio is audible** in the saved .mp4
- [ ] Verify mic audio sync with video

### Video Verification

- [ ] Verify the .mp4 file plays with correct resolution and framerate
- [ ] Verify no green frames, corrupted blocks, or obvious encoding artifacts

### Regression: Non-recording Path

- [ ] Without starting recording, play TTS — verify audio output works normally (no regression in Player → Mixer → Hardware path)
- [ ] Face perception continues working during recording (FacePerceiver shares FrameSource with Recorder)

### Sidecar JSON

- [ ] Verify `<filename>.mp4.json` exists next to the output file
- [ ] Verify metadata fields are correct (duration, has_audio_out, has_audio_in, timestamps)

### Notes

If any check fails, check the recorder log at `<workspace>/runtime/video_records/recorder.log`.