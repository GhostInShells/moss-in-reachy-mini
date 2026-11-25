# Reachy Mini Lite acceptance — 2026-11-24

Tested the current uncommitted working tree based on `e3ad585`, not a published tag.
Environment: macOS, Python 3.12, SDK/desktop daemon 1.14.0, real Reachy Mini Lite,
4K30 camera mode, local SDK YuNet detection, isolated Zenoh mesh, offline Echo host.
`simulation_enabled` was false. TTS was disabled for this acceptance.

## Results

| Check | Result and evidence |
| --- | --- |
| Daemon/motors | Running, backend ready, no daemon or backend error before/after acceptance |
| Remote channel tree | Actual provider metadata contained sibling `vision`, `body`, `sound`; `video_recorder` auxiliary |
| Mesh status | Real CTML root `status` reported daemon running |
| Robot microphone | Host received 10 real robot PCM chunks; no synthetic PCM was injected |
| Camera | Sibling `vision:look` returned a 512×512 image through the remote command path |
| MJPEG | Real multipart stream boundary received |
| Face detection | One anonymous visible face detected locally |
| Default idle | `body:tracking_status` reported `head_tracking` |
| Motor command | CTML `head_move yaw=8 duration=1.0`; 15 actual feedback samples received |
| Motor feedback | Maximum absolute yaw was 12.75° over tracking, neutral handoff and motion combined; this is evidence of movement, not a positioning-accuracy benchmark |
| Antennas | Small ±8° command followed by reset completed |
| Emoji | `body:emoji emoji="😊"` completed |
| Dance | Short official `simple_nod` dance completed |
| Handoff | Five logged tracking-pause/neutral handoffs and five matching restorations to `head_tracking` |
| Tracking resumed | Automatic status check passed; operator also confirmed visible recovery |
| Sound | Generated 300ms 440Hz tone through sibling `sound` at 10% master mix; operator confirmed audible sound |
| Cleanup | Playback stopped; head reset to hold; test processes exited; daemon remained healthy |
| Operator observation | Confirmed: actions, tracking and sound all normal |

The final feedback was within approximately 2.9° yaw and 1.5° pitch of neutral,
with translation within 2mm. No camera images, microphone content or identity labels
were saved in the test report. Local raw reports/logs are kept in ignored
`.local-private/` and are not part of the public source export.

The successful run had no exception traceback. The pinned MOSS framework emitted
`get runtime path ... not found` metadata log messages despite successful command
execution; these remain an upstream diagnostic limitation and were not hidden.

## Validation scope

- Full offline regression after the changes: **259 passed**, with the two existing
  NumPy/framework audio boundary warnings.
- Dependency lock, Python compilation, relative-link check and whitespace check passed.
- Formal run: `uv run --locked --no-sync python scripts/hardware_smoke.py --motion`.
- Early harness runs exposed remote metadata-readiness timing, unavailable legacy
  OpenCV cascade APIs and radians-versus-degrees in the feedback checker. These
  were corrected before the successful run. The detector now uses SDK YuNet;
  detector initialization failure keeps the camera channel available.

**Not tested:** cloud-model-generated actions, cloud TTS, ASR transcription,
identity recognition, external detector integration against the user's service,
recording A/V sync, remote LAN deployment, Wireless hardware, long-duration stability
or emergency-stop certification. The 81 bundled emotion WAVs remain LFS pointers.

This record certifies only the specific observations above. The manual
[hardware checklist](../HARDWARE_TESTING.md) covers the remaining acceptance work.
