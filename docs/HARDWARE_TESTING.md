# Real-hardware acceptance / 真机联调验收

Offline CI checks contracts and mocks. Record real-device outcomes separately.
Do not publish a hardware-success claim until this checklist has actual results.
离线测试不证明真机可用；下面按依赖顺序逐项验收，失败时记录现场，不同时改多个变量。

## Before connecting / 连接前

- Record commit plus uncommitted diff, OS/architecture, robot model, SDK and daemon
  versions, media backend and USB/LAN topology. SDK is pinned to 1.14.0.
- Save local configuration and keep one node per physical robot. Start the daemon
  using your existing supported method; this repo does not install/upgrade it.
- Install with `uv sync --locked --python 3.12 --extra hardware`, then
  `uv run --locked --no-sync moss nodes install .`.
- Run `python3 scripts/check_assets.py` and prefetch with `uv run --locked --no-sync python -m reachy_node.emotions` before media demos. Emotion JSON is cached outside the repository;
  optional matching WAVs are not distributed. TTS, microphone transport and
  user-provided sound files are independent.
- Run `uv run --locked --no-sync pytest -q` before connecting. Configure only
  services needed for this round. With no speech credentials, set
  `REACHY_NODE_DISABLE_TTS=1` in the launch environment.
- Check local proxy bypass for localhost and, if needed, the robot LAN address.
  Append to existing `NO_PROXY`/`no_proxy` instead of replacing your settings.

## Acceptance order / 验收顺序

| Step | Action and pass criterion | Failure evidence |
| --- | --- | --- |
| 1. Daemon | `curl --noproxy '*' --max-time 3 http://127.0.0.1:8000/api/daemon/status`; inspect returned state | HTTP status, daemon logs, actual host/port |
| 2. Camera mode | `curl --noproxy '*' --max-time 3 http://127.0.0.1:8000/api/camera/specs`; record mode | SDK/daemon versions and alignment log |
| 3. Mesh | Start bundled Ghost with `--voice none`, or external host + standalone node; call actual mesh alias `:status` | Discovered cell address, scope/network, status result |
| 4. Motion | Small head/antenna moves, reset, then a single expression/dance; no conflicting tracking controller | Requested command, visible result, abnormal movement |
| 5. Camera | Fresh image from `vision:look`; MJPEG bytes update with scene motion | Camera-frame logs and saved redacted sample |
| 6. Recognition | Configured detector accepts JPEG at `POST /detect` and returns faces/gesture contract | Detector response and latency; HTTP reachability alone is insufficient |
| 7. Tracking | External mode tracks a visible target; losing/stopping target releases head; ordinary motions still work | Backend, target, recovery behavior |
| 8. Speaker | `say`, interrupt, speak again; verify volume and no stale playback | TTS/provider errors vs SDK audio errors |
| 9. Microphone/ASR | Node: `BodyMicCapture receiving audio`; host: `ReachyStreamCapture receiving robot audio`; `--voice listen` yields recognized text | Separate PCM receipt from ASR credentials/recognition |
| 10. Media | Authorized local audio playback, pause/resume/stop, visualization, short recording with FFmpeg | A/V duration, sync, output path, interruption result |
| 11. Shutdown | Exit cleanly, then restart once; no locked device, occupied server port or competing motor writer | Cleanup logs and restart outcome |

For a remote daemon, replace the loopback host in diagnostic URLs. For MJPEG:

```bash
curl --noproxy '*' --max-time 4 -D- -o /tmp/reachy-frame.bin http://127.0.0.1:8088/stream
```

A timeout (curl 28) is expected for a continuous stream; verify actual multipart JPEG
bytes and changing frames. An HTTP 200 alone is not camera acceptance.

The default tracking policy is `auto`: external detection when reachable at
startup, otherwise local SDK YuNet face boxes (first use may download the pinned
model). Local detection is anonymous. `external` requires the external service.
The node owns idle motor writes in both cases. Do not enable the daemon's independent
motor tracker at the same time; migrate old `head_tracking: daemon` settings to
`auto`/`local`. See [INSTALL.md](../INSTALL.md) for the device-specific dark-camera
observation and manual workaround.

For the opt-in automated acceptance (one robot, existing node/host exited):

```bash
uv run --locked --no-sync python scripts/hardware_smoke.py
uv run --locked --no-sync python scripts/hardware_smoke.py --motion
```

The second command uses the real daemon, an offline Echo host and an isolated
mesh workspace. It receives real robot PCM, calls sibling `vision`/`body`/`sound`
channels through CTML, samples actual head feedback, runs a bounded expression and
dance, then resets the head. It plays a generated quiet tone. Cloud model, TTS and
ASR are not covered. Reports default to ignored `.local-private/`; camera/audio
contents are not saved. A no-face run cannot certify physical face tracking.

## Result template / 结果模板

Copy for each tested environment; attach only sanitized evidence.

```text
Date/time and operator:
Commit and local diff identifier:
OS/architecture / robot Lite or Wireless / USB or LAN:
SDK / daemon / media backend / DSH versions:
Launch command, network/scope, tracking backend (no secrets):
Configured services: model / TTS / ASR / detector / FFmpeg:
Steps 1–11: PASS / FAIL / NOT RUN + evidence:
Known limitations and reproduction steps:
Shutdown/restart result:
Demo recording permission and audio rights:
```

Never substitute NOT RUN with PASS. Save raw footage and credentials outside Git.
