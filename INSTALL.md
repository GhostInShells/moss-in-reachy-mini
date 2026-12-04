# Installation

## Get the code

```bash
git clone https://github.com/GhostInShells/moss-in-reachy-mini.git
cd moss-in-reachy-mini
git checkout v0.1.0
```

Everything below runs from that directory.

## Emotion motion data and optional audio

Emotion recordings are not stored in this repository. `configs/emotions.lock.json`
pins the official Pollen Robotics Hugging Face dataset revision and SHA-256 of
each of the 81 motion files. The pin preserves the previously tested recordings;
it does not silently adopt newer resampled motions. Only motion JSON and upstream
notices are downloaded into the external Hugging Face cache, never matching audio.
No Git LFS is needed. TTS, onboard microphone transport and user-supplied audio
playback are independent.

```bash
python3 scripts/check_assets.py
```

The checker validates the source-side lock without downloading anything. After
installing dependencies, prefetch once for offline operation with the command
below. Startup also fills a missing cache automatically and verifies every file.
If fetching fails, other capabilities remain available and expression commands
are omitted, with a diagnostic in the node log. `REACHY_NODE_EMOTIONS_DIR` can
point to a custom motion folder outside the repository. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Run from the repository root:

```bash
uv sync --locked --python 3.12 --extra hardware
uv run --locked --no-sync python -m reachy_node.emotions
uv run --locked --no-sync moss nodes install .
```

`.installed` is written by the CLI; both `.venv` and `.installed` belong only to the current machine. The Reachy SDK on
GNU/Linux needs PyGObject (install a compiler, pkg-config, Cairo, and the GObject Introspection
development packages) and the GStreamer runtime. Video recording also needs the system `ffmpeg`. Start the SDK daemon before running on real hardware;
for a remote daemon, use `REACHY_NODE_HOST` to point at a trusted IP. Install the SDK's media dependencies according to how the hardware is connected.

Prefer keeping credentials in your user shell environment, following the official MOSShell configuration style; the repo-root `.env` is also supported,
but `.env.example` is only a template, not an active configuration. The default TTS uses `SEED_API_KEY`
(the legacy APP/ACCESS_TOKEN pair is also supported); to debug only the mechanical parts, explicitly set `REACHY_NODE_DISABLE_TTS=1`.
Capturing from the onboard mic and publishing PCM does not require ASR credentials; the built-in Host's official ASR reads `SEED_API_KEY`
(the corresponding ASR resource must be enabled); without valid credentials it degrades to NullASR and cannot produce recognized text.
The vision inference service address is in `configs/vision.yml`.
`REACHY_NODE_STREAM_URL` sets the MJPEG URL reachable by peers; `REACHY_NODE_STREAM_INDEX` is the shared index directory.

The bundled `deepseek` Ghost also requires Node.js and the DeepSeek Harness. It can be installed via npm:

```bash
npm install -g @deepseek-ai/dsh@0.2.0-rc.2
dsh --version
```

This repo's Python framework is pinned to the official PyPI `ghoshell-moss==0.1.0b3`, whose
`ghoshell_moss.deepseek_harness.DSH_VERSION` declares `0.2.0-rc.2`.
If this DSH version is already installed, there is no need to reinstall. If other projects on the same machine need a different version,
install DSH into a separate directory and use `DSH_BINARY=/absolute/path/bin/dsh` to point this Ghost at the executable it should use.
Do not change the global DSH version or modify the installed framework source for the sake of debugging this repo.

The official DeepSeek model reads `DEEPSEEK_API_KEY` from the launch environment; TTS reads `SEED_API_KEY`.
You can use your own environment file and `source` it before launching, so there is no need to re-enter the same already-active
key in the web UI. `AGENT_SYSTEM_API_KEY` does not automatically become `DEEPSEEK_API_KEY`; a proxy key also cannot
be used directly as the official DeepSeek key — you need to set the corresponding provider, endpoint, and model in DSH.
The Ghost's `DOLORES_DEFAULT_MODEL` / `DOLORES_DEFAULT_MODEL_PROVIDER` control the default
model selection; see `.moss/ghosts/deepseek/.env.example` for a configuration example.
The model's own credentials and the DSH local web token/cookie are two different kinds of authentication: `mux handshake ... HTTP 401`
in the logs refers to a local connection and cannot be fixed by re-entering the model key.
When launching headlessly, you can set `DSH_WEB_NO_OPEN=1`.

### Local daemon and system proxy

When a system proxy or an HTTP/SOCKS proxy is enabled on this machine, the local DSH HTTP authentication requests and the SDK's
WebSocket connections may also be proxied. You can set `NO_PROXY=localhost,127.0.0.1,::1`
and the lowercase `no_proxy` with the same value so that clients connect directly to local services, while external model requests can still go through the proxy.
Both cases are used to accommodate different clients; they are generic client environment settings, not MOSS-specific variables,
and are not required for every user. See `.moss/.env.example` for optional examples. If a bypass-proxy address list already exists, append the local
addresses rather than replacing it. For a remote Reachy daemon, append its host address as needed.

If exchanging the local DSH token for a cookie returns 502 and mux subsequently returns 401, or the SDK reports
`python-socks is required to use a SOCKS proxy`, first check whether the local connection is being proxied.
These symptoms alone do not prove it is a proxy problem. This configuration only affects the processes that read these variables;
it does not modify system proxy settings.

When connecting to an existing Ghost, the `scope` of the network JSON must match the data domain the Ghost actually uses.
The framework uses the scope from the network profile; passing only the CLI `--scope` will not override the value in an existing network profile.
`.moss/networks/lynn.json` is the access configuration for the existing local Lynn; it must be updated when the Ghost's data domain changes.

This repo does not use Lynn's custom b2 wheel; `ghoshell-moss` is installed directly from PyPI.
Installation is governed by `pyproject.toml` and `uv.lock`; do not manually substitute a wheel of the same name.

To launch this repo's Ghost manually (it starts the body automatically via `bringup_nodes: [.]`):

```bash
# First load your saved model and TTS environment variables in the same terminal
NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1 \
  uv run --locked --no-sync moss-ghost --mode default --network local --voice none run deepseek
```

The `local` network listens on `127.0.0.1:20380`; if another Ghost is already listening on that port,
exit it manually or configure a network profile with a separate port for the new Ghost. Do not start another Node for the same robot at the same time.
`--voice none` starts with text interaction first; the robot itself still speaks through `say`.
To enable onboard mic input, change `--voice none` in the command above to `--voice listen`.
In the default mode, `HOST.providers.audio_capture_provider` subscribes to
`audio/pcm/reachy_mini` (16kHz mono s16le v2) and feeds it to the official HostListener;
the capture source does not open the Mac microphone. ASR / etiquette / turn detection are provided by official MOSS.
`--voice listen` only enables the Host's listening side; voice output still calls the body's `say`.

### Audio/video capture acceptance (real hardware, manual)

The hardware extra pins `reachy-mini==1.14.0`, which should match the daemon's 1.14.0.
Upgrading this repo's virtual environment does not replace the SDK loaded in an already-running process, so you must manually restart
the Node and Host that use this environment. First exit the old Host/Node, confirm there is only one Node for the same body, then start with the
`--voice listen` command above; do not run `moss nodes run .` at the same time. No daemon restart is needed beforehand.

1. Check the Node stderr to confirm there is no more SDK/daemon version mismatch, and that you see
   `BodyMicCapture receiving audio` and `Perceiver receiving camera frames`.
   After more than 10 seconds without frames, it will prompt you to check the SDK/daemon media backend; that prompt does not mean an ASR error.
2. Acceptance command for the default MJPEG:

   ```bash
   curl --noproxy '*' -m 4 -D- -o /tmp/reachy-frame.bin http://127.0.0.1:8088/stream
   ```

   It is normal for the continuous stream to return curl 28 when the 4-second timeout expires; the key point is that there are multipart JPEG bytes,
   and that the picture updates with real motion. Calling `vision:look` at the actual address in the channel tree should produce a new image.
3. `vision_infer` is an external service; this repo does not include its installer/launcher. Start the service
   pointed to by `configs/vision.yml` according to its own instructions, and confirm that `POST /detect` accepts JPEG bytes and returns
   `faces` / `gesture` JSON; visiting `/` alone is not enough to verify the detection contract. When faces are present, look/MJPEG
   should show bounding boxes and names/face_id, and `body.head:start_tracking_face` should be able to track.
   When the service is disconnected, the camera still produces images, but you must not claim that recognition/annotation has been accepted.
   The default is `head_tracking: auto`: it uses a reachable external detector,
   otherwise the SDK YuNet detector runs locally on existing camera frames. The SDK
   downloads its pinned model on first use if it is not cached. Local detection is
   anonymous and cannot identify a registered person by name. Explicit `external`
   retains the service dependency. Backend selection takes effect at node startup.
   Both paths use this node's motor guard: idle tracking pauses, the head returns
   to neutral, the action executes, then tracking resumes. The independent daemon
   motor-tracking backend is no longer supported; migrate `head_tracking: daemon`
   to `auto` or `local` and disable desktop face tracking while this node runs.
4. The Host log should contain `ReachyStreamCapture receiving robot audio`. Activate the listener,
   speak to the robot, check `get_loudness_state()`'s recent/segment, and then confirm that
   `<listen>` is received. If PCM arrives but there is no text, check the ASR credentials and network; do not change the turn-detection thresholds first.
5. Regression-test playback and interruption of the robot's `say`, then verify that the music mix is not accidentally cut short by a single source being cleaned up.
   If a GStreamer internal data stream error still appears after SDK alignment, keep the logs from both sides,
   check the daemon media backend, device permissions, the signaling address/port, and direct proxy bypass; whether to restart the daemon
   is up to the operator based on this evidence.

### Camera mode: 1080p60 is too dark (measured on real hardware, 2026-11-21)

On the Reachy Mini Lite, the `1920x1080@60` mode has broken exposure on this camera. At the same moment and in the same
scene, bypassing the node and grabbing frames directly through AVFoundation gave:

| Mode | Average brightness | Brightest pixel | Framing |
| --- | ---: | ---: | --- |
| `1920x1080@60` | 46 / 255 | 110 | Baseline |
| `3840x2160@30` | 114 / 255 | 250 | Same as 1080p |

The lights-on/lights-off comparison (17 with lights off, 49 with lights on) shows that auto-exposure does not compensate at all in this mode; the room is not dark.
The daemon's default mode happens to be exactly this one.

**Two things are already handled automatically on the node side** (`src/reachy_node/components/camera_mode.py`):

- At startup it reads the mode the daemon actually uses from `GET /api/camera/specs` and aligns the local SDK's
  `default_resolution` to it. The client IPC pipeline has no `videoscale`, so when the two modes
  do not match, negotiation fails, which shows up as **no picture at all** plus `Internal data stream error` in stderr;
  once aligned, the node will no longer black out for this reason no matter which mode the daemon uses.
- While the daemon is still on 1080p60, it emits a warning with the fix in the log instead of pretending the picture is fine.

**The daemon side requires a manual change** (those are the daemon process's capture parameters; the node cannot change them): change
`ReachyMiniLiteCamSpecs.default_resolution` in `reachy_mini/media/camera_constants.py` inside the daemon's runtime environment
from `R1920x1080at60fps` to
`R3840x2160at30fps`, then restart the daemon. The path for the desktop daemon looks like

```bash
~/Library/Application\ Support/com.pollen-robotics.reachy-mini/.venv/lib/python3.12/site-packages/reachy_mini/media/camera_constants.py
```

After the change, run `curl --noproxy '*' http://127.0.0.1:8000/api/camera/specs` to confirm that
`default_resolution.name` has changed, then restart the Node. The cost is higher daemon CPU usage
(about one core in practice); that is the 4K scale, which the node cannot offset.

This change lives in the installation directory and **will be overwritten on reinstall or upgrade**, at which point the picture will darken again without any error —
that warning exists precisely for that moment. Until upstream fixes it, do not treat it as part of the repository source.

### SDK rollback

To return to the SDK from before this round, just change `reachy-mini==1.14.0` in the hardware extra in `pyproject.toml`
back to `reachy-mini==1.8.0` and run:

```bash
uv lock
uv sync --locked --python 3.12 --extra hardware
```

Then restart the Node manually. Keep this round's source fixes and other uncommitted changes; do not revert the whole repo.
This rollback restores the SDK version, but re-resolving may keep newer transitive dependencies that satisfy the constraints, and it will again
mismatch the 1.14 daemon. To restore the exact dependency set, use the paired `pyproject.toml` / `uv.lock` snapshot you saved.
This round does not modify the production daemon, nor dances 0.2.1, motor-controller 1.6.0, or rust-kinematics 1.0.3.
