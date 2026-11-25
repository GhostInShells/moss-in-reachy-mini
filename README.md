<p align="center">
  <img src="assets/architecture/moss-reachy-butterfly.en.png" alt="MOSS Ghost and Reachy Mini perception-action loop" width="100%">
</p>

<h1 align="center">Reachy Mini Node</h1>

<p align="center">
  Let MOSS Ghost perceive, express intent and act through Reachy Mini.
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12 or newer"></a>
  <a href="https://github.com/GhostInShells/MOSShell/releases/tag/v0.1.0-beta3"><img src="https://img.shields.io/badge/MOSS-v0.1.0--beta3-4f6f8f" alt="MOSS v0.1.0-beta3"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-356a49" alt="Project code: MIT"></a>
  <a href="docs/HARDWARE_TESTING.md"><img src="https://img.shields.io/badge/Status-Experimental-b77d32" alt="Experimental"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#three-primary-channels">Channels</a> · <a href="docs/ARCHITECTURE.md">Architecture</a> · <a href="#how-motion-works">Motion</a> · <a href="#documentation">Documentation</a>
</p>

---

Connect a MOSS Ghost to Reachy Mini through one node. The robot owns its motors,
speaker, camera and microphone; the host owns reasoning, ASR and turn detection.
Use the bundled Ghost or bring your own host.

[Architecture and call sequence](docs/ARCHITECTURE.md)

> [!NOTE]
> Experimental integration. Offline tests validate software contracts; real-device
> results and untested capabilities are recorded separately. Start with the
> [hardware checklist](docs/HARDWARE_TESTING.md).

## Quick start

Choose the path that matches your setup. Run commands from the repository root.

### Without a robot

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12:

```bash
uv sync --locked --python 3.12
uv run --locked --no-sync pytest -q tests/test_matrix_smoke.py
```

The offline Echo smoke test checks real local mesh transport, discovery, status,
macros and synthetic PCM. It simulates neither motors nor camera frames.

### With a real Reachy Mini

Start the Reachy Mini daemon. The SDK is pinned to **1.14.0**; check daemon alignment
and platform media requirements in [INSTALL.md](INSTALL.md).

```bash
uv sync --locked --python 3.12 --extra hardware
uv run --locked --no-sync moss nodes install .
```

Configure `DEEPSEEK_API_KEY` in the launch environment and install DSH `0.2.0-rc.2`
as described in the installation guide. Set `SEED_API_KEY` for TTS/ASR, or
`REACHY_NODE_DISABLE_TTS=1` for motion-only testing.

```bash
uv run --locked --no-sync moss-ghost \
  --mode default --network local --voice none run deepseek
```

This starts the body automatically. Run one node per robot. Switch to `--voice listen`
after validating microphone transport and ASR. For a remote daemon, set `REACHY_NODE_HOST`.
Host credentials must be exported in its launch environment; the root `.env` configures
the node process, not its parent host.

<details>
<summary><strong>Connecting your own Ghost or another machine</strong></summary>

Use matching network profiles and scopes. Resolve the actual host mesh alias;
node names are not universal CTML paths. See the [integration guide](docs/INTEGRATION.md)
for external bringup, audio capture providers and shared media indexes.

</details>

## Three primary channels

| 👁 Vision | 🤖 Body | 🔊 Sound |
| :--- | :--- | :--- |
| `vision` | `body` | `sound` |
| Camera frames, presence and appearance | Head, antennas, dance, emoji and idle tracking | Audio playback, pause/resume and volume |
| `look` · `show_appearance` | `dance` · `emoji` · `start_tracking_face` | `play_sound` · `stop_sound` · `set_volume` |

All three are siblings under one mesh root. Recording is an auxiliary channel.
Speech remains on the root as `say`/`mute`; onboard PCM is delivered to the host,
where listening, ASR and turn detection run.

## How motion works

**Idle tracking → pause → neutral head → body action → resume tracking.**

- Awake starts automatic face selection. `start_tracking_face` accepts an optional
  visible target name; omit it for automatic selection.
- `head_tracking: auto` uses the configured external detector when reachable,
  otherwise local SDK YuNet anonymous face boxes (first use may download the SDK's
  pinned model). Identity/gesture recognition needs
  the external service. Explicit `external` mode retains that dependency.
- Motor actions share one guard; cancellation releases it. Vision reads and sound
  playback have independent channels and do not reset the head.
- `stop_tracking_face` switches to breathing. `head_reset` preserves the idle policy
  unless an explicit mode is supplied. `emotion` remains an alias of `emoji`.
- `waken` and `asleep` describe motor lifecycle. Command execution does not need
  a separate user-selectable `running` state; idle no longer times out into sleep.

See [channel and motion design](docs/CHANNELS.md) for the command migration and
tracking ownership boundaries.

## Documentation

| Start here | Build and contribute | Release |
| :--- | :--- | :--- |
| [Install & troubleshoot](INSTALL.md) | [Contributing](CONTRIBUTING.md) | [GitHub / Hugging Face](docs/RELEASING.md) |
| [Integration](docs/INTEGRATION.md) | [Node contract](NODE.md) | [Open-source audit (中文)](docs/OPEN_SOURCE_AUDIT.zh-CN.md) |
| [Hardware checklist](docs/HARDWARE_TESTING.md) | [Security & privacy](SECURITY.md) | [Third-party notices](THIRD_PARTY_NOTICES.md) |

## Development and verification

```bash
# Full offline suite; requires the hardware Python extra, not a physical robot.
uv run --locked --no-sync pytest -q
python3 scripts/check_publication.py
python3 scripts/check_assets.py

# Read-only real-daemon precheck.
uv run --locked --no-sync python scripts/hardware_smoke.py
```

<details>
<summary><strong>Opt into real-device acceptance</strong></summary>

Exit existing Ghost/node processes first. This command moves the robot and plays a
short quiet tone. It uses an offline model and does not save captured media:

```bash
uv run --locked --no-sync python scripts/hardware_smoke.py --motion
```

Cloud model reasoning, TTS and ASR require separate service acceptance. Emotion
motions ship as JSON; optional emotion audio is not bundled. TTS and user-supplied
sound playback are independent. See [installation](INSTALL.md).

</details>

New developer comments and diagnostic logs use English. Chinese speech fixtures
and existing complex MOSS Ghost prompts are retained as multilingual behavior.

## License

Project-owned contributions use [MIT](LICENSE). Third-party code and assets retain
their original terms; pending provenance is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
This independent integration does not imply endorsement by the named vendors.
