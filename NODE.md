---
name: bodies_reachy_mini
title: "Reachy Mini"
description: "ReachyMini body node: speak (say), onboard mic capture and streaming, visual tracking, head motion, dance, music playback, video recording"
category: bodies
platforms: ["linux", "mac"]
singleton: true
exec:
  command: .venv/bin/python
  args: main.py
---
ReachyMini body node.

**Speaking happens in this process** (local TTS synthesis + the speaker belongs to it); **listening only emits PCM** — each frame from the onboard mic is packed into a v2 self-describing packet and published to `audio/pcm/reachy_mini`; ASR / turn detection / etiquette / signal all belong to the listener app. This process does not hold an ASR / ListenerController, nor does it emit ClauseTopic / ListenerSignal on its own.

The listening pose is driven by local sound pressure and the listener's `ClauseTopic(role=user)`; speaking takes priority; the thinking pose only appears when the host publishes a compatible `ThinkingTopic`. Poses do not participate in voice turn detection.

It exposes one root with three primary sibling channels:

- **reachy_mini** (root): `status` checks daemon health; `say` / `mute` synthesize and play speech when TTS is enabled.
- **reachy_mini.vision**: `look`, `show_appearance`, camera/presence notices.
- **reachy_mini.body**: waken/asleep motor lifecycle, `dance`, `emoji` (`emotion` alias), head/antenna actions and automatic idle tracking.
- **reachy_mini.sound**: playback, pause/resume/stop and volume.
- **reachy_mini.video_recorder**: auxiliary recording capability.

Motor actions serialize. Before an action entered from tracking, cancel/await the
tracker, return the head to neutral, execute the action, then resume the idle policy.
Vision reads and sound playback do not acquire the body motor guard. No separate
model-selectable `running` state is required; the queue and lock track execution.
Awake idle no longer transitions automatically through boring to asleep.

The root speech command still follows MOSS parent-child occupancy: speech issued
first may queue later child commands; an already-dispatched body action can run
alongside later speech. Resolve aliases from the actual mesh tree.
See [docs/CHANNELS.md](docs/CHANNELS.md) for the path migration.

Nodes managed in the same workspace usually use `matrix.mesh.bodies_reachy_mini`; external integrations should follow the actual alias shown in the mesh. TTS authentication is described in `.env.example`; when TTS is explicitly disabled, `say`/`mute` are not registered. Simulation mode only provides `status`.

When vision is enabled, `vision` uses a static description to introduce its appearance and the image usage rules, and uses `named_notices` to announce camera availability and presence summaries as they change. When the camera is unavailable, the previous presence summary is retracted; ordinary refreshes do not attach images. `vision:look` returns the latest available camera frame on demand and annotates how long ago it was captured; frames older than 3 seconds are not sent. `vision:show_appearance` returns the static appearance reference image on demand, independent of camera frames or session state. Whether images in command-result history are sent to the model again is managed by the Ghost; the node does not delete local attachments.

> For the listening side to be heard by the ghost, the listener node must be online — **sources carry no primary/secondary distinction** (primary source removed 2026-09-28),
> and the body's onboard mic occupies one sub-channel on the model surface as `matrix.mesh.sensors_listener.reachy_mini`.
> When the listener is offline, the body can still react to local sound pressure, but the Ghost will not receive recognition results.
