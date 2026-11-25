# Reachy Mini in the MOSS butterfly

English · [简体中文](ARCHITECTURE.zh-CN.md)

![MOSS butterfly and Reachy Mini Node](../assets/architecture/moss-reachy-butterfly.en.png)

[Full-size image](../assets/architecture/moss-reachy-butterfly.en.png)

The **left wing** receives perception through Mindflow, the **MOSS Ghost** reasons
and expresses intent, and the **right wing** interprets CTML through Shell. Matrix
connects those framework capabilities to independently running cells.

**This repository implements the Reachy Mini body cell and its host-side microphone
adapter.** It uses MOSS's Ghost/Mindflow/Shell; it does not implement another model
runtime. The optional `.moss/` workspace supplies host configuration and a bundled
Ghost home. The same body can be connected to an external compatible host.

## How MOSS calls this node

1. `NODE.md` declares the body cell. `main.py` enters `Matrix.discover().run(main)`.
2. The hardware runtime assembles one root and sibling `vision`, `body`, `sound`
   channels, then calls `matrix.provide_channel(root)`.
3. The bundled host imports `build_matrix_channel()` in its mode. Accepted node
   capabilities are projected into the host tree through channel proxies.
4. The MOSS Ghost sees the projected Python-style command surface and emits CTML.
   Shell interprets the stream and routes the command over Matrix to the node.
5. The node executes a Python command through the SDK/daemon. Results, images and
   errors return through the command path and become later observations.

For the usual bundled-host alias, the calls look like this:

```xml
<matrix.mesh.bodies_reachy_mini.vision:look/>
<matrix.mesh.bodies_reachy_mini.body:emoji emoji="😊"/>
<matrix.mesh.bodies_reachy_mini.body:head_move yaw="8" duration="1"/>
<matrix.mesh.bodies_reachy_mini.sound:set_volume level="20"/>
<matrix.mesh.bodies_reachy_mini:say>你好，我是 MOSS Ghost。</matrix.mesh.bodies_reachy_mini:say>
```

These are command examples, not a script that has been executed. External hosts
must resolve their actual mesh alias rather than assuming `bodies_reachy_mini`.
`say`/`mute` exist only when node TTS is enabled. Network/scope must match, the
host must project the mesh channel, and the node must be accepted and ready.

```mermaid
sequenceDiagram
    participant G as MOSS Ghost
    participant S as Host Shell / CTML
    participant M as Matrix mesh proxy
    participant N as Reachy Mini Node
    participant H as SDK / daemon / robot
    G->>S: Stream body:emoji CTML
    S->>M: Resolve the actual node alias
    M->>N: Dispatch body command
    N->>N: Cancel/await idle tracker
    N->>H: Return head to neutral
    N->>H: Play the requested motion
    H-->>N: Motion call completes
    N->>N: Restore idle tracking policy
    N-->>M: Command result or error
    M-->>S: Return result
    S-->>G: Available in a later observation
```

## What returns through the left wing

| Input | Actual path | Boundary |
| --- | --- | --- |
| Robot microphone | `BodyMicCapture` → PCM v2 on `audio/pcm/reachy_mini` → `ReachyStreamCapture` → official HostListener | Capture is node-owned; ASR, turn detection and listener signals are host-owned |
| Camera availability / presence | Perceiver snapshot → `vision.named_notices` → host channel context | A summary is not an image and does not imply an unsolicited visual impulse |
| Camera image | Ghost calls `vision:look` → recent annotated image in `CommandTaskResult(observe=True)` | Images are requested on demand; frames older than 3 seconds are rejected |
| Command completion / error | Node channel → Matrix proxy → host Shell / observation path | Receiving a result is not a new direct sensor or a guaranteed immediate model turn |
| Local readiness | `node_presence` parameter; root `status` checks daemon health | Presence alone does not prove remote command synchronization |

The model is not fed continuous camera frames. The MJPEG server is a separate
viewing/media surface. Local face detection and idle tracking continue without
asking the MOSS Ghost to reason on every frame.

Speech recognition requires the host listener to be enabled and an ASR provider
configured. Capturing/publishing PCM itself does not require ASR credentials.

## What this repository owns

| Module | Responsibility |
| --- | --- |
| [NODE.md](../NODE.md), [main.py](../main.py), [entrypoint.py](../src/reachy_node/entrypoint.py) | Node discovery, entry point, simulation status and root health |
| [runtime.py](../src/reachy_node/runtime.py), [moss.py](../src/reachy_node/moss.py) | Resource lifecycle, microphone publishing, channel assembly and Matrix exposure |
| [HOST/channels.py](../.moss/modes/default/src/HOST/channels.py) | Host-side Matrix channel and mesh projection |
| [HOST/providers/default.py](../.moss/modes/default/src/HOST/providers/default.py), [stream_capture.py](../src/reachy_node/audio/stream_capture.py) | Subscribe to the real robot PCM as the HostListener's capture source |
| [vision.py](../src/reachy_node/components/vision.py), [perceiver.py](../src/reachy_node/vision/perceiver.py) | Camera snapshots, presence notices, local/external detection |
| [waken.py](../src/reachy_node/state/waken.py), [head.py](../src/reachy_node/components/head.py), [head_tracker.py](../src/reachy_node/components/head_tracker.py) | Motion commands, default idle tracking, exclusive motor ownership and recovery |
| [sound.py](../src/reachy_node/components/sound.py), [audio/](../src/reachy_node/audio) | File playback, mixer, robot speaker/capture adapters |
| [thinking.py](../src/reachy_node/integration/thinking.py) | Optional compatible host thinking events used for local idle feedback; not the model reasoning engine |

`sound` controls playback and volume; microphone transport is a node runtime
stream, not a duplicate ASR stack hidden in the sound channel. Root `say` uses the
node's TTS/player rather than moving speech synthesis to the external host.

## The local loop beneath the butterfly

Awake idle selects a face and tracks it with the node's visual servo. A body action
acquires a shared motor guard, cancels/awaits the tracker, returns to neutral,
executes, then restores the requested policy. No extra model-selectable `running`
state is needed. See [channel/motion design](CHANNELS.md).

Separate sibling capabilities can progress independently, subject to MOSS's
parent/child occupancy and command queue rules. A root `say` issued first can
queue later child actions; an already-dispatched body action can overlap later
speech. This diagram is not a promise of unrestricted parallel motor control.

## Artwork and source of truth

The two Node labels show the input and output sides of the **same body cell**.
The central physical Reachy Mini connects both paths; MOSS Ghost above it is the
logical reasoning core, not a claim that the model runs inside the robot.
The left route carries sensing; the right route drives actions. Both physical
interfaces use the SDK/daemon, while node-to-host traffic uses Matrix.

The overview was generated with the built-in image model using the robot reference
and then reviewed against the implementation. The generation/refinement prompts
are recorded in [the artwork notes](../assets/architecture/IMAGEGEN_PROMPTS.md).
The sequence diagram and source map above remain the detailed implementation
reference. The runtime was not changed for this visual update.

The butterfly concept follows [MOSS Beta3](https://github.com/GhostInShells/MOSShell/blob/v0.1.0-beta3/README.md),
matching the pinned `ghoshell-moss==0.1.0b3`. No person or portrait from the reference
screenshots is included.
