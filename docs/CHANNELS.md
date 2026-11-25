# Channels and idle motion / 通道与空闲动作

The node has one mesh root and three primary sibling capabilities:

| Channel | Responsibility | Examples |
| --- | --- | --- |
| `vision` | Camera images, appearance and presence | `look`, `show_appearance` |
| `body` | Motor actions and idle tracking | `dance`, `emoji`, `head_move`, `start_tracking_face` |
| `sound` | Audio playback and volume | `play_sound`, `pause_sound`, `set_volume` |

The root retains `status`, and `say`/`mute` when TTS is enabled. `video_recorder`
is an auxiliary sibling. The onboard microphone publishes PCM to the host;
ASR and turn detection belong to the host listener. The sound channel controls
playback; it does not duplicate the host ASR stack.

这里的视觉通道名称为 **Vision**。视觉、身体、声音在一个根节点下并列；
麦克风采集流与 Host 的监听机制继续共用现有协议。

## Paths and compatibility

With the bundled host's usual alias (external hosts must resolve their actual alias):

```xml
<matrix.mesh.bodies_reachy_mini.vision:look/>
<matrix.mesh.bodies_reachy_mini.body:start_tracking_face/>
<matrix.mesh.bodies_reachy_mini.body:emoji emoji="😊"/>
<matrix.mesh.bodies_reachy_mini.body:head_move yaw="8" duration="1"/>
<matrix.mesh.bodies_reachy_mini.sound:set_volume level="20"/>
```

| Previous path | Current path |
| --- | --- |
| `<alias>.body.vision:look` | `<alias>.vision:look` |
| `<alias>.body.sound:play_sound` | `<alias>.sound:play_sound` |
| `<alias>.body.video_recorder:*` | `<alias>.video_recorder:*` |
| `<alias>.body:emotion` | `<alias>.body:emoji` (`emotion` remains an alias) |

This is an intentional channel-tree migration. Update saved prompts, CTML and macros
that embed old perception/audio paths. Do not mount the same stateful channel twice
as a compatibility alias: that can create duplicate lifecycles and resource owners.

## Motor ownership

Awake starts automatic idle tracking. In `auto` mode, a reachable external detection
endpoint is used; otherwise the pinned Reachy SDK's YuNet detector supplies local
anonymous face boxes. This detector opens no second camera and uses the SDK model
cache; first use downloads its pinned model if absent. It provides no identity or
gesture recognition and works best with a
well-lit frontal face. Explicit `external` requires the configured detection service.
Automatic backend selection happens at startup; restart after changing services.

When visible, the current target remains sticky. Once lost for the short grace
period, automatic selection can choose another visible face. A named target is
pinned and does not switch to another person. Stale camera frames do not drive motors.

Each motor action acquires `Head.idle_yielded`:

1. Hold idle and cancel/await the previous motor writer.
2. If entered from tracking, smoothly return the head/body yaw to neutral.
3. Execute the requested move with exclusive ownership.
4. Release ownership and restore the latest requested idle policy, also on cancellation.

The tracker resets its filter from the actual post-action pose when it resumes.
Before resuming tracking after a motor action, the head and body yaw smoothly
return to neutral even when no face is visible. Camera loss also returns the full
head pose to neutral after the usual face-loss grace period.
Concurrent motor actions serialize. Idle-mode requests arriving during a move are
deferred until it finishes. Read-only vision commands and sound playback do not
acquire the motor guard, so they do not cause a head reset. A nonblocking
`body:tracking_status` exposes the idle policy/ownership for diagnostics.

`start_tracking_face` with no name enables automatic selection. With a visible name
or label it pins that target. `stop_tracking_face` always switches to breathing;
it does not toggle unpredictably between previous modes. `set_idle` sets a temporary
pose for the current command sequence. When the body's blocking command queue
drains, the awake state restores the default tracking policy, retaining a pinned
target if present. `head_reset` preserves the idle policy by default. To stay still
after a sequence, explicitly call `stop_tracking_face` before `set_idle("hold")`.

The independent daemon motor tracker is no longer a supported `head_tracking` backend.
Migrate existing `daemon` configurations to `auto` or `local`, and turn off desktop
face tracking while this node owns the robot. Two independent controllers cannot
guarantee cancellation or exclusive motor writes.

## Do we need a running state?

No additional model-selectable `running` state is needed. Execution is already
represented by the framework's command queue and the motor lock. Adding another
state switch before every CTML command would add transitions and failure cases
without changing ownership.

`waken` and `asleep` remain physical lifecycle states: enable/wake versus sleep/disable
motors. Vision and sound are independent siblings. Automatic `boring`/sleep timers
are removed from the active body surface so idle tracking continues until the user
stops it or explicitly sleeps the robot. The legacy `boring.py` is retained as
unregistered implementation history, not a required interaction state.

无需额外的 `running` 状态。保留电机生命周期用的唤醒/休眠，动作执行由框架队列和互斥锁表达；
取消原先空闲一小时后自动转无聊、再自动睡眠的链路。这里的“空闲”是身体没有电机动作在执行，
与是否收到某个模型的私有推理事件无关，因此外部 Ghost 同样可以使用。

## README presentation references

The README presentation follows established patterns: a compact visual identity,
visible language switch, factual badges, a short navigation row, equal capability
columns, runnable code blocks and collapsible advanced setup. English and Chinese
share the same section structure and hero asset.

References: [LeRobot](https://github.com/huggingface/lerobot/blob/main/README.md),
[Reachy Mini](https://github.com/pollen-robotics/reachy_mini/blob/main/README.md),
[Transformers](https://github.com/huggingface/transformers/blob/main/README.md).
The banner is an original project diagram, not copied vendor branding. No unearned
CI-success, download-count or hardware-certification badge is displayed.
