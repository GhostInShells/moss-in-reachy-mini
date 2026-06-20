# MVP Contracts

## Preconditions

- Visual Track lifecycle events exist.
- Spatial Listening exposes Attention Arbiter and stable direction observations.

## Service Boundary

```text
PersonReacquisitionService
  set_interaction_target(target)
  clear_interaction_target(reason)
  on_track_event(event)
  on_spatial_event(event)
  cancel(intent_id)
  current_state()
```

## Required Context Inputs

- current mode
- current channel state
- blocking command active
- TTS/music/performance active
- active speaker track
- current Attention Arbiter owner
- face enrollment active

## Deterministic Outputs

The service emits only:

```text
ReacquisitionIntentChanged
AttentionRequest
ReacquisitionResult
```

It does not call motor APIs or send free-form prompts.

## MVP Search Steps

```text
hold
last_position
spatial_cue
local_glance
```

`explicit_scan` is excluded from MVP.

## Result Semantics

- `reacquired`: a valid track was obtained.
- `cancelled`: intent no longer matters or was explicitly stopped.
- `deferred`: opportunity is temporarily blocked.
- `failed`: at least one step ran and the budget was exhausted.

Elapsed time alone never produces `failed`.

## Test Matrix

- Target lost during conversation.
- Known bystander lost without interaction target.
- Dance, enrollment, TTS, and another active speaker.
- Track returns during hold.
- Spatial cue appears after loss.
- Budget exhaustion and cooldown.
- Attention request is preempted.
