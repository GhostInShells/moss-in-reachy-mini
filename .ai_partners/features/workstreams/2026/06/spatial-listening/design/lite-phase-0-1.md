# Lite Phase 0/1 Implementation Spec

## Objective

Measure and publish reliable DoA observations without moving the robot.

## Preconditions

- Visual Track Foundation Phase 1 is complete.
- Reachy Mini Lite ReSpeaker firmware is compatible with `get_DoA()`.

## Non-Goals

- No automatic head movement.
- No fixed beam changes.
- No speaker identity.
- No WiFi DoA transport.

## Proposed Modules

```text
src/moss_in_reachy_mini/spatial/
  contracts.py
  lite_source.py
  stabilizer.py
  service.py
```

## Output Contract

Use `SpatialAudioSample` and `SpatialAudioObservation` from FEATURE.md. All timestamps
must use `time.monotonic()` in Lite mode.

## Measurement Tool

Provide a diagnostic command or script that records:

- raw angle
- speech activity
- head pose
- body yaw
- visible track centers
- stabilized angle and confidence

Output JSONL suitable for replay tests. Do not save raw audio by default.

## Stabilization

The algorithm must support:

- circular mean across the `-pi/pi` boundary
- angular variance
- minimum speech-active ratio
- stale sample expiry
- explicit ambiguous/unstable state

Thresholds remain configuration values and must be chosen from measurement data.

## Tests

- Circular statistics.
- Stable, noisy, missing, and wrapping angle sequences.
- Speech activity gating.
- Timestamp expiry.
- Replay from recorded JSONL.
- Service failure does not affect ASR or Perceiver.

## Completion Criteria

- Thirty-minute observation run without disrupting audio or vision.
- Left/center/right measurement report.
- Configuration values recorded with the test environment.
- No motor commands issued by this phase.
