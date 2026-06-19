# Phase 1 Implementation Spec

## Objective

Expose stable `track_id` values in every perceived face while retaining compatibility
with existing name-based consumers.

## Non-Goals

- No new tracking algorithm.
- No lifecycle event bus yet.
- No changes to permanent face enrollment storage.
- No Encounter Identity or Spatial Listening implementation.
- No cross-restart identity.

## Files

Modify:

- `src/framework/vision/models.py`
- `src/framework/vision/perceiver.py`
- `tests/vision/test_perceiver.py`

Review for compatibility, but avoid behavior changes unless required:

- `src/framework/vision/presence_detector.py`
- `src/moss_in_reachy_mini/components/vision.py`
- `src/moss_in_reachy_mini/components/head_tracker.py`
- `src/moss_in_reachy_mini/components/head.py`

## Implementation

1. Extend `FaceTracker.update()` to return stable track IDs separately from display
   labels. Do not expose the internal dictionary.
2. Add the fields defined in `data-contracts.md` to `Position`.
3. Build each `Position` with:
   - `track_id` from the tracker
   - `display_label` from the current visitor/known display logic
   - `strong_identity_name` from `FaceRecognizer.match()`
   - `is_strong_identity` based only on the recognizer result
4. Keep `name` and `is_recognized` compatibility accessors until all consumers migrate.
5. Do not replace a track ID when an unknown face later matches a strong identity.
6. Keep current PresenceDetector behavior in this phase, even if it still consumes
   display labels. Its migration belongs to Phase 2.

## Compatibility Rules

- Existing context must still show known names.
- Existing face enrollment verification must still find the enrolled name.
- Existing HeadTracker behavior must remain unchanged.
- Existing `visitor_N` labels remain available for display.
- Serialized `KnownFace` data is untouched.

## Tests

Add or update tests for:

1. Every detected face has a non-empty `track_id`.
2. The same spatial face keeps its `track_id` across frames.
3. Two faces receive distinct IDs.
4. A visitor becoming a known face keeps the same `track_id`.
5. `name` returns the current display label.
6. `is_recognized` remains compatible with strong identity matching.
7. Existing Perceiver, PresenceDetector, face enrollment, and vision tests pass.

## Completion Criteria

- Contracts match `data-contracts.md`.
- No consumer regression.
- No new identity persistence.
- `git diff` contains the corresponding FEATURE.md update when code is committed.
