# Phase 1 Explicit Binding Spec

## Objective

Allow Lynn to remember user-confirmed onsite names and facts against a visual `track_id`.

## Non-Goals

- No automatic self-introduction extraction.
- No voiceprint or DoA evidence.
- No face embedding persistence.
- No automatic long-term PersonCard storage.

## Models

Implement:

```text
Encounter
PersonRef
PersonCard
EncounterBinding
IdentityEvidence
```

Phase 1 evidence types:

```text
user_confirmation
user_correction
explicit_command
```

## Storage

Use a dedicated encounter repository under:

```text
.moss_ws/runtime/encounters/<session_scope>/
```

The active encounter may be persisted for restart recovery, but visual bindings expire
when their referenced tracks end. PersonCard retention remains `encounter` by default.

## Commands

```text
observe_people()
confirm_identity(track_id, name, preferred_address?)
correct_identity(track_id, name)
remember_person_fact(track_id, fact)
get_person_context(track_id)
forget_encounter_person(person_id)
```

## Context

Render only visible tracks and confirmed/probable bindings. Include explicit warnings
for unresolved candidates.

## Tests

- Confirmation, correction, and revocation.
- Two same-name PersonCards remain distinct.
- Track ending invalidates EncounterBinding.
- No write to FaceRecognizer or SimpleMemory.
- Context does not call an unconfirmed person by name.

## Completion Criteria

- User can identify two visible people and correct a mistaken binding.
- Lynn retains their names and facts within the encounter.
- Visual track changes never mutate permanent face identity.
