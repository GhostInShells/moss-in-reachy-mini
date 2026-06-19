# Phase 1 Implementation Spec

## Objective

Create, research, review, activate, and archive a text-only event person brief with
field-level sources.

## Non-Goals

- No photo download or face matching.
- No onsite identity binding.
- No changes to FaceRecognizer.
- No automatic long-term memory write.

## Proposed Modules

New package:

```text
src/framework/apps/person_preparation/
  __init__.py
  models.py
  repository.py
  service.py
  channel.py
  provider.py
```

Manifest integration:

- `.moss_ws/src/MOSS/manifests/channels.py`
- `.moss_ws/src/MOSS/manifests/providers.py`

Tests:

```text
tests/person_preparation/
  test_repository.py
  test_service.py
```

## Contracts

Use Pydantic models:

```text
PersonRef
EventBrief
PersonBrief
ResearchEvidence
```

Required evidence fields:

- `kind`
- `content`
- `retrieved_at`
- `confidence`
- `source_url` when the source is internet research
- `source_title`

## Storage

```text
.moss_ws/runtime/person_preparation/<session_scope>/
  index.json
  events/<event_id>/event.json
  events/<event_id>/people/<person_id>.json
```

Repository writes must be atomic at the individual JSON-file level. The active event ID
is stored in `index.json`.

## Commands

First version:

```text
create_event(title, starts_at?, location?, topic?)
add_person(event_id, name, aliases?, role_hint?, organization_hint?)
research_person(event_id, person_id)
get_event_brief(event_id?)
activate_event(event_id)
archive_event(event_id)
```

`research_person` may be asynchronous. It must validate output before repository writes.

## Existing Services

- Register `AgentTaskProvider` and `agent_task_chan` if AgentTask is reused.
- Correct the `VolcWebsearchService.websearch(q, count)` call signature.
- Extend search results with URL/source fields before claiming traceability.
- Keep research agent output in a temporary file until Pydantic validation succeeds.

## Context

Only the active event contributes context:

- event title and purpose
- important people: name, role, one-line expertise
- clear labels for verified fact, user context, and inference
- instruction not to claim visual recognition

Do not inject full evidence or source articles.

## Tests

1. Event and person CRUD.
2. Active event selection.
3. Archive removes an event from active context.
4. Invalid research output cannot overwrite a valid brief.
5. Same-name people have distinct IDs.
6. User correction takes precedence in rendered context.
7. No face-recognition storage is touched.

## Completion Criteria

- A user can prepare one event entirely through commands.
- Restart preserves the active brief.
- Every researched fact is source-labelled.
- Show mode can read the active summary without loading full research files.
