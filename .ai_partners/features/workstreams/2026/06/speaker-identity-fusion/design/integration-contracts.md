# Integration Contracts

## Inputs

From Listener:

```text
UtteranceAudio
  utterance_id
  monotonic start/end
  mono PCM
  sample rate
  quality metrics
```

From Spatial Listening:

```text
SpatialSpeakerEvidence
  utterance_id
  active_speaker_track_id
  confidence
  ambiguous
```

From Encounter Identity:

```text
PersonRef
EncounterBinding
IdentityEvidenceWriter
```

## Outputs

```text
SpeakerAttribution
  utterance_id
  speaker_id
  speaker_name
  confidence
  evidence
  status
```

Resolved identity may be asynchronous. A correction event must reference the original
utterance ID.

## Ownership Rules

- Voiceprint repository stores consented embeddings only.
- Encounter Identity owns PersonCard and confirmation state.
- Spatial Listening owns track-direction evidence.
- This feature owns voice scores and anonymous speaker clusters.
- No component rewrites SpeechTopic history in place.

## Provider Contract

```text
SpeakerEmbeddingBackend
  prepare()
  embed(samples, sample_rate)
  close()
```

Backend selection waits for Lite benchmark results. The service must support an
`unknown` result and must never force top-1 identification.
