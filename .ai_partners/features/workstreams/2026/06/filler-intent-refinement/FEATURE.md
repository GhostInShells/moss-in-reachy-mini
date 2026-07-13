---
created: 2026-06-30
depends: []
description: 'Advanced tuning of the fast-response filler: refine the reflex brain''s
  intent classification — merge/remove weak buckets and purge presumptuous phrases.'
milestone: null
priority: P2
status: draft
status_note: 措辞收敛（EXCITED/PROUD/GRATEFUL 越权预设清理）也吸并入 m1-voice-track 基3（垫话体验调优步骤）；本线只保留需改分类
  prompt 的桶合并（ATTENTIVE 删除、CHECK/THINK 合并）+ eval harness 重建；2026-07-13 前提变化：部署面已 FILLER_QWEN=0
  纯随机模板试效果，若可接受则本线的分类桶合并可能整体不再需要
title: Filler Intent Refinement
updated: '2026-07-13'
---

# Filler Intent Refinement

> Use `moss features set-status filler-intent-refinement <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

`fast-response-filler` shipped: a local Qwen reflex brain classifies the user
utterance into one of ~23 `FILLER_BUCKETS` and speaks a pre-written opener to mask
cloud-LLM latency. That feature is complete and live. This track is the *advanced
optimization*: tighten the intent classification so the spoken opener fits the
user's actual intent more often, with fewer presumptuous or redundant phrases.

The reflex brain's safety property still holds — it only selects a bucket, never
generates content, so a misclassification can only shift tone, never lie. This
work makes the tone shifts rarer and the phrase set tighter.

## Design Index

- Parent feature: `../fast-response-filler/FEATURE.md` (the filler mechanism, the
  23 buckets, and the phrase-design rules this work builds on).
- Core implementation: `src/framework/mindflow/filler_audio_nucleus.py`
  (`FillerAudioNucleus` + `FillerAudioNucleusMeta`).

## Key Decisions

<!-- Record each meaningful design choice. This is what the next AI incarnation reads first. -->

## Open / Next

- **Merge/remove weak buckets.** ATTENTIVE is the catch-all (all misclassifications
  land here, and "user about to tell a long story" is hard to detect anyway); its
  phrases (`嗯……/嗯,好/嗯哼/嗯嗯`) add ≈ nothing over `DEFAULT_FILLERS`, so it's a
  strong candidate to delete entirely and let those utterances fall to the template.
  CHECK, after being softened from action-promising "查/找" to non-committal
  "看看/瞧瞧", is now near-identical to THINK — merge candidate. Both need a
  classifier-prompt (`head`) edit + accuracy re-test.
- **Trim still-presumptuous phrases in EXCITED / PROUD / GRATEFUL.** Filler text must
  never presume the user's situation (it prefixes everything the big model then
  says). GRATEFUL is reverse-thanking — the robot shouldn't thank a user who just
  thanked it; most already removed. EXCITED / PROUD may still hold phrases that
  assume the user's circumstances. This does NOT depend on a classifier change and
  can be done independently.
- **Re-build a classification eval harness.** The original scratch scripts
  (`/tmp/filler_eval*.py`) were not committed and are gone. Any bucket merge/removal
  needs an accuracy re-test; decide whether to commit a proper eval fixture this
  time (kept out of the unit suite — heavy model dep belongs in a benchmark).

## Implementation Notes

<!-- Gotchas, non-obvious behaviors, reasons for rejecting simpler alternatives. -->