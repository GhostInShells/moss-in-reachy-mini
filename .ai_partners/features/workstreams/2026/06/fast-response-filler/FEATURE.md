---
created: 2026-06-30
depends: []
description: Mask 3-5s cloud-LLM latency by speaking a neutral filler (text + emotion)
  the instant speech ends — a local Qwen "reflex brain" picks the filler, the slow
  brain continues from it.
milestone: null
priority: P2
status: completed
status_note: Shipped + live-tested；2026-07-08 整机复验：快速响应全链路 ✅（当次 Ollama 未起，走兜底池）；打断边界=思考期可打断、TTS
  播放期被 gate 挡（无 AEC，架构边界），播放期 barge-in 并入 spatial-listening/AEC 讨论；2026-07-13 m1-voice-track
  T2：filler_audio_nucleus 按 channel 分流（ambient 只感知，不触发垫话/打断），部署面设 FILLER_QWEN=0 纯随机模板试效果
title: Fast Response Filler
updated: '2026-07-13'
---

# Fast Response Filler

> Use `moss features set-status fast-response-filler <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

The voice path is `signal → nucleus → mindflow → cloud LLM → logos → shell`. The
cloud LLM round-trip is 3-5s, during which the robot is silent — it feels
unresponsive, like it didn't hear you. We want a "秒回" (instant-reply) feel: the
moment the user stops speaking, the robot should already be making a sound and a
small motion, *before* the big model has decided anything.

The trick: at the **nucleus** stage (which runs locally, on the perception loop),
fill `Impulse.logos` with a short neutral opener. `ghost_runtime._run_articulator`
sends `moment.command_logos` (from `impulse.logos`) to the shell at t0 — so the
user hears the first feedback immediately — then the big model's logos appends to
the *same* explanation stream at t1. One utterance, two brains.

## Design Index

- Core implementation: `src/framework/mindflow/filler_audio_nucleus.py`
  (`FillerAudioNucleus` + `FillerAudioNucleusMeta`).

## Key Decisions

- **The reflex brain selects a格子, it never generates content.** A local Qwen
  (`qwen2.5:1.5b` via Ollama) classifies the user utterance into one of the
  `FILLER_BUCKETS` CODEs and we look up a pre-written phrase + emoji for that
  bucket. The model only emits a CODE — it can never blurt out a concrete
  conclusion the big model would then contradict 3-5s later. This is *the* safety
  property: a misclassification only shifts the tone slightly, it can never lie.
  → because of this, misclassification is harmless, so the buckets can be many and
  fine-grained (currently 23).

- **1.5b, not 0.5b.** Eval (`/tmp/filler_eval*.py`): on 3-way classification 0.5b
  scored ~50%, 1.5b ~83%. More buckets demand more discriminative power. 1.5b adds
  ~150ms latency, negligible against the 3-5s being masked.

- **Filler text must NEVER presume the user's situation.** First-principles: the
  reflex opener prefixes *everything* the big model subsequently says, so it must
  be carefully, finely designed and non-committal. Phrases that assume the user's
  fortune (e.g. "替你开心，") are jarring and can clash with the real reply.
  Phrases express only the robot's *stance* (attention / warmth / hesitation).
  Empathetic openers like "没事的"/"慢慢说" are good; presumptuous ones are not.

- **Two hard tests every phrase must pass** (derived while reviewing all 23 buckets
  against real bad cases):
  1. **The user has already finished speaking** — the filler fires on SPEECH_FINAL,
     i.e. the turn has passed back to the robot. So "invite-to-continue" phrases
     (`你说`, `我听着呢`, `慢慢说`, `然后呢`, `我听听`, `你慢慢说`) are wrong: the
     robot shouldn't ask the user to keep talking, it should be *answering*. All of
     these were purged (SAD / CALM / WORRY / CURIOUS).
  2. **The slow brain must be able to continue from it** — mentally append a reply
     and check it reads naturally. `嗯,我在，` fails: "嗯,我在,光速是三十万公里" jars.
     Bare single-char interjections (`哦?`) are too clipped to open with. The only
     openers that survive *any* continuation are content-free hesitations (`嗯……`)
     or thinking stalls (`让我想想，`) — which is why the catch-all bucket can only
     be short. Length is carried by the motion + the streamed big-model logos, NOT
     by the filler text.
  3. **No bare/directionless interjections, even when the bucket is right.**
     `诶，`/`哦?`/`嗯哼，` read as "didn't catch that" or dismissive — e.g. "你好" was
     correctly bucketed GREET but answered `诶，`, which feels like a non-response.
     A right classification with a flat phrase still disappoints. Greetings must be
     warm hellos (`嗨，`/`你好呀，`), not a noncommittal grunt.

- **Misclassification harmlessness beats classifier accuracy.** A 1.5b model
  keyword-matches: "你今天出门注意天气哦" (a caring remark, no request) was bucketed
  CHECK → "让我找找，", absurdly promising a search that doesn't exist. Two fixes,
  the second being the durable one:
  - Classifier `head` now says *judge intent, not keywords* — merely mentioning
    weather/time without asking isn't CHECK/ACK.
  - **The real defense: de-fang the committal buckets.** CHECK's phrases were
    softened from action-promising "查/找" ("让我找找") to non-committal "看看/瞧瞧"
    ("我看看哈") — a real weather query still reads fine, and a misfire no longer
    promises a phantom action. Same medicine as the ATTENTIVE catch-all: when a
    bucket catches things it shouldn't, make its phrases survive the miss.

- **ATTENTIVE is the weakest bucket** (catch-all; misclassifications land here, and
  "user about to tell a long story" is hard to detect anyway). Kept deliberately
  minimal (`嗯……/嗯,好/嗯哼/嗯嗯`). Strong candidate to **delete entirely** and let
  those utterances fall to `DEFAULT_FILLERS` — deferred because it needs a
  classifier-prompt change + accuracy re-test. CHECK is now near-identical to THINK
  after softening, so those two are also merge candidates.

- **Emotion CTML first, plain text after — hard ordering.** `_render_logos`
  renders `<reachy_mini:emotion emoji="X"/>{phrase}`. The shell sees the
  self-closing emotion tag first (fires the move/expression), then speaks the
  trailing plain text. The visual motion is forgiving and carries the specific
  feeling; the spoken text stays safe/neutral.

- **Emoji moves capped at ≤4s.** The filler exists to cover 3-5s; its motion must
  finish inside that window or it bleeds over the big model's real reply. So
  buckets whose natural emotion has a long recorded move (sad/tired/loving/shy…)
  fall back to the closest *short* expression. Move duration = last element of the
  `time` array in `.moss_ws/configs/reachy_mini_emotions/{move}.json`; valid emojis
  must exist in `body.EMOJI_MAP`.

- **Tell the slow brain the opener was already spoken.** The filler reaches the
  LLM as `<executing>...</executing>` (via `command_logos` → `memento.inputs_messages`),
  but the model didn't know that was *its own already-spoken opening* and would
  restart with a duplicate. Fix: a per-impulse factual `hint`
  (`_FILLER_CONTINUATION_HINT`) stating the reflex already said it and the model's
  output follows on. **No prohibitions in the hint** — just the fact; let the model
  continue naturally. (Constraint-heavy prompts were tried and rejected.)

- **Override the default audio nucleus by name collision.** `FillerAudioNucleusMeta.name()`
  returns `"audio_nucleus"`, same as the stock `AudioNucleusMeta`; mode manifests'
  dict.update merges by key so this replaces the default audio core wholesale.

## Implementation Notes

- **Never block the perception loop.** `BufferNucleus._process_signal` builds and
  dispatches impulses inside `self._lock` on the perception event loop. Qwen is an
  HTTP call (~150ms warm) — it must NOT run sync in the lock. So: incomplete
  impulses (SPEECH_STARTED, attention grab) dispatch instantly with no filler
  (zero barge-in latency); complete impulses (SPEECH_FINAL) defer — a lock-free
  async task runs Ollama via `run_in_executor` with a hard timeout, fills
  `impulse.logos`, then dispatches.

- **Warmup is mandatory.** Cold model load is ~9s and lands exactly on the scenario
  we're trying to mask, so `__aenter__` kicks off `_warmup` and `keep_alive=30m`
  keeps it resident. Without warmup the first filler always times out to template.

- **Hard timeout → template fallback.** `_QWEN_TIMEOUT=0.6s` (warm classify ~150ms).
  On timeout or any error, fall back to `DEFAULT_FILLERS` random template — never
  slow the perceived response. `FILLER_QWEN=0` disables Qwen entirely (A/B / offline).

- **Re-validate before the lock-free dispatch.** `_fill_and_notify` re-checks
  `not impulse.is_stale()` and the suppress window before calling `_notify_cb`,
  since a newer signal may have superseded it while Qwen was running.

- **`_filler_scheduled_id` dedupes** so the beat loop doesn't schedule the same
  impulse twice or dispatch an empty-logos impulse early.

- All knobs are env-overridable: `FILLER_OLLAMA_URL`, `FILLER_QWEN_MODEL`,
  `FILLER_QWEN_TIMEOUT`, `FILLER_QWEN_KEEP_ALIVE`, `FILLER_QWEN`.

## Open / Next

Shipped and live-tested on the robot (filler voice naturalness, motion timing
inside the window, slow brain continues with no duplicate emoji/restart).

2026-07-08 整机复验（home mode + funasr 后端）划清了打断能力的边界：

- **快速响应 ✅**：SPEECH_FINAL → 垫话 → 慢脑接续，全链路工作。当次测试 Ollama
  未启动，垫话全部来自 `DEFAULT_FILLERS` 兜底池——兜底路径按设计工作，但意图分桶
  未被体验；完整体验需先起 Ollama（qwen2.5:1.5b）。
- **聆听反馈的实际语义是"思考期可打断"**：慢脑生成中用户开口 → SPEECH_STARTED →
  incomplete impulse（interrupt=True）→ 让位，整机已验证（`stop_reason: interrupted`）。
- **TTS 播放期不可打断（架构边界，非 bug）**：播放期间 listener 的 TTS gate
  （`sensors/listener` main.py pre-call gate）丢弃全部麦克风音频——无 AEC 时不 gate
  机器人会听到自己说话→自我打断循环。播放期 barge-in 需要回声消除（AEC，参考信号取
  TTS 播放流）或声纹判别过滤，与 spatial-listening 的硬件麦克风阵列方案合并考虑，
  另立范围。（2026-07-08，与用户确认按此收口）
  - 已另立（2026-07-09）→ `../../07/m1-voice-track/`：F1 播放期打断的主解改为
    T2 双麦架构的**蓝牙私有麦**（近讲、回声弱，私有麦 listener 实例以
    `LISTENER_DISABLE_TTS_GATE=1` 在播放期保持监听）；XVF3800 硬件 AEC 降为
    开放麦播放期监听的增强项。

Further intent-classification tuning — merging/removing weak buckets (ATTENTIVE,
CHECK) and trimming presumptuous phrases (EXCITED / PROUD / GRATEFUL) — moved to
the follow-up workstream `filler-intent-refinement`.