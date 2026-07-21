---
created: 2026-07-16
depends: []
description: home layout 心核 orb_mood 接通用 Topic：speaking 接 audio/runtime speaker
  快照，listening 接 hearing(HearingTopic kind=started/final/aborted)，thinking/executing
  暂无干净信号源，明确延后。
milestone: null
priority: P1
status: in-progress
status_note: speaking+listening 双路接线落地(2026-07-21):listener pipeline HearingTopic 上 Zenoh
  总线，reflex 侧双窗口统一 eval_mood，优先级 speaking>listening。thinking/executing 未实装。
title: Orb Mood Wiring
updated: '2026-07-21'
---

# Orb Mood Wiring

> Use `moss features set-status orb-mood-wiring <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

home layout 心核（orb.js）有五个视觉态 idle/listening/thinking/speaking/executing，
视觉全部做完（MOODS 预设 + data-mood 插值过渡），但 `orb_mood` 从未被任何运行时信号
驱动过——永远停在 idle。这是 reflex-home-layout / home-layout-stagecraft 两个已收口
feature 留下的债（"待 Topic 原生驱动"）。

原则（用户定调）：**信号源必须是 MOSS 已有的通用 Topic**，不为五态定制信号源，
也**不在 UI 侧自己推导状态**（拒绝 derive 层）。

## Scope

排查全部候选 Topic 后的结论：

| orb 态 | 信号源 | 结论 |
|---|---|---|
| speaking | `audio/runtime`（AudioRuntimeTopic, device_name=="speaker"） | ✅ 已接。TTS 实际播放的硬信号，快照语义，干净 |
| listening | `hearing`（HearingTopic, kind="started"/"final"/"aborted"） | ✅ 已接（2026-07-21）。listener pipeline 发布的话语生命周期，kind="started"=正在听，"final"/"aborted"=听完了 |
| thinking | 无干净通用源 | ⏸ 延后 |
| executing | 无信号源 | ⏸ 延后 |

listening 此前评为"无干净通用源"是因为 HearingTopic 只走 mindflow 信号总线
（进程内），从未 pub 到 Zenoh 总线（跨进程）。2026-07-21 在 listener pipeline
的 `_emit`/`_finalize`/`_abort` 三处加了 `session.topics.pub(topic)`，
HearingTopic 成为真正的跨进程 Topic，reflex 侧可订阅。

## Key Decisions

- **只用 `audio/runtime` 驱动 speaking**。发布源是
  `ghoshell_moss/host/speech/player/miniaudio_player.py::_wire_speaker_topic`：
  首帧播放发 `running=True`，播完经防抖 Timer（`_time_to_wait()+0.1s`）发
  `running=False`——防抖已在源头做好，UI 侧无需再消抖。发布进程是拿
  StreamAudioPlayer 播 TTS 的 host cell / ghost 进程（`AudioPlayerProvider`
  默认带 MatrixAudioTransport，无需额外配置）。
- **快照读法照抄 listener**：`sensors/listener/main.py::_speaker_running`
  ——window 逆序扫最新一条 `device_name=="speaker"` 的 `running`（多设备共用
  该 topic，必须按 device_name 过滤）。
- **拒绝 InteractionStateTopic**：它把 mic/ASR/TTS 三路边沿揉进一个标量状态机，
  由耳朵进程反推"思考中/说话中"，语义混浊；且标量态无法表达 MOSS 全双工
  （边听边说边做）。不因为它现成就接。
- **拒绝 UI 侧推导**：曾提议 ~20 行 derive_presence 纯函数从多 topic 推五态，
  用户明确否决（"不要自己推导"）。
- **listening 接 HearingTopic（2026-07-21）**：`HearingTopic`（`framework/topics/hearing.py`）
  是 hearing-architecture 落地的话语生命周期契约，事件流 `started → partial* →
  (final | aborted)`。kind="started" 语义恰好是"用户开口，系统在听"——比已删除的
  InteractionStateTopic 干净（不揉 mic/ASR/TTS 三路），比废弃的 SpeakingStateTopic
  完整（带 aborted 终态）。发布源是 listener pipeline 的 `_emit`/`_finalize`/`_abort`
  （2026-07-21 加 `topics.pub`），跨进程经 Zenoh 到达 reflex。
- **双路统一 eval，speaking 优先**：reflex 侧同时订阅 `AudioRuntimeTopic` +
  `HearingTopic` 两个 window，任一变化触发 `_eval_mood()`：先扫 speaker.running
  → speaking，再扫 hearing kind → listening/idle。speaking 优先级高于 listening
  （TTS 是硬信号，listening 可能来自 ambient 通道噪声）。共用 `_last_mood` 去重。

## Implementation Notes

- **mixin 字段陷阱已根治**：`orb_mood` 在 `OrbMoodMixin`（home/layout.py），
  故意不进 HomeLayout `__annotations__`——历史上 `apply_event` 只查子类
  注解，`SetEvent(field="orb_mood")` 会被**静默忽略**（reflex-home-layout/
  FEATURE.md:86-88 的警告）。本 feature 的修法是治通用 reducer 而非加特例：
  `LayoutMixin.apply_event`（viewkit/helpers/mixin.py）注解查找**沿 MRO 合并**，
  mixin 字段从此走正常总线路径。命令面（event_generator）与快照
  （LayoutSnapshot）仍只扫子类注解，AI 隐身不变。曾试过在 moss_listener
  特判 MoodEvent 直写 state——被否（脏），不要再走回头路。
- 接线落点：`moss_in_reflex.py::moss()` 内、provide_channel 之前。
  - speaking：`create_window_for(AudioRuntimeTopic, max_size=10)`
  - listening：`create_window_for(HearingTopic, max_size=5)`
  - 两路共用一个 `_eval_mood()`：先扫 speaker.running → speaking，再扫
    hearing kind → listening/idle。任一 window 变化触发，`_last_mood` 去重，
    `call_soon_threadsafe` 投 `SetEvent(field="orb_mood")` 进 QUEUE。
- `AudioRuntimeTopic` 定义在 `ghoshell_moss/topics/audio.py`，
  topic_name="audio/runtime"，字段：running/device_name/device_explain/
  started_at/last_heartbeat。
- `HearingTopic` 定义在 `src/framework/topics/hearing.py`，
  topic_name="hearing"，字段：utterance_id/kind/source/text/speaker_id 等。
  发布源是 `listener/recognize/pipeline.py` 的 `_emit`/`_finalize`/`_abort`
  （2026-07-21 加 `session.topics.pub(topic)`），与 mindflow `HearingSignal`
  双发。
- orb.js 侧零改动：`data-mood` 变了自动插值过渡（orb.js line ~187）。
- 测试：`tests/test_home_layout.py::test_orb_mood_writable_via_bus_event`
  （真实 HomeLayout state 直接 apply_event，不用鸭子伪 state）+
  既有 `test_orb_mood_hidden_from_ai` 守 AI 隐身。
- **已知边界**：字段事件只应用于当前 layout；speaking/listening 期间切走 home，
  状态变更事件会被丢弃，切回后心核可能滞留直到下次 topic 变更。home 是默认
  常驻 layout，实机碰到再治。
- **speaking 视觉调优（orb.js VER 21→22，待实机复验）**。2026-07-16 实机
  验证接线走通，但用户反馈：颜色诡异、律动怪、两态切换有抽搐感。诊断与修法：
  - **抽搐感是真 bug**：呼吸相位原来是 `t * 2π / cur.breath`——绝对时间 ×
    正在插值的角速度，t 数百秒时 breath 每帧微变被放大成相位乱跳几弧度，
    切换期球径高频乱抖。彗星同理（`t * cur.ring * 4`）。改为相位累加器
    （`bphase += dt * ...`），速度渐变相位连续。此模式为通则：**任何随
    mood 插值的角速度都不许乘绝对时间**。
  - 颜色：b 由荧光玫红 [238,80,140] 降为哑光玫瑰 [186,92,118]，a/c 调柔
    （琥珀 [255,196,130] / 暖白 [255,238,200]）——热粉与橙的撞色是"诡异"主源。
  - 律动：energy 0.92→0.68、wobble 0.55→0.38、breath 2.4→3.0s，收敛狂躁感。
- 后续 thinking 若要接，前置条件是先有干净的通用 Topic（可能来自 ghost 侧真实
  的思考信号），属于另一个 feature 的事。
- listening 接线落地（2026-07-21）：listener pipeline 加 `topics.pub(HearingTopic)`
  → reflex 侧 `_hearing_window` 订阅 → `_eval_mood()` 双路统一 eval。
  listener 59 passed + hearing 80 passed。