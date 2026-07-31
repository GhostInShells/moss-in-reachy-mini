---
created: 2026-07-16
depends: []
description: home layout 心核 orb_mood 接通用 Topic：speaking 接 audio/runtime speaker 快照，listening
  接 hearing(HearingTopic kind=started/final/aborted)，thinking/executing 暂无干净信号源，明确延后。
milestone: null
priority: P1
status: in-progress
status_note: listening 首包延迟修复(07-31):listener 能量 onset(RMS 过阈+60ms 防抖,仅 deliberate)提前发
  started,不等首个带字 ASR partial——全契约提前(含让位/头部姿态);误报走 no_text 快速 abort;参数 onset_rms_threshold/onset_min_ms
  进 listener.yml。65 tests passed(含修复 _FakeGate.state 既有测试债)
title: Orb Mood Wiring
updated: '2026-07-31'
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
- **listening 首包延迟修复（2026-07-31）**：此前 `started` 在首个**带字 ASR
  partial** 时才发（空 partial 被两后端刻意吞掉 + volcengine 懒建连 + funasr
  0.48s 解码周期），开口到心核变色体感 ~0.5-1.5s，让位（barge-in）同步被拖慢。
  修法兑现 HearingTopic 契约原设计（hearing.py 明文"started=物理开口事件，
  与首 partial 可分离，首版实现仍可在首 partial 时发"）：listener pipeline
  在 PCM 读入处做**能量 onset**——归一化 RMS 连续过阈 ≥60ms（防抖）即提前
  `_emit` started，不等 ASR。三个已定取舍：①**全契约提前**（topic+signal
  双发一致，让位/头部姿态随之提前，不给同一事件造两条时间线）；②**仅
  deliberate 生效**（gate 开才检测；ambient 管线 `force_nondeliberate`
  天然不触发，维持首 partial 行为，避免开放麦噪声闪烁）；③**AEC 残余回声
  不设防**（默认无回声部署）。误报兜底：ASR 整轮无字且无累积文本时立即
  `abort(no_text)`，误亮/误让位窗口从 silence_timeout(5s) 压到一个 ASR
  轮次（~1-3s）；started→恰一终态的契约不变量由此守住（头部姿态回收、
  orb 回 idle 都靠 aborted）。参数 `onset_rms_threshold`（0.01，0=关闭
  回退旧行为）/ `onset_min_ms`（60）进 `listener.yml`（ConfigStore）。
  将来 always_open/free_talk 若实测出现残余回声自打断，升级路径是给
  HearingTopic 加来源标记（onset/asr-confirmed）让 HearingNucleus 侧
  决策降级——现在不预付。
- orb.js 侧大幅增强（VER 29）：心核收扩、全屏背景、轨道环、chip 图标、粒子流动全部
  随 bias 联动，细节见上节"VER 29 视觉调优"。
- 测试：`tests/test_home_layout.py::test_orb_mood_writable_via_bus_event`
  （真实 HomeLayout state 直接 apply_event，不用鸭子伪 state）+
  既有 `test_orb_mood_hidden_from_ai` 守 AI 隐身。
- **已知边界**：字段事件只应用于当前 layout；speaking/listening 期间切走 home，
  状态变更事件会被丢弃，切回后心核可能滞留直到下次 topic 变更。home 是默认
  常驻 layout，实机碰到再治。
- orb.js VER 29 视觉调优（2026-07-21）。原接线（VER 21）实机验证走通但用户反馈颜色诡异、
  律动狂躁、两态切换抽搐。经多轮迭代到 VER 29 落地：
  - **_eval_mood 防闪烁**：HearingTopic window max_size=5，长句 partial 事件会挤出
    started。_eval_mood 加 `kind in ("started", "partial") → listening`，修复 listening
    一闪即灭的 bug。
  - **bias 收扩系统**：MOODS 新增 `bias` 字段——0=对称呼吸，负值=内收(listening)，正值=
    外扩(speaking)。bias 经 lerp(k=0.035)平滑过渡。公式 `breath = (raw*0.2 + bias*2.0)*0.10`。
    listening bias=-0.9 → 呼吸范围 -21%~-16%（持续强力内收），speaking bias=+0.7 →
    +12%~+16%（持续外扩）。
  - **全屏背景联动**：`moodBg = |bias|`，整屏铺 cur.b 底色(alpha 最高 0.072)+辉光星云
    增强，mood 越强背景色越浓。
  - **轨道环 + chip 图标联动**：`ringScale = max(0.6, 1+bias*0.30)`，canvas 轨道线
    和 DOM chip 图标同步收扩。listening 内收 ~27%，speaking 外扩 ~21%。
  - **粒子持续流动**：每个 dust 粒子有 `drift` 累积量，`d.drift += bias*(0.15+|sp|*1.8)*dt`。
    listening 粒子源源不断向内吸，漂到 eff<0.25 重生到外围；speaking 粒子向外抛，漂到
    eff>4.2 重生到内圈。靠近中心时粒子自动缩小融入心核。粒子数随 mood 动态增减。
  - **listening 色相**：高饱和亮青绿 a=[80,245,210]/b=[25,160,145]/c=[200,255,245]，
    与 idle 暗蓝紫[138,152,255]和 speaking 暖琥珀[255,196,130]均拉开明确距离。
  - **listening 参数**：breath 2.5s(快节奏内收)、energy 0.60、wobble 0.45、dust 54、
    ring 0.16、bias -0.9。
  - **speaking 参数**：breath 2.8s、energy 0.72、wobble 0.42、dust 54、bias +0.7。
  - **相位累加器**（VER 22 已修）：`bphase += dt*6.283/cur.breath`，杜绝"绝对时间×
    角速度"导致的抽搐。此模式为通则：任何随 mood 插值的角速度都不许乘绝对时间。
- 后续 thinking 若要接，前置条件是先有干净的通用 Topic（可能来自 ghost 侧真实
  的思考信号），属于另一个 feature 的事。
- listening 接线落地（2026-07-21）：listener pipeline 加 `topics.pub(HearingTopic)`
  → reflex 侧 `_hearing_window` 订阅 → `_eval_mood()` 双路统一 eval。
  listener 59 passed + hearing 80 passed。