---
created: 2026-07-17
depends:
- m1-voice-track
description: 句中应和（backchannel）从"绕过仲裁直发 shell"的 BackchannelNucleus 迁入 FillerAudioNucleus，改为
  impulse 原生路径：借 SPEECH_STARTED attention 的同 id absorb 通道，以 complete + effort='none'
  + logos 的 bc impulse 在用户说话中出短应和，全程走 mindflow 仲裁。
milestone: M1
priority: P1
status: in-progress
status_note: 'A/B/C 落地: bc 走 impulse 原生路径并入 FillerAudioNucleus, BackchannelNucleus
  已删, 40 单测全绿; 待双进程真机验收'
title: Backchannel Impulse Native
updated: '2026-07-17'
---

# Backchannel Impulse Native

> Use `moss features set-status backchannel-impulse-native <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

现状（m1-voice-track T3 步骤 5 的 07-15 收窄恢复版）：句中应和由独立的
`src/framework/mindflow/backchannel_nucleus.py` 实现——一个**空壳 Nucleus**：
peek/pop/suppress/with_bus 全部空实现，`add_signal` 里直接
`shell.parse_text_to_tasks + push_task` 出声。它完全绕过 mindflow 仲裁，
不产 impulse。功能上真机验证过（14s 独白应和 2 次），但架构上是反模式：

1. **Impulse 是行动的唯一合法货币**。mindflow 的三环（Signal → Nucleus →
   Impulse → 仲裁 → Attention → frame → ghost → shell）里，Nucleus 的职责
   是把信号折算成 impulse 参与竞争；直接持 shell 出声等于器官绕过脊髓
   直接抽动肌肉——仲裁、优先级、打断、suppress 对它全部失效。
2. **不可仲裁 = 不可治理**：FATAL 停下热词压制一切时，backchannel 照样
   出声（shell 直发不经过 suppress）；未来任何"全局静默"类机制都管不到它。
3. **当时选直发 shell 的理由**（07-15 记录"走 impulse 不可行：logos 只有
   拿 attention 才出声，高优抢占会在 FINAL 竞态清 AudioNucleus buffer"）
   ——本 workstream 的读码结论是该判断**不完整**：存在一条不抢占、不清
   buffer 的 impulse 通路（同 id absorb，见 Key Decisions），当时未发现。

目标：删除 BackchannelNucleus，应和逻辑并入 FillerAudioNucleus
（本就以 `audio_nucleus` 之名覆盖 stock 核、持有全部语音信号分流逻辑），
bc 出声改走 impulse 原生路径。listener 侧（pacer、信号形状）零改动。

## Design Index

- 上游总纲：`../m1-voice-track/FEATURE.md`（T3 步骤 5 句中应和的
  撤销→收窄恢复史；F1 开口让位落地记录含 `AUDIO_BARGE_IN_STRENGTH=200`）
- 现实现（待删）：`src/framework/mindflow/backchannel_nucleus.py`
- 目标宿主：`src/framework/mindflow/filler_audio_nucleus.py`
- 先例（effort='none' + 非空 logos t0 通路）：
  `src/framework/mindflow/fast_command_nucleus.py`
- listener 侧 pacer 与信号发射（不改）：
  `.moss_ws/apps/sensors/listener/main.py` ~:890-921
- wheel 关键读码位置（.venv 内 ghoshell_moss，行号以 2026-07-17 安装版为准）：
  - `core/mindflow/base_attention.py` — :670 `wait_any_completed_impulse`
    （incomplete attention 的"空转锁"）；:729-732 同 id 无条件 absorb；
    :511-534 `_buffer_impulse`（只收 complete、`_buffered_impulse_ids`
    去重、更新 `_thinking_effort`、唤醒 frame loop）；:882-906 强度仲裁
    （同源 ×1.1、活跃 3s 保护窗）
  - `core/mindflow/base_mindflow.py` — :504-510 strength=0 yielded 短路
    （先于 absorb）；:524-528 absorb 判定；:472-478 `_pop_impulse`
  - `host/ghost_runtime.py` — :250-263 attention 消费链；:322-323
    `_run_articulator` 在任何 LLM 之前先发 `moment.command_logos`
  - `core/blueprint/mindflow.py` — :477-488 `update_moment`
    （`moment.command_logos += self.logos`）；`ImpulsePrimitive.command_only`
    （官方原语：logos + effort='none'）；字段文档（logos = "条件反射/
    口头禅"；complete = "首包抢占/尾包响应, from the same id"；
    strength=0 保留语义 = 绝不竞争）

## Key Decisions

- **bc 必须产 impulse、禁止直发 shell（硬约束，本 workstream 的起点）。**
  首版迁移方案曾保留 shell 直发只挪宿主，被否决——迁移的意义就是回归
  仲裁体系，换个文件绕过仲裁毫无价值。（2026-07-17，与用户确认）

- **核心机制 = 借 SPEECH_STARTED attention 的同 id absorb 通道。**
  这是本设计的全部支点，读码验证链：用户开口时 AudioNucleus 派
  SPEECH_STARTED **incomplete** impulse（interrupt=True，strength=200），
  创建的 attention 在 `wait_any_completed_impulse()`（base_attention.py:670）
  上空转——**零 frame，纯粹是一把占住仲裁位的锁**，直到某个**同 id 的
  complete impulse** 被 absorb 才产出第一帧。同 id absorb 是无条件的
  （base_attention.py:729-732，不比 priority/strength）。于是：bc impulse
  取 **id = 当前被扣住的 STARTED impulse 的 id**、complete=True、
  effort='none'、非空 logos → 被锁 absorb → `_buffer_impulse` 唤醒
  frame loop → ghost `_run_articulator` 在 t0 把 logos 发给 shell
  （ghost_runtime.py:322-323，无 LLM 参与）→ 短应和出声 → effort='none'
  frame 即结束。用户句子的 FINAL 尚未到达，AudioNucleus 主 buffer
  不受任何影响（bc 走侧槽，见 Implementation Notes）。
  三种到达场景全部良性：
  | 场景 | 仲裁判定 | 结果 |
  |------|---------|------|
  | STARTED attention 空转中（主场景） | absorb（同 id 无条件） | 唤醒锁、t0 出声、锁继续等 FINAL |
  | 无 attention（说话间隙） | initial | 同一段代码走初建分支，同样 t0 出声 |
  | 异态 attention 持有（如 FATAL 停下） | suppressed | nucleus 侧只清 bc 侧槽，不动主 buffer——应和被礼貌吞掉，正确 |

- **bc impulse 参数逐项理由**（"bc impulse" = 本设计新造的应和脉冲，
  由 FillerAudioNucleus 在收到 listener 的 backchannel 标记信号时构造）：
  - `id = 被扣住的 STARTED impulse id`：absorb 是穿过空转锁的唯一门，
    同 id 是开门条件；
  - `complete = True`：incomplete impulse 的 logos 永远不会被读——只有
    complete 才进 `_buffered_impulses`、才唤醒 frame loop；
  - `thinking_effort = 'none'`：不起 LLM，fast_command 已验先例；
  - `logos 非空`：wheel `BaseAction.wait_ready` 的 None 预取死锁
    （fast_command_nucleus.py 模块注释详述：空 logos → 队首 None EOF
    被当首 delta 预取 → feed 永等 → attention 卡死 → 整机变聋）；
  - `strength = 1`：absorb/initial 两路都不看 strength，它只在 bc 自己
    成为防守方时生效——1×1.1 的防守强度任何后来者都能抢占，晚到的 bc
    永远压不掉正经回答。**不能用 0**：strength=0 是协议保留语义
    "绝不竞争"，在 base_mindflow.py:504-510 **先于 absorb** 短路成
    yielded，bc 根本进不了门；
  - `interrupt = False`：应和绝不清场。
  - 构造用官方原语 `ImpulsePrimitive.command_only(impulse, logos)`
    （logos + effort='none' 一步到位），不手搓字段。

- **FINAL 吞没竞态的修法 = 双保险（strength=1 + FINAL 重 id）。**
  用户追问"complete 的 bc impulse 被 absorb 后，后面的 FINAL 怎么办"
  暴露真 bug：`_buffered_impulse_ids` 去重（base_attention.py:513-516）
  意味着**同一 id 在同一 attention 实例只被 absorb 一次**。若 bc frame
  （~1s TTS 窗口）存活期间 FINAL（同 utterance id）到达：FINAL 挑战 bc
  attention 判 absorbed → 去重丢弃 → **整句用户话静默丢失**。修法两件：
  ① bc impulse strength=1（上条）——FINAL 挑战 bc attention 时
  110 > 1.1 直接 preempt，掐掉应和词（可接受：用户话都说完了）；
  ② **FINAL 重 id 守卫**：nucleus 记录 bc impulse 被 pop 时的 id
  （`_bc_used_id`），`_rebuild_impulse` 构造 complete impulse 时若 id
  撞上，改名 `{id}::final`（trace_id 保留原值）——绕开去重、走 preempt
  通道。无 bc 参与时 FINAL 保持原 id，既有链路零扰动。

- **诚实记录一处设计张力：同 id absorb 通道是"借用"。** 按
  `moss codex blueprint mindflow` 的原文，complete 语义是"同一刺激的
  首包抢占/尾包响应（from the same id）"——bc impulse 不是同一刺激的
  尾包，它把 id 当路由键用，才连带需要 FINAL 重 id 守卫。根因是框架
  缺一个"轻声说话不接管"的原语：ChallengeMode 的 silent/notify buffer
  路径全都丢弃 logos/hint，没有任何现成通道能"低权重出一声"。其余
  全部合规（logos 字段本就为"条件反射/口头禅"设计；sidecar nucleus
  是被认可的模式；不改 wheel 是项目铁律）。处置：迁移照做，借用点写
  注释标记 transitional，"whisper 原语"作为潜在上游 feature request
  记录，不在本仓实现。（2026-07-17，设计原则审计结论）

- **被否决的备选**：① timer 放 nucleus 侧产 incomplete impulse——否：
  只有 listener 知道用户是否仍在发声（能量/partial 流在它手里），且
  incomplete impulse 的 logos 永远不被读，出不了声；② 走高优抢占出声
  ——否：SPEECH_FINAL 竞态窗口内抢占会 suppress AudioNucleus 清 buffer，
  整句丢失（这正是 07-15 直发 shell 的动因，问题真实存在，只是结论
  错了——正解是 absorb 不是抢占）；③ 直发 shell 原样搬家——否，见首条。

## Implementation Notes

### 改动清单

**A. `src/framework/mindflow/filler_audio_nucleus.py`（唯一实质改动）**

- 移入 `BACKCHANNEL_WORDS`（14 词池）/ `BACKCHANNEL_EMOTIONS`
  （neutral/comfort/tender）与 `<say voice:dict="{'emotion': …}">` 渲染、
  `_pick_no_repeat` 复用现有 keyed 版本（bc 独立 key 防与垫话池串抽）。
- 新增三个状态字段：
  - `_held_incomplete_id`：incomplete impulse 被 pop（= STARTED attention
    创建）时记下 id，complete pop 时清空——bc 只在"锁存在"时借 id；
  - `_bc_impulse`：bc 侧槽（独立于主 buffer 的单槽 cache）；
  - `_bc_used_id`：bc impulse 被 pop 过的 id，FINAL 重 id 守卫用。
- `_process_signal` 现有 backchannel 挡板（收到即 return 丢弃）改为构造
  分支：无 `_held_incomplete_id` 或信号已 stale → 丢弃；否则
  `ImpulsePrimitive.command_only` 构造 bc impulse（参数见 Key Decisions）
  置入 `_bc_impulse` 并 notify。FINAL 信号到达时顺带清空未消费的
  `_bc_impulse`（句子结束，待发应和作废）。
- `peek()` → `self._bc_impulse or super().peek()`（bc 侧槽优先，
  防 3s beat loop 只见主 cache）。
- `pop_impulse()` bc 分支：只清侧槽 + 记 `_bc_used_id`——**不清主
  buffer、不进 cooldown**（这是与主通道 pop 语义的关键差异，清了
  buffer 就丢用户的话）。
- `suppress()` bc 分支：只清侧槽（异态 attention 压制应和时不伤主 buffer）。
- `_rebuild_impulse`：complete 且 id == `_bc_used_id` → id 改
  `{id}::final`，trace_id 保留。
- `clear()` 只清 `_bc_impulse` / `_bc_used_id`，**不清 `_held_incomplete_id`**
  ——实现时发现：BufferNucleus 每次 pop 后的 `_atomic_clear_buffer` 也走
  `clear()`，而 STARTED pop 正是 held id 的写入时机，在 clear 里清它等于
  写完即被抹掉。held id 生命周期完全由 pop_impulse 管理（complete pop 清）。
- bc pop 时 impulse 已 stale → **不记 `_bc_used_id`**——stale pop 走的是
  仲裁入口的 stale 短路，bc 从未被 absorb，FINAL 必须保持原 id 走正常
  absorb（重了 id 反而输给 STARTED attention 的强度仲裁，整句被 suppress）。
- fast_command 挡板原样保留在 bc 分支之前。

**B. 删除 + 注销**

- 删 `src/framework/mindflow/backchannel_nucleus.py`；
- `.moss_ws/src/MOSS/modes/home/nuclei.py` 与 `show_moshi/nuclei.py`
  移除 import 与 `backchannel_nucleus_factory` 注册（四核变三核）。

**C. 测试**

- `tests/mindflow/test_backchannel_nucleus.py` 重写为针对
  FillerAudioNucleus：停止热词子串守卫（词池任一条不含
  停下/别说了/闭嘴…，防 TTS 回声自触发）、bc impulse 形状
  （id/complete/effort/strength=1/interrupt=False/logos 渲染）、
  bc pop 不动主 buffer 不进 cooldown、FINAL 撞 `_bc_used_id` 重 id、
  无 bc 时 FINAL 保持原 id、无 held id 时丢弃、FINAL 到达清侧槽。
- 回归：`tests/mindflow/test_filler_audio_nucleus_barge_in.py`
  （F1 提强度 4 例不得破）。
- 真机验收（双进程集成）：开麦长说 10s+ → 应和出声且整句
  FINAL 完整进脑；应和瞬间说完话 → FINAL 不丢（重 id 通道）；
  喊停后 bc 静默（FATAL suppress 吞侧槽）。

**D. 不动的东西**

- listener（pacer 节奏、信号形状：id=`{utterance_id}-bc{n}`、
  Priority.WARNING、complete=True、短 stale、metadata backchannel="1"）；
- ghoshell_moss wheel 一行不改；
- fast_command_nucleus；
- `<say voice:dict>` 逐 batch 语气机制。

### 关键陷阱（读码换来的，别再踩）

1. **incomplete impulse 的 logos 是死字段**——只有 complete 进
   `_buffered_impulses`，任何"产 incomplete 让它出声"的思路都不通。
2. **strength=0 不是"最低优先级"而是"弃权"**——base_mindflow 在 absorb
   判定**之前**就把它短路成 yielded；想要"最弱但参赛"用 1。
3. **同 id 在同一 attention 只 absorb 一次**（`_buffered_impulse_ids`
   去重）——任何复用 id 的设计必须回答"下一个同 id 包怎么办"，
   本设计的答案是 FINAL 重 id 守卫。
4. **主 buffer 在 STARTED attention 创建时已被 pop 清空**——用户说话
   期间 AudioNucleus 主 buffer 是空的，不存在"beat loop 重发 STARTED
   再占锁"的路径；bc frame 结束后的无 attention 窗口一直持续到 FINAL，
   期间后续 bc cue 走 initial 分支，行为等价。
5. **空 logos + effort='none' = 整机变聋**（wheel wait_ready None 预取
   死锁，fast_command 真机踩过）——bc logos 永远非空，词池即保证。
6. **词池硬约束：不含停止热词子串**——TTS 回声漏回麦，应和自己命中
   "停下"就是无限自触发回环；守卫单测不可删。