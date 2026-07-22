---
created: 2026-07-22
depends: []
description: 解决两个交互痛点：ASR 断句不合理（人说一半就提交）+ 连续打断 ghost 认知漂移（两句独立理解失联）。
milestone: null
priority: P0
status: in-progress
status_note: SP1 done(ASR VAD参数止血,零wheel侵入); SP2 done(main.py切S1,pipeline适配待修); SP3/SP4
  pending
title: 语音断句优化 + 连续打断上下文合并
updated: '2026-07-22'
---

# 语音断句优化 + 连续打断上下文合并

## Motivation

当前 listener→ghost 链路存在两个交互痛点：

**痛点一：断句不合理。** 用户正常说话中途被截断提交，ghost 对着半句话做回应。
根因两层叠加：(a) 火山 ASR 服务端 VAD `end_window_size=500ms` 太激进，
`force_to_speech_time=1000ms` 硬编码导致连续说 1 秒就被强切；
(b) S0 `SilenceThresholdPolicy.on_segment()` 对每个 ASR segment 立即放行
（注释称"ASR 后端已做 VAD 分段=完整句子"的假设不成立）。

**痛点二：连续打断认知漂移。** 用户说"帮我查天气"→ 打断 → 说"算了查股票"，
ghost 把两句当成独立的对话意图分别理解，丢失了"用户改口/补充了"的连贯语义。
目前 Lynn 已经将打断轮落盘（memento `threads=("failed",)`），
`model_history()` 也能重建历史。问题在于呈现方式：
两个 user 回合中间夹着半截 ghost 回复，模型把它们当成两次独立对话。

## Design Index

- 设计讨论：本文件即为完整设计文档，无独立 `design/` 文件
- 讨论上下文：本次会话中与用户的对话（2026-07-22）

## Key Decisions

### 决策 1：断句优化采用 ASR 参数止血 + S1 TurnPolicy 双管齐下

**选型**：A 方案（S1 AdaptiveThresholdPolicy）+ B 方案（火山 VAD 参数调优）组合。

**ASR 参数侧**（快速止血）：
- `end_window_size`：500ms → 800~1200ms（静音判停阈值，改 yml 配置）
- `force_to_speech_time`：硬编码 1000ms → 暴露为 `VolcengineASRConfig` 配置字段
  （当前在 `protocol.py:99` 写死，连续说话超 1 秒就被强切）

**TurnPolicy 侧**（架构正确解）：
- S1 `AdaptiveThresholdPolicy.on_segment()` 已经返回 `complete=False`（hold 住 segment）
- 但 pipeline 主循环的静音检测路径需要适配：S0 立即放行→立即读新 chunk→静音无法累积
- S1 在 `on_segment` 返回 `complete=False` 后，需要 pipeline 继续读音频、
  周期性调 `on_silence()`，让 S1 的语义判停（标点→300ms / 无标点→1500ms + LLM 检查）生效
- `silence_timeout`（默认 5s）作为防丢失兜底

**被拒绝的方案**：
- C 方案（post-segment merge window 1-2s）：用户体感不好，不同场景窗口判定有差异，不准确
- 纯 S1 不做 ASR 参数调优：VAD 从源头切太碎，S1 拼接再多 segment 也挽救不了语义断裂

### 决策 2：上下文合并用尾包→首包静音间隔，不用墙钟窗口

**选型**：测量上一句尾包（`HearingTopic.kind="final"` 的 `ts`）到
本句首包（`HearingTopic.kind="started"` 的 `ts_start`）之间的**真实静音间隔**。

**理由**：墙钟窗口（如"5 秒内"）太粗糙。一句话说 15 秒，墙钟窗口早已失效。
尾包→首包间隔衡量的是"用户说完上一句后停了多久才开口"，与第二句本身的时长无关，
是更准确的话轮连续性信号。

**阈值建议**：2~3 秒。人与人对话的接话间隔通常在 0.5-2 秒，
超过 3 秒的停顿通常意味着话题切换。最终值为可配参数。

**数据通道**：gap 在 `HearingNucleus` 计算（hearing 域事实），
经 `ArbitrationPort` → `ArbitrationAdapter` → `Impulse` → `Moment.percepts`
单向流动到 `LynnGhost`。不引入反向依赖，不跨层耦合。

### 决策 3：合并逻辑在 LynnGhost.articulate() 中实现，纯 ghost 层

**选型**：Lynn 在 `articulate()` 中从 `Moment.percepts` 解析 gap，
检查 memento 中上一轮是否为 failed turn，
若是且 gap < 阈值，则在当前 `request.parts` 最前面注入上下文注记。

**格式**（注入到 request，不放入 history）：
```
[用户刚才被打断的话：「帮我查天气」。请将两句话合并理解。]
```

**被拒绝的方案**：
- Nucleus/adapter 层直接合并文本：改变了语义边界，nucleus 不应做 NL 层面的拼接决策
- 放入 model_history：历史中夹着半截 ghost 回复，干扰模型理解
- 纯时间窗口（不做尾包→首包）：第二句时长不相关，窗钟窗口不准确

### 决策 4：gap 元数据经 percepts 传递，Lynn 消费后剥离

**选型**：gap 作为 `Message(tag="_utt_gap")` 随 impulse messages 流入
`Moment.percepts["hearing_nucleus"]`。Lynn 在 `articulate()` 中解析后
从 `request.parts` 剥离，不送入 LLM。

**理由**：gap 是 hearing 域数据，经现有 percepts 通道流动最自然。
Lynn 剥离后模型不可见，不污染 prompt。

**被拒绝的方案**：
- 用 `impulse.hint`：hint 语义是"模型处理指令"，且 moment.hint 被覆盖写
- Zenoh 订阅：Lynn 需要额外管理 Zenoh 订阅生命周期，增加复杂度
- Adapter 直接存储供 Lynn 查询：引入反向依赖

### 决策 5：force_to_speech_time 从硬编码提升为配置字段

**现状**：`protocol.py:99` 协议层写死 `"force_to_speech_time": 1000`，不可配。
**修改**：将此值提升为 `VolcengineASRConfig` 的配置字段（如 `max_speech_ms: int = 3000`），
经 `create_init_request` 传入服务端。

---

## 数据流拓扑

```
┌─ LISTENER PROCESS ─────────────────────────────────────────────┐
│                                                                 │
│  PCM ──→ ASR(VAD end_window_size / force_to_speech_time)       │
│              │                                                  │
│              ├─ segment 1: "我觉得这个东西"                     │
│              │   → S1.on_segment() → complete=False (hold)      │
│              │                                                  │
│              ├─ segment 2: "不太对"                             │
│              │   → S1.on_segment() → complete=False (hold)      │
│              │                                                  │
│              └─ silence → S1.on_silence(1.2s)                  │
│                    → 标点检测/LLM判完整 → complete=True         │
│                    → text="我觉得这个东西不太对"                │
│                                                                 │
│  _finalize()                                                    │
│    → HearingTopic(kind="final", text="...", ts=103.5)          │
│    → HearingTopic(kind="started", ts_start=100.2)  [上轮首包]  │
│                                                                 │
└──────────────────────┬──────────────────────────────────────────┘
                       │  HearingSignal
┌─ GHOST PROCESS ──────┴──────────────────────────────────────────┐
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ HearingNucleus                                           │   │
│  │                                                          │   │
│  │ _last_final_ts = 0.0          ← [新增] 追踪上一句尾包    │   │
│  │ _inter_utterance_gap = 0.0    ← [新增] 尾包→首包间隔     │   │
│  │                                                          │   │
│  │ _on_started(topic):                                      │   │
│  │   gap = topic.ts_start - self._last_final_ts             │   │
│  │   self._inter_utterance_gap = gap                        │   │
│  │   # gap = 上一句 final.ts → 本句 started.ts_start        │   │
│  │                                                          │   │
│  │ _on_final(topic):                                        │   │
│  │   self._last_final_ts = topic.ts                         │   │
│  │   adapter.user_turn_closed(                              │   │
│  │     ..., gap=self._inter_utterance_gap)                  │   │
│  │                                                          │   │
│  └──────────────────────┬──────────────────────────────────┘   │
│                         │                                      │
│  ┌──────────────────────┴──────────────────────────────────┐   │
│  │ ArbitrationAdapter                                      │   │
│  │                                                         │   │
│  │ user_turn_closed(..., gap=0.0):                         │   │
│  │   messages = []                                         │   │
│  │   if gap > 0:                                           │   │
│  │     messages.append(                                    │   │
│  │       Message("_utt_gap").with_content(str(gap)))       │   │
│  │   messages.append(                                      │   │
│  │     Message("speech").with_content(utterance.text))     │   │
│  │   → Impulse(messages=messages)                          │   │
│  │                                                         │   │
│  └──────────────────────┬──────────────────────────────────┘   │
│                         │                                      │
│  ┌──────────────────────┴──────────────────────────────────┐   │
│  │ Mindflow/Attention → Moment                             │   │
│  │                                                         │   │
│  │ percepts["hearing_nucleus"] = [                         │   │
│  │   Message("_utt_gap", "1.8"),                           │   │
│  │   Message("speech", "算了查股票"),                       │   │
│  │ ]                                                       │   │
│  └──────────────────────┬──────────────────────────────────┘   │
│                         │                                      │
│  ┌──────────────────────┴──────────────────────────────────┐   │
│  │ LynnGhost.articulate(articulator)                       │   │
│  │                                                         │   │
│  │ ① 从 moment.percepts 解析 gap                           │   │
│  │    gap = _extract_gap(moment)  # 读取 Message("_utt_gap")│   │
│  │                                                         │   │
│  │ ② 剥离 _utt_gap 消息（不送 LLM）                         │   │
│  │                                                         │   │
│  │ ③ gap < 阈值 (如 3s) AND 上一轮是 failed turn?          │   │
│  │    │                                                    │   │
│  │    ├─ YES: 从 memento/memory 取上一句用户原文            │   │
│  │    │   注入合并注记到 request.parts 最前面               │   │
│  │    │   "[用户刚才被打断的话：「帮我查天气」。             │   │
│  │    │     请将两句话合并理解。]"                          │   │
│  │    │                                                    │   │
│  │    └─ NO: 正常流程，不注入                               │   │
│  │                                                         │   │
│  │ ④ LLM 推理（看到合并注记 + 当前输入）                    │   │
│  │                                                         │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 依赖关系检查

```
HearingTopic (domain contract, 已有 ts/ts_start)
  ↓  [已有依赖]
HearingNucleus (计算 gap, hearing 域事实)
  ↓  [已有依赖, gap 为可选参数 float=0.0]
ArbitrationPort.user_turn_closed(..., gap)
  ↓  [已有依赖]
ArbitrationAdapter (gap → Impulse message)
  ↓  [已有依赖, mindflow 框架]
Moment.percepts
  ↓  [已有依赖]
LynnGhost.articulate() (读 gap, 决定合并)
```

所有依赖单向、自顶向下。无新增跨层耦合，无环。

---

## 子问题分解

### SP1: Volcengine ASR VAD 参数止血

**文件**：
- `.venv/.../ghoshell_moss/host/speech/volcengine_asr/config.py` — 新增 `max_speech_ms` 字段
- `.venv/.../ghoshell_moss/host/speech/volcengine_asr/protocol.py` — `force_to_speech_time` 改为从 config 读取
- `.moss_ws/apps/sensors/listener/configs/volcengine_asr.yml` — 调大 `end_window_size`，设 `max_speech_ms`

**注意**：ghoshell_moss 是安装包（`.venv` 内），修改需要确认是否为可编辑安装，
否则需要改上游或通过 config 继承覆盖。

**实现（2026-07-22）**：ghoshell_moss 是非可编辑安装，所有变更收拢到 listener app 侧。
`ContextualVolcengineASRConfig`（VolcengineASRConfig 子类）新增 `max_speech_ms: int = 3000`，
app 自己的 `create_init_request` 从 `config.max_speech_ms` 读取。yml 同步更新。
零 wheel 文件变更。

### SP2: TurnPolicy S1 激活 + pipeline 静音检测适配

**文件**：
- `.moss_ws/apps/sensors/listener/recognize/turn_policy.py` — 可能需要微调 S1 阈值参数
- `.moss_ws/apps/sensors/listener/recognize/pipeline.py` — 修复 S1 hold 期间的静音检测路径
- `.moss_ws/apps/sensors/listener/main.py` — 切换 TurnPolicy 实例化为 S1

**关键问题**：pipeline 主循环中 `on_segment` 返回 `complete=False` 后，
S1 hold 住 segment，pipeline 需要继续读 chunk → 给 ASR 建新 session 读后续音频。
当前循环在 `on_segment` 后不 `_reset()`，直接继续 while 循环读下一块 chunk。
需要验证 S1 的多 segment 拼接路径是否自洽：
- segment 1 返回 `complete=False` → 不 `_reset()`，`held_audio` 继续累积
- 继续 `_read_chunk()` → 读后续音频 → 给 ASR 新 session（`_iter_rest` 从 held_audio 续喂）
- segment 2 返回 `complete=False` → 又 hold
- 直到静音触发 `on_silence` → `complete=True`

当前 S0 的 `on_segment` 立即返回 `complete=True`，所以这条 hold 路径从未被测试过。

**实现（2026-07-22）**：main.py import + 实例化从 `SilenceThresholdPolicy` 切为
`AdaptiveThresholdPolicy()`（无 ollama，纯启发式：标点→300ms / 无标点→1500ms）。
pipeline 适配暂缓——当前 `on_silence` 只在 `>= silence_timeout(5s)` 时调用，
S1 的细粒度阈值实际被 5s 全局超时覆盖，多 segment 拼接正常但判停放行有延迟，
待后续迭代修复。

### SP3: Inter-utterance gap 数据通道

**文件**：
- `src/framework/mindflow/hearing_nucleus/nucleus.py` — `_last_final_ts` + gap 计算
- `src/framework/mindflow/hearing_nucleus/arbitration.py` — `user_turn_closed` 加 `gap` 参数
- `src/framework/mindflow/hearing_nucleus/arbitration_adapter.py` — 适配实现：gap → Impulse message
- `tests/hearing/` — 更新 port suite 测试

**改动量**：每文件 3~8 行。全部是现有依赖链上的增量。

### SP4: Lynn context merging 逻辑

**文件**：
- `.moss_ws/src/MOSS/ghosts/lynn.py` — `articulate()` 中注入合并逻辑

**实现细节**：
1. 新增方法 `_extract_utterance_gap(moment) -> float | None`
   - 遍历 `moment.percepts["hearing_nucleus"]`，找 `tag="_utt_gap"` 的消息
2. 新增方法 `_get_last_failed_user_text() -> str | None`
   - 查 memento 上一轮，若 threads 含 "failed" 则返回用户原文
   - 或从 `model_history()` 的最后一条 `ModelRequest` 中提取
3. 在 `articulate()` 中（`request = self.to_model_request(moment)` 之后）：
   - 解析 gap
   - 剥离 `_utt_gap` 消息
   - gap < 阈值且上一轮 failed → 注入合并注记到 `request.parts`

**merge_threshold_seconds**：可配参数，默认 3.0s。建议放在 `LynnMeta` 或环境变量。

---

## 已知陷阱

1. **ghoshell_moss 安装方式**：若 `.venv` 内的 ghoshell_moss 是非可编辑安装，
   修改 `config.py`/`protocol.py` 不会生效。需确认是否需要改为可编辑安装，
   或通过 listener app 侧的 `ContextualVolcengineASRConfig` 子类覆写。

2. **S1 hold 路径的 ASR session 生命周期**：S0 的 `on_segment` 立即 `complete=True`，
   pipeline 随即 `_reset()`，`held_audio` 清空。S1 hold 时 `held_audio` 持续累积，
   `_iter_rest` 从 `held_audio` 续喂新 ASR session。需验证 volcengine/funasr
   两端对"同一段音频被喂两次"的行为（`_iter_rest` 先 yield first chunk，
   然后继续读新 chunk 前已 yield 了 held_audio 的全部内容）。

3. **`_on_final` 是 async task 的竞态**：`_on_started` 同步执行，
   `_on_final` 经 `_schedule` 异步执行。如果两句间隔极短，
   `_on_final` task 可能在下一句 `_on_started` 之后才执行，
   此时 `_last_final_ts` 尚未更新。代码需处理 `_last_final_ts == 0.0` 的情况
   （gap=0.0，视为首句，不合并）。

4. **`_utt_gap` 消息剥离**：需在 `moment_to_request()` 返回后、
   LLM 调用前剥离。注意 `ModelRequest.parts` 是 `list[UserContent]`，
   `messages_to_parts()` 将 Message 转为 `TextPart` 后 tag 信息丢失。
   因此剥离应在 Message 层（`moment.percepts` → 过滤 → 重建 request）
   或在 Lynn 中 override `to_model_request`。

5. **memento failed turn 的查询接口**：需确认 `LynnMemory` 是否暴露
   "最近 N 个 turn 的 thread tag"查询。若没有，可能需要新增 memory 方法
   或通过 `model_history()` 的返回结构间接推断。