---
title: Live Signal Nucleus
status: draft
priority: P1
created: 2026-05-29
updated: 2026-05-29
depends:
- live-platform-switch
description: 为直播场景设计专用 signal type 和对应 nucleus，替代当前 douyin live app 内部的手动聚合循环。
---

# Live Signal Nucleus

## Motivation

当前抖音直播 app 在 `main.py` 里手动维护一个 10s 聚合循环，把 `EventBuffer` 里的未处理事件拼成一条 `input` signal 发给 ghost。这套逻辑和 `InputSignalNucleus` 的聚合能力重叠：

- `InputSignalNucleus` 每次收到新 signal 就重建 Impulse，合并所有 pending signals 的 messages，0.5s suppress 防抖。
- 直播 app 的 10s 循环只是在 nucleus 外又加了一层手动批处理，造成最多 10s 的额外延迟，且有 80 条/轮的上限。

更合理的设计：直播 app 每条事件直接发一条 signal，由专用 nucleus 负责聚合、去重、分优先级。专用 nucleus 比通用 `InputSignalNucleus` 更了解直播事件的语义（礼物 vs 弹幕 vs 进入），可以做更精细的 suppress 和 prompt 选择。

## Design Index

- 现有 nucleus 实现参考：`.venv/lib/python3.10/site-packages/ghoshell_moss/core/mindflow/input_signal_nucleus.py`
- 直播事件类型：`src/framework/apps/live/douyin_live.py` — `DouyinLiveEventType`
- 使用方：`.moss_ws/apps/live/douyin/main.py`

## Key Decisions

### 1. 新增 `live` signal name

当前所有直播事件复用通用 `input` signal name。新增专用 `live` signal name，让直播 nucleus 只处理直播来源的 signal，避免和语音输入等其他 input 混用同一个 nucleus。

### 2. `LiveSignalNucleus` 的核心行为

- 监听 `live` signal
- 礼物类事件（`super_gift`、`medium_gift`）：suppress_seconds 设为 0，立即触发，priority 提升
- 普通弹幕/进入/点赞：suppress_seconds 设为 `snapshot_interval`（默认 10s），攒够一批再触发
- Impulse 的 `reaction_instruction` 根据 batch 内容动态选择：纯礼物用 `gift_prompt`，混合用 `idle_task_prompt`
- buffer_size 按条数而非字节，建议 100+（比当前 80 条上限宽松）

### 3. Prompt 不随 signal 携带，由 nucleus 统一注入

当前每条聚合 signal 都会把完整的 `idle_task_prompt`（几百字）拼在事件列表前面，导致每轮发给 ghost 的 Impulse 都重复携带相同的指令文本。这既浪费 token，也让 ghost 的 context 里充满重复 prompt。

正确做法：`idle_task_prompt` / `gift_prompt` 作为 `reaction_instruction` 挂在 **Impulse** 上，而不是嵌入 signal 的 message body。`InputSignalNucleus` 已有 `default_prompt` 参数，`_rebuild_impulse` 里用 `latest.prompt or self._default_prompt` 作为 `reaction_instruction`。

在 `LiveSignalNucleus` 里，按 batch 内容动态选 prompt：
- batch 内有礼物事件 → `reaction_instruction = gift_prompt`
- 纯弹幕/互动 → `reaction_instruction = idle_task_prompt`
- 每条 signal 的 message 只携带事件的自然语言描述，不带 prompt

**Why:** Prompt 是对 ghost 行为的静态指令，不是"事件内容"，不应进入对话历史。把 prompt 放 Impulse 的 `reaction_instruction` 字段，ghost 每次处理时能读到最新的 prompt，但它不会被追加进 context messages。

### 4. app 侧简化

`main.py` 删掉聚合循环，改为每条事件直接 `add_signal("live", ...)`，nucleus 负责聚合和 suppress。礼物回调不再需要 priority=99 的特殊路径，改由 nucleus 的礼物优先级策略处理。

## Implementation Notes

- `InputSignalNucleus` 是纯 Python，无外部依赖，可以直接在 `src/framework/` 下实现 `LiveSignalNucleus` 继承或组合它
- suppress 逻辑需要区分"礼物到来立即触发"和"普通事件等一批"，可以在 `_process_signal` 里按 description 判断事件类型
- 需要确认 `matrix.session.add_signal` 的 API（区分 `add_input_signal` 和原始 `add_signal`）
