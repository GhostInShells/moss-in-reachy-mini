---
title: Dual Ghost Debate
status: in-progress
priority: P2
created: 2026-06-23
updated: 2026-07-19
depends:
- dual-ghost-live-show
description: 铁头 x 清寒辩论台。复用 Dual Ghost Live Show 的 chatroom P2P 基础设施，
  铁头挂载 jetarm 机械臂（正方），清寒挂载 xgo 机械狗（反方）。
  消息聚合在接收端 Nucleus 完成——head/body/flush 协议，chatroom 保持无状态。
  v1 已完成（head/body/flush + aff/neg mode）；下一阶段：xgo/jetarm 配合语义动作联调。
---

# Dual Ghost Debate

## Motivation

Dual Ghost Live Show 证明了双 ghost 通过 chatroom P2P 对等通信的可行性。在恋爱秀的基础上，用同一套基础设施做一个新主题：辩论。

核心变化：
- 铁头：去掉直播弹幕/军师团，加 jetarm 机械臂作为肢体辅助
- 清寒：去掉好感度系统，加 xgo 机械狗作为分析标点
- 交互逻辑不变：chatroom P2P，轮流发言，身体表达驱动

## Design Index

- 新增 mode：`aff`（铁头正方）、`neg`（清寒反方）
- 通信：复用 chatroom/chatroom app（Zenoh P2P），改为 head/body/flush 协议
- 硬件：jetarm/xgo 通过 ZMQChannelProxy 连接
- Ghost：tietou / qinghan 不改动，soul.md 保持不变
- **消息聚合**：接收端 ChatroomAggregationNucleus——head 取消 timer，body 缓冲+启 timer，flush 合并推送，1.5s timer 安全网

## Key Decisions

### 1. 两个独立 mode，不是改 admirer/beloved

辩论的行为层和恋爱秀完全不同（辩论规则 vs 追求规则，机械臂/机械狗 vs 弹幕/好感度）。新建 `aff` 和 `neg` 两个 mode，与 admirer/beloved 平级。

### 2. 接收端 Nucleus 聚合，head/body/flush 协议

**探索路径**：

1. 第一版：chatroom 输出端 buffer + flush。效果达到但拓扑错乱——通用 channel 变成必须调 flush 的特殊聊天室。

2. 第二版：`<gather>` 并行执行。on_result 丢弃子任务结果导致 MOMENT 显示消失。**放弃**。

3. 第三版：chatroom 原始版本（send = 调即发），每轮一个 send，50 字。

4. 第四版（探索）：接收端 nucleus 静默窗口合并。TTS 时长 3-4s 远超静默窗口，沉默检测不可靠。**放弃**。

5. **最终方案**：head/body/flush 协议 + 接收端 Nucleus 聚合。
   - chatroom.send：先发 head（毫秒级，通知 nucleus "有消息来了"），再 TTS 播报，最后发 body
   - chatroom.flush：发 flush 标记
   - 接收端 ChatroomAggregationNucleus：head 取消旧 timer，body 缓冲 + 启 1.5s timer，flush 合并推送
   - 1.5s timer 是安全网（LLM 忘写 flush），正常运行时 head 在 body 间立刻到达，timer 从不误触发

**核心洞察**：head 包解决静默窗口的核心矛盾——TTS 间隔 3-4s 但 head 间间隔 <100ms，timer 检测的是 "下一个 head 有没有来" 而不是 "当前 TTS 有没有播完"。

### 3. 动作-语音自然交替

CTML 不同 channel 的命令并行调度。emotion、jetarm/xgo 发硬件指令毫秒级返回，send 播 TTS 期间后续 emotion/jetarm 可以立刻发出。LLM 输出 `emotion → xgo → send → emotion → xgo → send → ...` 自然实现边说边动，不需要 gather 原语。

### 4. 回复长度压到 50 字

辩论节奏要快。每轮一个论点/拆解，一句话扔出去就交棒。80 字太长，50 字刚好。

### 5. xgo 动作映射到辩论情境

不再用占位符 `<xgo:动作/>`，列出 8 个具体动作对应 8 种辩论情境：

| 情境 | xgo 动作 |
|------|----------|
| 发现漏洞、蓄力反击 | squat（蹲起，4s） |
| 反撃到位、挑衅出招 | wave_hand（招手，7s） |
| 不屑、论据太弱 | get_down（趴下，3s） |
| 老调重弹、蔑视 | pee（撒尿，7s） |
| 承认对方好观点 | handshake（握手，10s） |
| 无感、懒得拆 | turn_around（转圈，5s） |
| 不太对劲、犹豫 | swing（摇摆，6s） |
| 放松蔑视、等你继续 | stretch（伸懒腰，10s） |

pee 不再禁止——辩论场景中撒尿表达蔑视是合理肢体语言。

## Implementation Notes

### 新建文件

| # | 文件 | 说明 |
|---|------|------|
| 1 | `modes/aff/__init__.py` | 空 package |
| 2 | `modes/aff/channels.py` | reachy_mini + jetarm ZMQ |
| 3 | `modes/aff/MODE.md` | 铁头辩论行为层 |
| 4 | `modes/aff/nuclei.py` | 注册 ChatroomAggregationNucleusMeta |
| 5 | `modes/neg/__init__.py` | 空 package |
| 6 | `modes/neg/channels.py` | reachy_mini + xgo ZMQ |
| 7 | `modes/neg/MODE.md` | 清寒辩论行为层 |
| 8 | `modes/neg/nuclei.py` | 注册 ChatroomAggregationNucleusMeta |
| 9 | `src/framework/chatroom_nucleus.py` | ChatroomSignal + ChatroomAggregationNucleus + Meta（无 MOSS 依赖，chatroom subprocess 可直接 import） |

### ChatroomAggregationNucleus 设计（已实现）

实现：`src/framework/chatroom_nucleus.py`

```
发送方 chatroom.send:
  Zenoh({type:"head", sender:"neg"})      # 0ms，通知 nucleus 有消息来了
  TTS 播报 3-4s（阻塞）
  Zenoh({type:"body", sender:"neg", text:"第一段"})  # ~3500ms

发送方 chatroom.flush:
  Zenoh({type:"flush", sender:"neg"})     # 标记完成

接收方 nucleus:
  head 到   → cancel timer for sender
  body 到   → buffer.append(text), start 1.5s timer
  下一个 head 到 (<100ms) → cancel timer  (timer 从不误触发)
  ...
  flush 到  → merge buffer, push impulse
  timer 超时 → 同上（安全网，LLM 忘写 flush 时触发）
```

head/body 之间的间隙是 TTS 时长（3-4s），但 head→body 间隙只有 CTML dispatch 延迟（<100ms）。
1.5s timer 检测的是"下一个 head 有没有来"，不是"TTS 有没有播完"。

### 共享基础设施

- chatroom/chatroom app（Zenoh P2P 通信）— head/body/flush 协议，保持无状态，不缓冲
- reachy_mini_chan（躯体控制）— 不改动
- tietou/qinghan ghost（soul.md 基础人格）— 不改动
- MOSS.manifests.channels（全局 channel 树）— 不改动

### 向后兼容

chatroom body 消息到达后，`on_remote_message` 在 Zenoh subscriber 层过滤自己发出的消息（`msg_sender == sender_name → return`），不进入 nucleus 层。

admirer/beloved 不受影响——它们没有 `ChatroomAggregationNucleus`，`ChatroomSignal` 被忽略。

### 启动方式

```bash
uv run moss-run-ghost tietou --mode aff
uv run moss-run-ghost qinghan --mode neg
```

## Rejected Alternatives

- **接收端 nucleus 纯静默窗口聚合** — TTS 时长 3-4s 远超静默窗口，timer 在 TTS 间隙误触发。head/body 协议解决此问题
- **chatroom 输出端 buffer + flush** — 聚合逻辑污染通用 channel，拓扑错乱
- **`<gather>` 并行执行** — 子任务结果被丢弃导致 MOMENT 显示消失
- **mode 级 channels.py 加 buffer_send/buffer_flush** — 冗余，TTS 逻辑重复 chatroom.send
- **修改 admirer/beloved 支持辩论** — 绑死两个主题，不能同时运行恋爱秀和辩论
- **创建 ghost 映射目录** — mode 在命令行指定，映射目录多余
- **禁止 pee 动作** — 辩论中撒尿表达蔑视是合理的肢体语言，不应禁止

## Next Phase: xgo/jetarm 语义动作配合

v1 已验收通过。后续优化方向：

- **xgo（清寒/反方）**：8 个动作映射已定义，需验证 LLM 在辩论上下文中选择动作的准确性，调优情境-动作对应关系
- **jetarm（铁头/正方）**：机械臂动作语义映射待定义，与 xgo 动作形成辩论肢体语言对位
- **双方配合**：jetarm 和 xgo 动作在辩论节奏中的协调——动作不应互相打断，需在 send→TTS→动作的时序中自然穿插
