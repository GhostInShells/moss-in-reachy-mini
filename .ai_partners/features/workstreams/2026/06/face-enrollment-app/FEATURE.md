---
created: 2026-06-01
depends:
- vision-optimization
description: 基于 MOSS 原生架构重新设计人脸录入流程，使其成为可独立复用的 App（Ghost + Mindflow + Channel 树），替换当前的
  EnrollingState 和 Vision.enroll()。
milestone: null
priority: P1
status: completed
status_note: 采用 FaceEnrollmentState 自主 TTS 引导方案，全流程无需 Ghost 介入，已完成并验证通过。
title: Face Enrollment App
updated: '2026-06-03'
---

# Face Enrollment

## Revival Guide

**一句话**：人脸录入已实现为 FaceEnrollmentState（ChannelState），由 start_face_enrollment 命令触发，系统全自动 TTS 语音引导完成，无需 Ghost 分步操作。

## Final Design (Diverged from Original Plan)

原计划是独立 App（Ghost + Mindflow + Channel 树），实际实现走了更轻量的 **ChannelState + 自主 asyncio task** 方案。

### 为什么不用独立 App

1. body/reachy_mini 已有 Perceiver、FaceRecognizer、FaceEnrollmentService，无需另起进程
2. 人脸录入是模式切换（录入中不能同时做其他事），天然适合 ChannelState
3. 独立 App 会引入额外的 Matrix 通讯开销和生命周期管理复杂度

### 最终架构

```
waken state
  ├── start_face_enrollment(name) 命令（root channel）
  │     → set_name → switch_state("face_enrollment")
  │
face_enrollment state（BaseReachyState）
  ├── on_startup: 初始化 TTS + 启动 asyncio task
  ├── on_idle: 120s 超时保护
  ├── _do_enrollment task（自主运行，不经过 Ghost）:
  │     1. TTS: "好的，开始为{name}录入人脸"
  │     2. TTS: "请正面看着我" → capture_frame(front)
  │     3. TTS: "请把头稍微转向左边" → capture_frame(left)
  │     4. TTS: "请把头稍微转向右边" → capture_frame(right)
  │     5. TTS: "照片拍好了" → train()
  │     6. TTS: "让我看看能不能认出你" → verify()
  │     7. TTS + Ghost signal: "太好了，{name}，我记住你了！"
  │     → switch_state("waken")
  └── get_context_messages: 告知 Ghost 安静等待，不可调用任何命令
```

### 关键决策

1. **零 Ghost 介入**：录入全程由 asyncio task 自主执行，不通过 `CommandUtil.send_signal()` 发中途信号。之前每步发 signal 导致 Ghost 反复响应、重新触发流程、调用其他命令干扰录入。现在只在最终结果发一次 signal。

2. **TTS 直接播报**：通过 `CommandUtil.get_contract(TTS)` + `StreamAudioPlayer` 直接合成语音，绕过 Ghost。步进引导（"请正面看着我"等）仅用 TTS 不做 signal fallback，防止中途唤醒 Ghost。

3. **_announce 兜底**：最终结果同时走 TTS 和 Ghost signal，确保 TTS 或 Ghost 任一路不可用时对方能收到通知。

4. **execute_command 而非 isinstance + switch_state**：`ChannelCtx.runtime()` 在 asyncio task 上下文中返回的类型可能不是 `StatefulChannelRuntime`，`isinstance` 检查会静默失败导致状态无法切换。统一用 `runtime.execute_command("switch_state", kwargs={"name": "..."})`。

### 涉及文件

| 文件 | 变更 |
|------|------|
| `src/moss_in_reachy_mini/state/face_enrollment.py` | 新建，核心实现 |
| `src/moss_in_reachy_mini/moss.py` | 添加 start_face_enrollment 命令 + FaceEnrollmentState 注册 |
| `.moss_ws/apps/body/reachy_mini/main.py` | 实例化 FaceEnrollmentState，删除 face_enrollment_chan |
| `.moss_ws/apps/sensing/face_enrollment/` | 整个目录删除（冗余独立 app） |
| `src/moss_in_reachy_mini/state/enrolling.py` | 删除（merge 带来的损坏副本，import 了不存在的 FacePerceiver） |

## Rejected Alternatives

- **独立 App（Ghost + Mindflow）**：过度设计。body app 已有全部依赖，另起进程增加不必要的复杂度。
- **保留 send_signal 中途通知**：每步发 signal 导致 Ghost 反复响应、重新调用 start_face_enrollment，在第三步（右侧采集）必然触发流程重启。
- **isinstance(runtime, StatefulChannelRuntime)**：部分上下文类型不匹配，静默失败。
- **保留 EnrollingState**：它用的 FacePerceiver 类型不存在（应为 Perceiver），且依赖 ReachyMini 硬件实例，无法独立运作。
