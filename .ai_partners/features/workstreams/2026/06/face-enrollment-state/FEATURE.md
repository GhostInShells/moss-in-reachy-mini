---
created: 2026-06-01
depends:
- vision-optimization
description: 基于 MOSS 原生架构重新设计人脸录入流程，最终实现为 FaceEnrollmentState（ChannelState），由 Ghost 驱动 + observe 步进循环，替换旧的 EnrollingState 和 Vision.enroll()。
milestone: null
priority: P1
status: completed
status_note: Ghost 驱动方案：FaceEnrollmentState 暴露原子命令（capture_frame/train/verify/cancel_enrollment），全部返回 observe 驱动 Ghost 逐步执行，AI 自主决定采集策略。
title: Face Enrollment State
updated: '2026-06-04'
---

# Face Enrollment

## Revival Guide

**一句话**：人脸录入已实现为 FaceEnrollmentState（ChannelState），由 start_face_enrollment 命令触发，系统全自动 TTS 语音引导完成，无需 Ghost 分步操作。

## Final Design: Ghost-Driven State with Observe Pattern

脸录入实现为 `FaceEnrollmentState`（ChannelState），由 `start_face_enrollment` 命令触发，Ghost 通过 observe 驱动的逐步循环自主完成录入。零 TTS 硬编码，Ghost 自己决定说什么。

### 架构

```
waken state
  └── start_face_enrollment(name) → switch_state("face_enrollment")

face_enrollment state（BaseReachyState）
  ├── own_commands: capture_frame / train / verify / cancel_enrollment
  ├── 每个命令处理程序返回 CommandUtil.observe()（不是普通 str）
  │     → observe 触发 Ghost 进入新的思考循环 → Ghost 自主决定下一步
  ├── get_context_messages: 禁止 vision:look、禁止批量、必须分步
  └── on_idle: 120s 超时保护
```

### 为什么用 observe 而不是普通 return

普通 `return "采集成功"` 只返回结果，Ghost 处理完就停了。`return CommandUtil.observe("采集成功，继续下一步")` 会触发 Ghost 进入新的思考循环，主动调用下一个命令。这是整个分步流程不中断的关键。

### 关键 Bug 修复

1. **死锁**：命令处理程序内部调用 `execute_command("switch_state")` 会导致任务死锁——当前阻塞任务等待新任务完成，而新任务等待当前阻塞任务结束。修复：命令处理程序直接调用 `runtime.switch_state()`（`isinstance(StatefulChannelRuntime)` 检查后），绕过任务队列。`on_idle` 保留 `execute_command`（运行在后台 asyncio 任务中，非命令任务）。

2. **版本号去重**：`FaceEnrollmentService.wait_for_face` 新增 `min_version` 参数。每次 `capture_frame` 保存后记录 `Perception.version`，下次调用时只接受版本号更大的帧。防止 perceiver 线程卡住时 `_latest` 停留在过期帧，导致人走了还反复拍到同一张照片。

3. **on_startup 信号移除**：`on_startup` 中调用 `CommandUtil.send_signal(str)` 会抛 TypeError（需要 Signal 对象而非字符串），异常冒泡导致状态切换失败。改为通过 `start_face_enrollment` 返回的 observe 消息传递第一步指令。

### 涉及文件

| 文件 | 变更 |
|------|------|
| `src/moss_in_reachy_mini/state/face_enrollment.py` | 核心实现：4 个 PyCommand，全部返回 observe，context 强约束 |
| `src/moss_in_reachy_mini/moss.py` | start_face_enrollment 命令 + FaceEnrollmentState 注册 |
| `src/moss_in_reachy_mini/face_enrollment/service.py` | wait_for_face 版本去重 + reset() |
| `.moss_ws/apps/body/reachy_mini/main.py` | 实例化 FaceEnrollmentState，删除 face_enrollment_chan |
| `.moss_ws/apps/sensing/face_enrollment/` | 整个目录删除（冗余独立 app） |
| `src/moss_in_reachy_mini/state/enrolling.py` | 删除（merge 带来的损坏副本） |
