---
created: 2026-06-01
depends:
- vision-optimization
description: 基于 MOSS 原生架构重新设计人脸录入流程，使其成为可独立复用的 App（Ghost + Mindflow + Channel 树），替换当前的
  EnrollingState 和 Vision.enroll()。
milestone: null
priority: P1
status: in-progress
status_note: 代码完成，单元测试通过。待人类工程师实机验证。
title: Face Enrollment App
updated: '2026-06-02'
---

# Face Enrollment App

## Revival Guide

> 第一次接手这个 feature 先看这里。

**一句话**：把人脸录入从 ChannelState（EnrollingState）中抽出来，变成独立的 MOSS App，让录入流程由 Ghost 的 prompt 引导而非硬编码的状态机。

**怎么开始**：
1. 读 Motivation → 理解为什么 EnrollingState 是错的
2. 读 Target Design → 理解目标架构
3. 读 Design Principles → 理解关键约束
4. 读 What Happens to Existing Code → 知道哪些删哪些留

**依赖**：vision-optimization（前置，已完成）→ face-enrollment-app（本 feature）

## Motivation

人脸录入目前有两条路径，都不是正确的 MOSS 原生做法：

**路径 A — EnrollingState（`state/enrolling.py`）**
- 把整个录入流程（采集→训练→验证）塞进 `on_startup()` 的后台 `asyncio.Task`
- `on_idle()` 只是 `await asyncio.Future()` 永久阻塞
- TTS 文本硬编码，LLM 完全无感知
- 本质问题：把 ChannelState 当脚本执行器用，绕过了状态机制的核心价值

**路径 B — Vision.enroll()（`components/vision.py:74`）**
- 单帧录入，无多角度、无验证
- 作为 LLM 命令挂在 vision 子 channel 上
- 本质问题：只是一个原子操作，无法承载多步交互流程

### Why Current Approach Is Wrong

ChannelState 的核心语义是切换可用命令集，不是编排多步流程。它的生命周期是 `on_startup → on_running → on_idle(循环) → on_close`。

更根本的问题是：人脸录入不是一个"模式切换"。它不是 waken/boring/asleep 这种"机器人处于什么状态"的概念，而是一个有结构的、多步的、需要和人持续交互的长程任务。这个性质决定了它不适合用 ChannelState 实现。

## Target Design

基于 MOSS 的核心抽象分层：

```
Ghost（任务大脑）
  职责：管"我是谁、我要做什么、做到哪了"
  - memories() 持久化录入进度
  - 跨轮次生命周期，不随一次 articulate 结束而消失
  - 超时主动提醒用户（反身性）
  - 引导策略写在 prompt 里，不硬编码在代码里

Mindflow（调度中枢）
  职责：管"现在该听还是该说、谁的信号更重要"
  感知循环(Nucleus) → 思考循环(Ghost) → 执行循环(Channel)
  Impulse 优先级 + Attention 抢占仲裁多源并发

Channel 树（能力反射）
  职责：管"我能操作什么"，只暴露原子能力，不包含编排逻辑
  face_enrollment (StatefulChannel)
  ├── camera: capture_frame()
  ├── face_store: save_face() / train() / verify()
  └── user_guide: show_instruction() / play_voice()
```

### Decoupling: Face Enrollment as Independent App

人脸录入是独立的 MOSS App，可以跨项目复用：

```
workspace/apps/sensing/face_enrollment/
├── APP.md
├── pyproject.toml
├── main.py                  # App 入口
├── channels/                # Channel 树（原子能力）
├── ghost/                   # Ghost（任务状态 + prompt）
└── mindflow/                # Mindflow 配置
```

解耦要点：

1. App 通过 Matrix 注册为 Cell，独立进程，通过 zenoh 总线通讯
2. Channel 只暴露原子能力，不包含录入流程逻辑
3. Ghost 持有任务状态（进度、重试、超时），可序列化，进程重启可恢复
4. 引导策略是 prompt 不是代码，不同项目可替换 prompt 改变交互风格
5. 不依赖 ReachyMini 硬件：摄像头抽象为 `capture_frame() → image`，人脸检测抽象为 `detect(image) → faces`，具体实现在 bootstrap 时注入

## What Happens to Existing Code

| 现有代码 | 去向 |
|---------|------|
| `EnrollingState` | 删除。ChannelState 不适合做长程任务编排 |
| `Vision.enroll()` | 删除。替换为 face_enrollment App 的 Channel 命令 |
| `Vision.unenroll()` / `Vision.rename()` | 保留。简单的 CRUD 操作，适合作为 Channel 命令 |
| `train_face.py` | 迁移到 face_enrollment App 的 store_channel.train() |
| `MossInReachyMini.start_enrolling()` | 删除。替换为 Ghost 打开 face_enrollment App |
| `FaceRecognizer.add()` 等 | 保留。作为底层能力被 face_enrollment App 调用 |

## Design Principles

1. 任务状态不下沉到 Channel。录入进度、重试次数、用户偏好属于 Ghost 的记忆层
2. 引导策略写成 prompt 而非代码。不同用户需要不同的引导风格
3. 感知超时要优雅降级。Mindflow Impulse 超时后 Ghost 进入静默等待状态
4. App 独立性：可独立迭代、独立测试，不依赖 ReachyMini 具体硬件
5. 双工交互：AI 主动说话，用户用语音和动作自然回应

## Rejected Alternatives

- **保留 EnrollingState 改进** — ChannelState 机制本身不适合长程多步交互任务。正确的做法是 Ghost + Mindflow + App，与 ChannelState 是两个维度的抽象

## Implementation (2026-06-02)

### Done

1. **FaceEnrollmentService** (`src/moss_in_reachy_mini/face_enrollment/service.py`)
   - 纯业务逻辑，不依赖 MOSS 框架
   - 原子方法：`wait_for_face()`, `capture_frame(name, pose)`, `train(name)`, `verify(name)`, `clear_enrollment(name)`
   - 依赖抽象：FacePerceiver + FaceRecognizer + Storage，不绑定 ReachyMini 硬件

2. **face_enrollment channel** (`src/moss_in_reachy_mini/face_enrollment/channel.py`)
   - 暴露给 Ghost 的原子命令：`capture_frame`, `train`, `verify`, `cancel_enrollment`
   - 通过 `CommandUtil.get_contract(FaceEnrollmentService)` 获取 service

3. **MOSS App** (`.moss_ws/apps/sensing/face_enrollment/`)
   - 通过 `moss apps create sensing/face_enrollment` 创建
   - APP.md、CLAUDE.md、main.py 完整
   - 当前由 body/reachy_mini app 在进程内挂载（共享 FacePerceiver/FaceRecognizer）
   - main.py 保留为未来独立进程部署入口

4. **已删除**
   - `state/enrolling.py` — 整个 EnrollingState 类
   - `components/vision.py:enroll()` — Vision.enroll() 方法
   - `moss.py:start_enrolling()` — start_enrolling 命令
   - `moss.py` — EnrollingState 的 import 和 with_state 注册

5. **body/reachy_mini/main.py** 更新
   - 创建 FaceEnrollmentService 并绑定到 IoC 容器
   - 同时提供 reachy_mini 和 face_enrollment 两个 channel

### 运行模式决策

face_enrollment channel 当前由 body/reachy_mini app 在**同一进程**内提供，而非独立进程。原因是 FacePerceiver 需要摄像头硬件访问权，而 body app 已独占摄像头。独立进程部署需要摄像头多路复用层，留待后续。

### Ghost Prompt 待办

Ghost 需要新增 prompt 来驱动人脸录入流程。录入引导语和交互策略现在由 Ghost prompt 定义（不再是 EnrollingState 中的硬编码 TTS 文本）。核心流程：

```
1. 询问用户名字
2. capture_frame(name, "front") — 引导用户正面朝向摄像头
3. capture_frame(name, "left") — 引导用户向左转头
4. capture_frame(name, "right") — 引导用户向右转头
5. train(name) — 训练人脸模型
6. verify(name) — 验证识别结果
7. 成功则告知用户，失败则询问是否重试（最多2次）
```

### 可测性改造

定义 `FaceDetector` 和 `FaceStore` 两个 Protocol（`contracts.py`），FaceEnrollmentService 依赖协议而非具体类。单测使用 FakeFaceDetector / FakeFaceStore / FakeStorage 三个 test double，零 InsightFace 模型依赖。

### 单元测试 (2026-06-02)

6 个面向目标的测试，全部通过：

| 测试 | 目标 |
|------|------|
| `test_enroll_new_user_success` | 完整链路：3 角度采集 → 训练 → 验证识别 |
| `test_capture_fails_when_no_face` | 无人脸时采集返回失败 |
| `test_train_fails_without_images` | 无图片时训练返回失败 |
| `test_verify_fails_when_not_recognized` | 检测到的人不是目标用户 |
| `test_update_existing_user_adds_more_embeddings` | 重复录入追加 embedding |
| `test_clear_enrollment_removes_images` | 取消录入清理数据 |

## Pending: Human Verification

以下需要人类工程师在实机上验证，AI 无法自行确认：

- [ ] **Ghost prompt 集成**：在 Ghost prompt 中添加录入流程引导语，确认 Ghost 能正确调用 face_enrollment channel 的原子命令完成多步交互
- [ ] **实机录入测试**：在 Reachy Mini 实机上跑完整录入流程（真人→采集→训练→验证），确认端到端行为正确
- [ ] **已有功能回归**：确认 `Vision.unenroll()` 和 `Vision.rename()` 功能正常
- [ ] **train_face.py 脚本**：确认独立训练脚本仍可用（或决定废弃）