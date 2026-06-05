---
created: 2026-06-05
depends: []
description: >-
  将 MOSS AI 交互系统部署到独立开发板，脱离开发工作站运行，
  实现低成本、可复制的端侧部署方案。
milestone: null
priority: P2
status: draft
status_note: null
title: Deploy Dev Board
updated: '2026-06-05'
---

# Deploy Dev Board

> Use `moss features set-status deploy-dev-board <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

当前 MOSS AI 交互系统（语音对话、视觉感知、手势识别、机器人控制）运行在开发工作站上，依赖桌面级 GPU 和 CPU。为了让 Reachy Mini 成为独立运行的设备，需要将完整系统部署到嵌入式开发板上。这涉及两个核心问题：**硬件选型**（在性能与成本之间权衡）和**软件适配**（解决模型/库在 ARM 板上的兼容性）。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Hardware

| 项目 | 说明 |
|------|------|
| **原型验证平台** | RDK X5，单价约 869 RMB |
| **量产目标** | 单价约 300 RMB 的低成本替代方案，**尚未选型** |
| **选型约束** | 需支持视觉模型推理（人脸检测/识别/跟踪）、手势识别（MediaPipe 或替代方案）、TTS/ASR、机器人控制总线通信 |

RDK X5 仅用于原型验证和软件链路打通，不作为最终部署方案——单板成本过高，无法支撑多台设备铺开。

## Software Blockers

### 1. 视觉模型无法在 RDK X5 上运行

人脸识别和人体跟踪模型当前依赖桌面端推理框架（ONNX Runtime / GPU），在 RDK X5（ARM + NPU）上无法直接运行。需要：
- 将模型转换为 RDK X5 NPU 支持的格式（如 Horizon BPU 的 `.bin` 模型）
- 或寻找轻量化替代模型（如 NanoDet + MobileFaceNet），在 CPU/NPU 上达到可用的推理速度

### 2. 手势识别依赖 MediaPipe，无法在开发板上运行

当前手势识别基于 MediaPipe Hands，该库对 ARM Linux 的支持有限，在 RDK X5 上无法正常工作。需要：
- 调研 MediaPipe 在目标板上的移植可行性
- 或切换到纯 ONNX 推理方案（如手部关键点模型导出为 ONNX，用板端推理框架加载）

### 3. Reachy Mini Lite 启动绕过

Reachy Mini Lite 版本默认需要通过官方 control app 启动机器人控制服务。为了在开发板上实现无头自动启动，需要：
- 逆向或查阅 Reachy SDK 文档，找到底层控制 API
- 直接在代码中初始化电机总线（如 Dynamixel SDK 直连），绕过 control app 的启动流程

## Key Decisions

<!-- Record each meaningful design choice. This is what the next AI incarnation reads first. -->
