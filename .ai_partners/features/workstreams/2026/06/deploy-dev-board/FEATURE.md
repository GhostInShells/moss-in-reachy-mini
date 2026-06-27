---
created: 2026-06-05
depends: []
description: 将 MOSS AI 交互系统部署到独立开发板，脱离开发工作站运行， 实现低成本、可复制的端侧部署方案。
milestone: null
priority: P2
status: in-progress
status_note: >-
  人脸识别选型确定(YOLO-face BPU + MobileFaceNet CPU),
  手势识别选型确定(YOLO-pose BPU + DD-Net CPU),
  视觉模型解耦完成,
  Reachy Mini Lite 启动绕过已人工验证完成
title: Deploy Dev Board
updated: '2026-06-27'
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

### 1. 人脸识别:YOLO-face(BPU) + MobileFaceNet(CPU onnxruntime)替代 InsightFace

现状:人脸识别链路为 `InsightFace buffalo_m(SCRFD 检测 + ArcFace ResNet34 识别,512d embedding) → FaceRecognizer.match(cosine)`,依赖 insightface/onnxruntime/mediapipe,在 RDK X5 ARM Linux 上无法直接安装。

人脸识别的核心矛盾:ArcFace 这类 embedding learning 模型对 INT8 量化极度敏感——512 维向量靠微小差异区分人脸,量化后差异被抹平,FAR 飙升。地瓜论坛截至 2026-06 有两条社区 PTQ 失败帖子(ArcFace+ResNet50 PTQ 后无法区分人脸),无任何成功案例。官方解决方案(embedding 层 int16/CPU fallback)实质承认 int8 搞不定。

选型:检测放 BPU、识别放 CPU,两级解耦。
- **YOLO-face(BPU):** RDK Model Zoo 已有 YOLO 族 `.bin`,BPU 推理,输出人脸 bbox + 5 关键点。Model Zoo 无专门的 face 变体 `.bin`,但 YOLO 检测对人脸检出率够用,或自行转换 YOLOv5-face ONNX
- **MobileFaceNet(CPU onnxruntime):** ~1M 参数,128d embedding,纯 1D Conv + Depthwise Conv,onnxruntime ARM 原生支持,无新依赖(与手势 DD-Net 共用 onnxruntime)

与当前 buffalo_m 对比:
| | buffalo_m(Mac 现状) | MobileFaceNet(板上候选) |
|---|---|---|
| 检测 | SCRFD | YOLO-face BPU(更快) |
| 识别 backbone | ArcFace ResNet34(~34M) | MobileFaceNet(~1M) |
| embedding | 512 维 | 128 维 |
| LFW(正脸) | ~99.8% | ~99.5% |
| CFP-FP(侧脸) | ~99.3% | ~93% |
| AgeDB-30 | ~97.5% | ~94% |

正脸差距可忽略(0.3%),侧脸/大角度差距明显(5-6%)。对我们场景(机器人交互,人面向设备),MobileFaceNet 够用且零新依赖。可在 Mac 上先跑 MobileFaceNet 对比验证精度。

ArcFace BPU 量化不做——embedding 模型 INT8 量化在 BPU 上没有先例,投入产出不划算。

识别性能:人脸识别不每帧跑,BPU 跟踪 bbox,仅在新人出现时触发一次 CPU 识别(50-100ms),异步模式下完全可接受。

### 2. 手势识别：端到端时序模型替代 FFT 启发式 → YOLO-pose + DD-Net

现状问题两层:
- MediaPipe Hands 在 RDK X5(ARM Linux)上无法正常运行
- 当前的 FFT 挥手判定(`WaveDetector`)是手写信号处理规则,靠固定频率阈值+方向反转计数,换人/换距离/换光照就崩,误检漏检严重

选型: **YOLO-pose(BPU) + DD-Net(CPU onnxruntime)**
- YOLO-pose: RDK Model Zoo 已有现成 `.bin`,BPU 推理,每帧输出手部 21 个关键点
- DD-Net: 极轻量时序分类器(0.15M 参数,纯 1D Conv+FC,2K+ FPS on CPU),关键点序列→手势类别
- 替换范围: `WaveDetector` 整模块,由 `GestureBackend.detect() -> bool` 接口承接

需自己收集训练数据(几百段挥手/非挥手关键点序列),量级不大

### 3. Reachy Mini Lite 启动绕过 ✅ (已人工验证)

Reachy Mini Lite 版本默认需要通过官方 control app 启动机器人控制服务。为了在开发板上实现无头自动启动，需要：
- 逆向或查阅 Reachy SDK 文档，找到底层控制 API
- 直接在代码中初始化电机总线（如 Dynamixel SDK 直连），绕过 control app 的启动流程

已通过软件方案绕过，人工验证可正常启动并控制机器人。

**已知问题: 音频输出启动延迟** — 系统启动后音频输出模块存在初始化延迟，若启动后立即说话，音频输出无声。需等待音频模块完全就绪后方可正常交互。根因待查，暂记为此处。

## Key Decisions

<!-- Record each meaningful design choice. This is what the next AI incarnation reads first. -->

### 2026-06-27 — Reachy Mini Lite 启动绕过人工验证通过

通过软件方案绕过 Reachy Mini Lite 官方 control app，直连底层控制 API 初始化电机总线，人工验证可正常启动并控制机器人。

**已知遗留问题**: 音频输出模块存在初始化延迟，启动后立即说话无音频输出，需等待模块就绪。根因待查。

### 2026-06-27 — 视觉模型与主链路解耦(为板上验证整体链路)

为先在 RDK X5 上打通「音频对话 + 机器人控制」整体链路、绕过 blocker #1/#2 的视觉模型，做了如下解耦:

- **运行时开关**:`channel.py` 新增 `_vision_models_enabled()`,读环境变量 `MOSS_VISION_MODELS_ENABLED`(默认 `1` 开启)。关闭时不构造 `Perceiver` / `HeadTracker`,`face_perceiver=None`,整条视觉链路按既有逻辑优雅降级。**仅人脸识别(insightface)+ 手势识别(mediapipe)两个模型受控**;原始摄像头帧(`FrameSource`)不受影响,始终可用。
- **去 IoC 化**:删除 `src/moss_in_reachy_mini/vision/providers.py` 及 7 个 mode 的 `InsightFaceBackendProvider`/`MediaPipeWaveBackendProvider` 注册。backend 改为在 `channel.py` 内按开关惰性 import + 直接构造。
- **杜绝传递性 import**:`framework/vision/__init__.py` 与 `moss_in_reachy_mini/camera/__init__.py` 不再 import `onnx_config`(`create_session_options` 未被任何处调用),使 import 这两个常驻包不再触发 `import onnxruntime`。该函数已无任何引用,`onnx_config.py` 整文件删除。
- **依赖拆分**:`pyproject.toml` 把 `insightface`/`onnxruntime`/`mediapipe` 从 `reachy_mini` extra 拆到新的 `vision_model` extra;`reachy_mini` 显式加入 `opencv-python`(perceiver/frame_source 即便关模型也 import cv2)。

**安装命令**:
- 开发机/笔记本(全功能,含视觉模型):`uv sync --all-extras`(README 现有命令,行为不变)
- 开发板(无视觉模型,缺 ARM wheel 时):`uv sync --extra reachy_mini`,并运行时设 `MOSS_VISION_MODELS_ENABLED=0`

### 2026-06-27 — 手势识别选型:YOLO-pose(BPU) + DD-Net(CPU)替代 MediaPipe + FFT

挥手判定链路目前是 `MediaPipe Hands(关键点) → WaveDetector(FFT 启发式判定)` 两段,存在的问题:
1. MediaPipe 在 RDK X5 ARM Linux 上无法正常工作
2. `WaveDetector` 用 FFT 频域分析 + 方向反转计数 + 位移阈值做挥手判定,手写规则对速度/距离/个体差异完全无泛化,导致高频误检或漏检

调研了三条技术路线:

| 路线 | 代表模型 | 精度(SHREC'17 14类) | 参数量 | RDK X5 可行性 |
|------|---------|---------------------|--------|--------------|
| 端到端视频分类(3D CNN) | 3D Separable CNN, R(2+1)D | ~94%(Jester) | 3-30M | ❌ Conv3D BPU 不支持,无现成 .bin |
| 手写信号处理(当前) | FFT + 方向反转 | N/A | 0 | ❌ 用户反馈"很蠢,不准" |
| 骨架序列分类 | **DD-Net**, DeepGRU, ST-GCN | ~95%(SHREC'17) | **0.15M** | ✅ 纯 1D Conv,CPU onnxruntime 2K+ FPS |

**选择 DD-Net,理由:**
- 架构极简:JCD(关节两两距离)+ 双尺度帧间运动 → 1D Conv → FC,无 GRU/LSTM/Conv3D
- 算子常规:全部是 onnxruntime 原生支持的算子,ARM A55 CPU 上 ~2ms/次
- 精度够:SHREC'17 14 类手势 94.6%,我们只需二分类(挥手/非挥手),可进一步缩小模型
- YOLO-pose 的关键点输出可直接作为 DD-Net 的输入,无需额外预处理

**替换范围:**
- `WaveDetector` 整模块替换为 DD-Net 二分类模型
- `GestureBackend.detect()` 接口不变,内部改为:攒 N 帧关键点 → DD-Net 推理 → 挥手概率 > 阈值
- `src/framework/vision/wave_detector.py` 可用新实现替代,`GestureBackend` Protocol 不动

**需要投入:**
- 录制训练数据:几百段挥手 + 非挥手手部关键点序列(开发机上用 MediaPipe/YOLO-pose 提取)
- DD-Net 二分类训练 + ONNX 导出
- 在 RDK X5 上集成 YOLO-pose `.bin` + DD-Net `.onnx`,对接 `GestureBackend` 接口

### 2026-06-27 — 人脸识别选型:YOLO-face(BPU) + MobileFaceNet(CPU)替代 InsightFace

当前 Mac 上跑 `InsightFace buffalo_m`,包含 SCRFD 检测器 + ArcFace ResNet34 识别器(512d embedding)。板上不可用。

调研了四条路线:

| 路线 | 做法 | 状态 |
|------|------|------|
| ArcFace BPU 量化(PTQ) | `hb_mapper` 转 INT8 `.bin` | ❌ 地瓜论坛 2 条帖子均失败,FAR 飙升,无成功案例 |
| ArcFace BPU 量化(QAT) | 量化感知训练后转换 | ❓ 理论上可行,训练成本高,论坛无先例 |
| MobileFaceNet BPU 量化 | 同上 | ❓ 同无先例,且 1M 参数模型 CPU 已够快 |
| **MobileFaceNet CPU** | onnxruntime ARM 跑 CPU 推理 | **✅ 选定** |

**选择 CPU,核心理由:**
1. **不是每帧都要识别**:BPU 检测 + 跟踪人脸 bbox,仅陌生人出现时触发一次 CPU 识别(50-100ms),异步模式下完全不影响交互节奏
2. **零新依赖**:手势 DD-Net 已依赖 onnxruntime,MobileFaceNet 仅 1M 参数,纯 Conv 算子
3. **精度够**:正脸 LFW ~99.5%,与 ArcFace 差 0.3%,侧脸场景差 5-6%,但对机器人正面交互够用
4. **ArcFace BPU 无望**:截至 2026-06,社区无人走通 embedding 模型 INT8 量化,是类问题非个案

**替换范围:**
- `FaceBackend.detect_faces()` 不变,内部换 YOLO-face(BPU) + 对齐裁切
- `FaceRecognizer.match()` 不变,MobileFaceNet 输出的 128d embedding 直接喂入
- `known_faces.json` 需重新注册(embedding 维度从 512→128,空间不同)

**YOLO-face 注意:** RDK Model Zoo 无专门的 face `.bin`,需用通用 YOLO 检测混出人脸 bbox,或自行转换 YOLOv5-face ONNX→`.bin`(检测对量化不敏感,PTQ 无风险)。