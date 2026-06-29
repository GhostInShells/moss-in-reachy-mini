---
created: 2026-06-05
depends: []
description: 将 MOSS AI 交互系统部署到独立开发板，脱离开发工作站运行， 实现低成本、可复制的端侧部署方案。
milestone: null
priority: P2
status: in-progress
status_note: '视觉三链路代码就绪,待端到端实测: ①Mac insightface+mediapipe 老链路(防回归) ②Mac yolo 系列 onnx
  新链路 ③转 bin 后 RDK X5 BPU 新链路'
title: Deploy Dev Board
updated: '2026-06-29'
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
- **MobileFaceNet(CPU onnxruntime):** ~1M 参数,128d embedding,纯 1D Conv + Depthwise Conv,onnxruntime ARM 原生支持,无新依赖(与手势 YOLOv10n 共用 onnxruntime)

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

### 2. 手势识别:静态手型检测替代 FFT 挥手判定 → MediaPipe(Mac) / HaGRID YOLOv10n(板上)

现状问题两层:
- MediaPipe Hands 在 RDK X5(ARM Linux)上无法正常运行
- 当前的 FFT 挥手判定(`WaveDetector`)是手写信号处理规则,靠固定频率阈值+方向反转计数,换人/换距离/换光照就崩,误检漏检严重

**关键转向:不再判定"挥手"这一动态动作,改为识别静态手型**(挥手本质就是 Open_Palm,手型已涵盖,且单帧检测远比时序判定简单、稳、可部署)。`GestureBackend.detect()` 返回值从 `bool` 改为 `str | None`(手型名)。

选型分两个阶段、同一套对外手型词表(`open_palm` / `thumb_up` / `victory` / ...),两 backend 可互换:

- **Mac 阶段 — MediaPipe Gesture Recognizer:** 官方现成 `gesture_recognizer.task`,7 种静态手型,零训练零采数据,已落地跑通"手型 → 事件 → Ghost 反应"链路。
- **板上 — HaGRIDv2 YOLOv10n 检测(纯 onnxruntime):** SberDevices 开源 HaGRIDv2 数据集的预训练 YOLOv10n 手势检测器(34 类,mAP 88.2),单帧出 bbox+类别,NMS-free(端到端,省 CPU 后处理)。`.onnx` 托管在自建对象存储(TOS)、运行时按需下载 → Mac 走 CoreML/CPU、板上 PTQ 成 `.bin` 走 BPU。backend 把 HaGRID 34 类映射到上述统一手型词表,与人脸 backend 同路数(纯 onnxruntime,ARM 友好,缺模型优雅降级)。

选 YOLOv10n 而非 YOLOv10x:88.2 vs 89.4 mAP 仅差 1.2,但算力差约一个量级,嵌入式板上不值。HaGRID 走检测(YOLO 对 INT8 量化不敏感,PTQ 无风险),与人脸 YOLOv5-face 是两个独立检测器并跑在 BPU,10 TOPS 余量充足,真正瓶颈是 CPU 后处理(可错帧/降帧/C 实现缓解)。

**替换范围:** 旧的 `WaveDetector`(FFT 挥手判定)及其测试、`MediaPipeWaveBackend` 已删除,由 `GestureBackend.detect() -> str | None` 接口承接;Mac/板上 backend 经 `MOSS_GESTURE_BACKEND`(`mediapipe` 默认 / `yolo`)切换。

### 3. Reachy Mini Lite 启动绕过 ✅ (已人工验证)

Reachy Mini Lite 版本默认需要通过官方 control app 启动机器人控制服务。为了在开发板上实现无头自动启动，需要：
- 逆向或查阅 Reachy SDK 文档，找到底层控制 API
- 直接在代码中初始化电机总线（如 Dynamixel SDK 直连），绕过 control app 的启动流程

已通过软件方案绕过，人工验证可正常启动并控制机器人。

**已知问题: 音频输出启动延迟** — 系统启动后音频输出模块存在初始化延迟，若启动后立即说话，音频输出无声。需等待音频模块完全就绪后方可正常交互。根因待查，暂记为此处。

## 待验证 (Pending Verification)

视觉链路三条路径,代码均已就绪,等端到端实测:

1. **Mac 老链路(insightface + mediapipe)** — `MOSS_FACE_BACKEND=insightface` + `MOSS_GESTURE_BACKEND=mediapipe`(均为默认)。验证改动未回归现状:人脸识别 + 静态手型识别正常。
2. **Mac 新链路(YOLO 系列,onnx)** — `MOSS_FACE_BACKEND=yolo_mobileface` + `MOSS_GESTURE_BACKEND=yolo` + `MOSS_VISION_MODEL_FORMAT=onnx`(默认)。验证 YOLOv5-face + MobileFaceNet(w600k_mbf)+ HaGRID YOLOv10n 纯 onnxruntime 跑通端到端(识别已注册人 / 比手型发 signal)。
3. **RDK X5 新链路(bin,BPU)** — 三个模型转 `.bin` 上传 TOS `/bin/` 后,板上设 `MOSS_VISION_MODEL_FORMAT=bin`(face/gesture backend 一行不改,仅 runner 切引擎)。需核对 `BpuRunner` 输入 layout/dtype 对齐 `hb_mapper` 编译配置;检测/手势走 BPU、人脸识别留 CPU onnxruntime。

## 未来方向:视觉推理多进程化(跨 Python 版本) — 选型未定

> 状态:问题已识别,方案选型与代价尚未梳理清楚。记录于 2026-06-29。

### 背景 / 为什么需要

待验证三链路里的「RDK X5 BPU(bin)」隐含一个当前架构跨不过去的坎:
`MOSS_VISION_MODEL_FORMAT=bin` 假设 BPU 推理跑在 **Host 主进程内**,而 BPU 库
`hobot_dnn` 是 **cp310-only 的 `.so`、ABI 锁死、不在 PyPI**,装不进本项目
Python 3.12 的主进程。也就是说:env 变量「单进程内切 backend」最远只能到 Mac
onnx 链路,**到不了板上 BPU**。

要上板,BPU 推理必须从 Host 进程剥离,放进一个自带 Python 3.10 venv 的独立进程,
与 3.12 主进程通过 MOSS Matrix topic 通信。

### 大致设想(未锁定)

- Host 拥有相机、发 `FrameTopic`;**按平台分的视觉 app**(开发机:insightface/
  onnx/mediapipe,3.12;板上:BPU,3.10)订帧、跑推理、把检测结果发回 topic;
  Host 侧一个 `TopicPerceiver` 实现现有 `BasePerceiver` 接口,下游
  `HeadTracker`/`WakenState`/`look` 不动。
- 平台用 **mode 的 `bringup_apps`** 选 app,取代 `MOSS_FACE_BACKEND` /
  `MOSS_GESTURE_BACKEND` / `MOSS_VISION_MODEL_FORMAT` 这套 host 侧环境变量。
- per-app `requires-python` 可独立(已验证 `uv run` 按 app 本地 pyproject 建 venv;
  `ghoshell_moss` wheel 是 `py3-none-any`,可装 3.10)。

### 尚未确定的选型

- **app 粒度**:face / gesture 拆两个 app(两条 topic)还是合一个(一条 topic 两列表)。倾向拆两个,未锁。
- **识别 + 人脸库放哪**:① 放 app(线上只传名字,但录入子系统要迁进 app,改动大)
  ② 放 host(embedding 要每帧过线)③ host + 稀疏 embedding(靠 FaceTracker 名字粘滞,
  线轻且录入基本不动)。倾向「放 app」,但录入迁移代价未评估。
- **look 画框**(注:当前代码其实还没实现画框,`to_base64_image` 只 resize):
  host 用帧环形缓冲按 `frame_id` 对齐画框 vs look 按需找 app 要标注帧。倾向 host 画框,未锁。

### 尚未梳理清楚的代价

- 录入子系统(`FaceEnrollmentService` / `State` / `FaceRecognizer` / 人脸库)迁进 app 的实际改动量。
- topic 载荷带宽:每帧传 embedding(~2KB/脸)、或回传整图(往返双倍带宽、板上每帧多一次编解码)
  是否可接受;冷热路径(图稀疏 / 位置高频)如何切分。
- `frame_id` 对齐 + host 帧缓冲带来的复杂度。
- 板上 3.10 app 内 `hobot_dnn`(系统预装、uv 解析不了)与 `ghoshell_moss` 共存的安装/venv 方案
  (`--system-site-packages`?)。
- 识别延迟(人出现到被命名)与现有同步链路的差异。

### 与现状的关系

不影响当前 Mac 单进程 env 切换链路(链路 ①② 仍有效)。多进程化是**为了链路 ③(板上 BPU)
而必须做的结构改造**,会用 mode 选 app 取代 host 侧视觉环境变量。

## Key Decisions

<!-- Record each meaningful design choice. This is what the next AI incarnation reads first. -->

### 2026-06-28 — 视觉模型下载集中化 + onnx/bin 走 runner 抽象(同一 backend) + 删除 ultralytics

把三个视觉模型(人脸检测 `yolov5n-face`、人脸识别 `w600k_mbf`、手势 `yolov10n_gestures`)的下载从「各 backend 各写一份」收敛到共享模块 `framework/vision/backends/model_store.py`,权重源从 GitHub releases 切到自建对象存储 **Volces TOS**(`https://vision-models.tos-cn-beijing.volces.com/{onnx,bin}/<stem>.<fmt>`)——GitHub 下载在国内不稳,自托管可控。

**关键设计:**
- **`.bin` 不需要新 backend,只换推理引擎。** 检测/识别/手势的前后处理(letterbox、解析、NMS、5点对齐、归一化)全是 numpy/cv2,与格式无关。唯一不同的是「加载+前向」:`.onnx` 走 onnxruntime、`.bin` 走地瓜 BPU(`hobot_dnn.pyeasy_dnn`)。于是抽出 `framework/vision/backends/runner.py`(`OnnxRunner` / `BpuRunner`),backend 通过 `runner.run(blob)` 拿结果,**全链路唯一按格式分叉处就是 `make_runner`**(按文件扩展名挑引擎)。`BpuRunner` 是板上才用的小类:输入 layout/dtype 取决于 `.bin` 的 `hb_mapper` 编译配置,需上板核对。
- **格式开关 `MOSS_VISION_MODEL_FORMAT`(`onnx` 默认 / `bin`)。** 同一 stem 解析成 `<stem>.<fmt>`、URL 拼成 `<TOS>/<fmt>/<stem>.<fmt>`。**非法值(打错字如 `binn`)会 warning 告警并回退 onnx**,不再静默吞掉。不用自动探测,显式一个变量最直白。
- **`ensure_model` 不校验文件大小。** `.part` 原子 rename 已保证「下载完整才落地」(截断会抛异常、tmp 不 rename),再比对字节数是多余;且 `.bin` 本来也没有确切字节数。本地有文件即用,缺了才下。
- **手势模型一并纳入自动下载**;**删除 `vision_convert`(ultralytics)extra 与 `scripts/convert_gesture_model.py`**(模型已托管,不再需要本地 `.pt→.onnx` 转换)。

**待办(上板用 BPU 时):** ① 转好三个 `.bin` 上传 TOS `/bin/`;② 在板上核对 `BpuRunner` 的输入 layout/dtype(对齐 `hb_mapper` 编译配置)、必要时补 BPU 专属预处理;③ 设 `MOSS_VISION_MODEL_FORMAT=bin` 整链即切到 BPU(face/gesture backend 一行不用改)。

### 2026-06-28 — 人脸 Mac 链路打通:双 backend 并存 + 工厂 + 模型自动下载(精度已验证)

把 blocker #1 的人脸选型从「纸面方案」落成 Mac 上可跑、可验证的代码。**未替换 insightface**——两 backend 并存,经 `MOSS_FACE_BACKEND` 切换(默认 `insightface`,Mac 现状零变化)。

**关键设计(对 06-27 选型条目的修正/落地):**
- **不替换、不清库、不改离线注册脚本。** 两 backend 各用独立 known_faces 文件(`known_faces.json` 512d insightface / `known_faces_yolo_mobileface.json` yolo),维度不同互不污染,切 backend 即切库。`FaceRecognizer.__init__` 加 `known_faces_filename` 参数(默认值保持现状),`match()` 纯 cosine 与维度无关,未动。
- **工厂收敛判断:** `backends/` 拆成 `face/` + `gesture/` 子包;`create_face_backend(model_dir, kind, logger) -> (backend, known_faces_filename)` 用注册表(`kind→builder`)替代 if/else,channel.py 不再 hardcode 分支。新增 backend 只注册一个 builder。`FaceBackend` Protocol 已转 ABC。
- **模型自动下载:** `_MODEL_DOWNLOADS` 注册 `文件名→(URL, 预期字节数)`;`_ensure_model_file` 在 `load()` 时按需下载到 `assets/vision_models/`、校验字节数、`.part` 原子落地;离线/失败 catch 成 warning + 优雅降级(链路不崩)。`.onnx` 已 gitignore,不进库。

**偏离原计划(经典 MobileFaceNet 128d → w600k_mbf 512d),理由:**
| 模型 | 来源 | 校验 |
|------|------|------|
| 检测 `yolov5n-face.onnx` (11MB) | clibdev/yolov5-face 1.0.0 | 输出 `[1,25200,16]` ✅ 对上 `_parse` 16 列 `[cx,cy,w,h,obj,5*(x,y),cls]` |
| 识别 `w600k_mbf.onnx` (13.6MB) | yakhyo/face-reidentification v0.0.1 | 输入 `[_,3,112,112]`、输出 `[1,512]` ✅ |

原计划用经典 128d MobileFaceNet,实际选了 InsightFace 的 **MobileFaceNet(w600k_mbf,WebFace600K 训练,512d)**——同属 MobileFaceNet 架构(轻量、纯 Conv、ARM/BPU 友好),但有现成且验证可用的 ONNX,精度更高,且 backend **不写死维度**(从输出 shape 读),想换回 128d 经典款只改文件名+URL。预处理 `(x-127.5)/127.5` 与 InsightFace 系一致。

**精度数据(真实人脸 front/left/right,同人不同姿态):** 全检出 conf~0.88,512d embedding ‖v‖=1.0,genuine cosine **0.51~0.64**,远高于 `FaceRecognizer` 阈值 0.45 → Mac 链路确实在识别。CoreML EP 生效。侧脸(front-right 0.51)如选型预估有退化但仍可分。

**待办:** 上板时检测 `.onnx → PTQ → .bin` 走 BPU、识别留 CPU onnxruntime;在线录入建 yolo 库;`scripts/compare_face_backends.py` 在更大数据集上跑 EER 对比。

### 2026-06-28 — 手势识别转向「静态手型」:MediaPipe(Mac) + HaGRID YOLOv10n(板上)

**核心转向:不再判定"挥手"动态动作,改识别静态手型。** 挥手本质就是 Open_Palm,手型已涵盖;静态单帧检测远比"攒关键点序列 → 时序分类"简单、稳、好部署,且无需自采训练数据。`GestureBackend.detect()` 返回值随之从 `bool` 改为 `str | None`(手型名,小写如 `open_palm`)。

两阶段、同一套对外手型词表(`open_palm`/`thumb_up`/`thumb_down`/`victory`/`pointing_up`/`closed_fist`/`iloveyou`),两 backend 经 `MOSS_GESTURE_BACKEND` 切换、对 perceiver/waken 表现一致:

| 阶段 | backend | 模型 | 说明 |
|------|---------|------|------|
| Mac(默认 `mediapipe`) | `MediaPipeGestureBackend` | `gesture_recognizer.task` | 官方现成,7 静态手型,零训练,已落地 |
| 板上(`yolo`) | `YoloGestureBackend` | HaGRIDv2 `YOLOv10n_gestures`(34 类) | 纯 onnxruntime,`.pt→.onnx→.bin`,Mac CoreML/CPU、板上 BPU |

**为何 HaGRID YOLOv10n:**
- HaGRID = SberDevices 开源手势数据集(数据);YOLOv10 = 清华 NMS-free 检测架构。HaGRIDv2 直接提供预训练 `YOLOv10n/x_gestures.pt`,零训练拿来即用,与人脸用 YOLOv5-face 同思路。
- 选 n 不选 x:88.2 vs 89.4 mAP 仅差 1.2,算力差约一个量级,嵌入式不值。
- NMS-free:输出 `[1,300,6]` 已按 score 降序,省掉 CPU 端 NMS 后处理。
- 检测对 INT8 量化不敏感,PTQ 上 BPU 无风险;与 YOLOv5-face 两个独立检测器并跑,10 TOPS 余量足,瓶颈在 CPU 后处理(错帧/降帧缓解)。

**实现要点(本期已完成 Mac 侧 + 板上 backend 代码,未上板验证):**
- 模型 `yolov10n_gestures.onnx` 托管在 TOS、缺失时经 `model_store` 自动下载(见 06-28「视觉模型下载集中化」);早期的 `scripts/convert_gesture_model.py` + `vision_convert`(ultralytics)extra 已删除。
- `framework/vision/backends/gesture/yolo_gesture_backend.py`:纯 onnxruntime,letterbox→640→推理→解析 NMS-free 输出→HaGRID 34 类映射到统一词表,连续帧确认 + 每手型冷却防抖(与 MediaPipe backend 一致)。
- `MOSS_GESTURE_BACKEND` 环境变量 + `create_gesture_backend` 工厂(仿 `MOSS_FACE_BACKEND`)。
- HaGRID 映射:`palm/stop/stop_inverted→open_palm`、`like→thumb_up`、`dislike→thumb_down`、`peace/peace_inverted→victory`、`one→pointing_up`、`fist→closed_fist`、`rock≈iloveyou`(🤘 近似 🤟,仅差拇指),其余类不触发。

**待办:** 端到端硬件验证(`MOSS_GESTURE_BACKEND=yolo`,真机比手型确认发 `gesture_*` signal);上板时 `.onnx → hb_mapper PTQ → .bin`。

### 2026-06-27 — Reachy Mini Lite 启动绕过人工验证通过

通过软件方案绕过 Reachy Mini Lite 官方 control app，直连底层控制 API 初始化电机总线，人工验证可正常启动并控制机器人。

**已知遗留问题**: 音频输出模块存在初始化延迟，启动后立即说话无音频输出，需等待模块就绪。根因待查。

### 2026-06-27 — 视觉模型与主链路解耦(为板上验证整体链路)

为先在 RDK X5 上打通「音频对话 + 机器人控制」整体链路、绕过 blocker #1/#2 的视觉模型，做了如下解耦:

- **运行时开关**:`channel.py` 新增 `_vision_models_enabled()`,读环境变量 `MOSS_VISION_MODELS_ENABLED`(默认 `1` 开启)。关闭时不构造 `Perceiver` / `HeadTracker`,`face_perceiver=None`,整条视觉链路按既有逻辑优雅降级。**仅人脸识别(insightface)+ 手势识别(mediapipe)两个模型受控**;原始摄像头帧(`FrameSource`)不受影响,始终可用。
- **去 IoC 化**:删除 `src/moss_in_reachy_mini/vision/providers.py` 及 7 个 mode 的 `InsightFaceBackendProvider`/`MediaPipeWaveBackendProvider` 注册。backend 改为在 `channel.py` 内按开关惰性 import + 直接构造。
- **杜绝传递性 import**:`framework/vision/__init__.py` 与 `moss_in_reachy_mini/camera/__init__.py` 不再 import `onnx_config`(`create_session_options` 未被任何处调用),使 import 这两个常驻包不再触发 `import onnxruntime`。该函数已无任何引用,`onnx_config.py` 整文件删除。
- **依赖拆分**:`pyproject.toml` 把 `insightface`/`onnxruntime`/`mediapipe` 从 `reachy_mini` extra 拆到新的 `vision_dev` extra(原名 `vision_model`,06-28 改名以区分板上 BPU 栈;适用 Mac/Windows/Linux 开发机);`reachy_mini` 显式加入 `opencv-python`(perceiver/frame_source 即便关模型也 import cv2)。板上视觉依赖另立 `vision_bpu`(`hobot_dnn` BPU + `onnxruntime` CPU 识别);`hobot_dnn` 不在 PyPI,随 RDK 系统镜像预装,登记仅作意图记录。

**安装命令**:
- 开发机/笔记本(全功能,含视觉模型):`uv sync --all-extras`(README 现有命令,行为不变)
- 开发板(无视觉模型,缺 ARM wheel 时):`uv sync --extra reachy_mini`,并运行时设 `MOSS_VISION_MODELS_ENABLED=0`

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
2. **零新依赖**:手势 YOLOv10n 已依赖 onnxruntime,MobileFaceNet 仅 1M 参数,纯 Conv 算子
3. **精度够**:正脸 LFW ~99.5%,与 ArcFace 差 0.3%,侧脸场景差 5-6%,但对机器人正面交互够用
4. **ArcFace BPU 无望**:截至 2026-06,社区无人走通 embedding 模型 INT8 量化,是类问题非个案

**替换范围:**
- `FaceBackend.detect_faces()` 不变,内部换 YOLO-face(BPU) + 对齐裁切
- `FaceRecognizer.match()` 不变,MobileFaceNet 输出的 128d embedding 直接喂入
- `known_faces.json` 需重新注册(embedding 维度从 512→128,空间不同)

**YOLO-face 注意:** RDK Model Zoo 无专门的 face `.bin`,需用通用 YOLO 检测混出人脸 bbox,或自行转换 YOLOv5-face ONNX→`.bin`(检测对量化不敏感,PTQ 无风险)。