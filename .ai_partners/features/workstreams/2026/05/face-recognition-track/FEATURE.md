---
created: 2026-05-26
depends: []
description: 人脸识别与追踪模块的 bug 修复与稳定性改进
milestone: null
priority: P2
status: in-progress
title: Face Recognition Track
updated: '2026-05-29'
---

# Face Recognition Track

## Motivation

MOSS 升级后，人脸识别和追踪模块的初始化链路中缺失了 Storage 注入，导致已知人脸数据无法持久化。同时平滑滤波器存在每帧重建的问题，导致头部追踪抖动。另外发现若干代码质量问题：死代码、ImageCache 未清理、无锁读取。

## Key Decisions

- **Storage 位置**：已知人脸数据（`known_faces.json`）使用 `ws.configs().sub_storage("face_recognizer")`，与 drawer.py 测试脚本中的路径约定一致（configs 而非 runtime），因为人脸库是配置级数据而非运行时临时数据。
- **SmoothFilter 生命周期**：应为整个 `run()` 循环共享而非每帧重建，否则速度估计和 EMA 平滑完全失效。改为在 `__init__` 中创建为 `self._smooth_filter`。

## 修复项

| # | 文件 | 问题 | 变更 |
|---|------|------|------|
| 1 | `.moss_ws/apps/body/reachy_mini/main.py:54` | `FaceRecognizer()` 未注入 Storage，人脸数据不持久化 | 传入 `ws.configs().sub_storage("face_recognizer")` |
| 2 | `components/head_tracker.py:37` | `SmoothFilter` 在 `run()` 循环内每帧新建，平滑失效 | 移到 `__init__` 中创建为实例属性 |
| 3 | `camera/face_recognizer.py:117-119` | `_recognize_with_img` 裁剪人脸但不使用 | 删除死代码，直接用 `face.normed_embedding` |
| 4 | `camera/face_recognizer.py:71` | `get_face_positions` 主检测循环未清理 ImageCache | 每次检测后调用 `image.ImageCache.data.clear()` |
| 5 | `camera/camera_worker.py:243` | `self.target_track_name` 裸读，与 121 行加锁读取不一致 | 改用已加锁捕获的 `_tracking_now` |
| 6 | `moss.py` | MOSS 升级时遗漏移植 `start_enrolling` 命令 | 注册 `start_enrolling(user_name)` 命令，设置 `target_name` 后切到 enrolling 状态 |
| 7 | `moss.py:123` | `start_enrolling` 用 `runtime.execute_command("switch_state")` 导致死锁 | 改为直接调用 `runtime.switch_state("enrolling")`，与 `bootstrap()` 一致 |
| 8 | `state/enrolling.py` | `_speak()` 只写日志，录入流程无语音引导 | `on_startup` 从容器获取 `TTS`/`StreamAudioPlayer` 并启动；`_speak()` 走 VolcengineTTS → ReachyMiniStreamPlayer → AudioMixer 完整链路 |

## Rejected Alternatives

- **Storage 放 runtime 而非 configs**：人脸库是持久配置数据，不是每次运行产生的临时数据，放 configs 语义上更正确。且 `drawer.py` 和 `train_face.py` 已有先例使用 `configs/face_recognizer` 路径。
