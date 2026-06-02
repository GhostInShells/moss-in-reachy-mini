# Face Enrollment App

## 架构

- `FaceEnrollmentService` (src/moss_in_reachy_mini/face_enrollment/service.py) — 纯业务逻辑，不依赖 MOSS 框架
- `face_enrollment_chan` (src/moss_in_reachy_mini/face_enrollment/channel.py) — Channel 定义，暴露原子命令给 Ghost
- `main.py` — App 入口，提供 channel 给 Matrix

## 当前运行模式

face_enrollment channel 由 `body/reachy_mini` app 在进程内挂载（共享 FacePerceiver/FaceRecognizer），而非作为独立进程运行。`main.py` 保留为未来独立部署入口。

## 命令

| 命令 | 描述 |
|------|------|
| `capture_frame(name, pose)` | 采集一帧人脸图像（pose: front/left/right）|
| `train(name)` | 用已采集图像训练人脸模型 |
| `verify(name)` | 验证能否识别指定用户 |
| `cancel_enrollment(name)` | 清理录入数据 |

## Ghost Prompt 约定

Ghost 负责编排录入流程：询问名字 → 引导 pose → capture_frame → train → verify。引导语和交互风格由 Ghost prompt 定义，不在 channel 代码中。
