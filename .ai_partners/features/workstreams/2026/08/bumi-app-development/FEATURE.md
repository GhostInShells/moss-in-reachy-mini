---
created: 2026-08-10
depends: []
description: Bumi 人形机器人(21DOF)躯体控制 app 开发。主线走 HighController 高层动作, 失能调试优先,按需使能验证动作,从浅到深:遥测→动作→行走→MOSS
  集成→示教→感知。
milestone: Bumi 真机可用(吊架动作 + 遥测 + 流式语音)
priority: P1
status: in-progress
status_note: app 骨架完成:bumi channel(遥测起步 health/mode/joints/imu/battery)+ disabled
  默认态 + SDK 优雅降级 + 自带 docs(纯文字版厂商指南)
title: Bumi App Development
updated: '2026-08-10'
---

# Bumi App Development

> Use `moss features set-status bumi-app-development <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

给 Bumi 人形机器人(Noetix,21 自由度)做 MOSS 躯体控制 app,目标效果对齐 reachy_mini:
自然语言 → CTML → `bodies/bumi` 命令 → 真机动作/语音。

与 reachy_mini(躯干+头部)本质差异:**Bumi 是整机人形,会走路、会摔倒**。
因此安全语义(保护模式、边沿触发、开机仪式、吊架调试)是全新维度,是本次开发的第一优先级。
此外 Bumi **无头部自由度**(21DOF 里没有脖子关节),视觉追踪要靠腰 yaw + 整机转向。

**权威开发指南: `.moss_ws/apps/bodies/bumi/docs/Bumi 综合使用文档.md`**(厂商手册,本文件是 reverse index)。
**Ghost CTML 可靠性教训: `.moss_ws/apps/bodies/bumi/docs/ghost_ctml_precheck_required.md`**(text__/chunks__ 里的尖括号会触发 INTERPRET_ERROR,语音文本一律 CDATA 包裹)。

## 一、SDK 架构速览

- **通信**: DDS (CycloneDDS 0.11.0),C/S 架构,运控板 → 客户端 **500Hz** 下发指令并持续回传状态。
- **算力板** (二开,你的程序跑在这): NVIDIA Jetson Orin,**192.168.55.101**,用户 `noetix` / 密码 `bumi`。
- **运控板** (黑盒,不开放): RK3576,**192.168.55.102**,原厂运控算法,走路/平衡/跌倒保护都在这里。
- **两层开发权限**:

| | HighController(主线) | LowController(仅 EDU) |
|---|---|---|
| 控制粒度 | 高层动作(走/挥手/跳舞/示教) | 电机级 21 关节 pos/vel/tau/kp/kd |
| 难度 | 低,等于调"动作遥控器" | 高,自研运控 + 强化学习 sim2real |
| 频率 | 500Hz | 500Hz |

- **HighController 接口**(就 6 个): `init()` / `publish_cmd(x,y,z,action,index)` / `get_mode()` / `get_joint_state()` / `get_imu_data()` / `get_robot_bms_data()`。
- **SDK**: C++ + Python(pybind),GitHub `Noetix-Robotics/noetix_sdk_bumi`;`./build.sh` 产出 `highcontrol_py` / `lowcontrol_py`。
- **相机**: EDU 版 Realsense D435i **直接接算力板**,librealsense 直接访问。
- **扬声器/麦克风**: 标配,但 **SDK 无音频接口**(github 已确认)。走算力板 Linux 音频 + MOSS TTS,见 `bumi-streaming-audio` 工作流。

### HighController 关键语义

- `publish_cmd(x, y, z, action, index)`:`x/y/z` 归一化 [-1,1],仅 WALK 等模式生效;`action` 是 ControlCmd 枚举(切换模式);`index` 用于示教文件索引。
- **ControlCmd**: `WALK` / `SWING`(挥手) / `SHAKE`(握手) / `CHEER`(欢呼) / `RUN`(预留) / `START`(使能/失能) / `SWITCH`(准备) / `STARTTEACH` / `SAVETEACH` / `PLAYTEACH` / `DANCE/DANCE1/DANCE2` / `FALLTOSTAND` / `STANDTOFALL` / `TEAR`(擦眼泪) / `DEFAULT`(空)。
- **`get_mode()` workmode 关键值**: 0 使能 / 1 准备 / 2 走路 / 5 舞蹈 / 8 打招呼 / 9 握手 / 10 欢呼 / 11 开始示教 / 23 播放示教 / **26 保护模式** / 27 倒地起身 / 28 起身倒地 / **30 失能** / 31/32 舞蹈 / 33 擦眼泪。

### 关节电机(21 个,ID 0~20)

| ID | 名称 | 部位 | 扭矩 | 弧度范围 |
|---|---|---|---|---|
| 0-3 | arm_l1~l4_joint | 左臂肩pitch/肩roll/上臂yaw/肘pitch | 5 N·m | ±2.36 等 |
| 4-9 | leg_l1~l6_joint | 左腿 6DOF | 60/15/30 N·m | 膝 0~2.24 |
| 10-13 | arm_r1~r4_joint | 右臂 | 5 N·m | |
| 14-19 | leg_r1~r6_joint | 右腿 | 60/15/30 N·m | |
| 20 | waist_1_joint | 腰yaw | 27 N·m | ±1.57 |

> 详细限位表见厂商文档「关节电机信息」小节,LowController 下发必须严格遵守弧度范围。

## 二、安全红线(第一优先级,刻进脑子里)

1. **动作指令边沿触发,不能循环下发。** `PLAYTEACH`/`SWING` 等只发一次,之后持续发 `DEFAULT`;每帧重发会打断动作,表现为"卡住、无反应"。厂商文档原话:"动作类指令要边沿触发,不能在控制循环里持续下发。"
2. **`publish_cmd` 两次调用间隔 ≥2ms**,否则机器人响应不过来。
3. **`START` 是翻转语义(最易踩坑)**: `workmode==30`(失能)发 START → 使能;`workmode!=30` 发 START → **立刻失能**。在已使能时再发"使能"会把机器人放倒。
4. **保护模式(26)不可覆盖**: 站立控制策略下 IMU 检测到失稳会强制切保护模式,全身关节失能,终止策略,阻断后续指令,最高优先级。上层必须检测到 26 并走恢复流程。
5. **模式切换遵循《运控状态切换流程图》**,不随意跳模式(文档附图,文字版见 workmode 表)。
6. **开机仪式**: 开机后自动进入全身使能模式,所有关节自动运动至零位。前提:机器人**正面朝上平躺**在平坦地面、四肢自然摆放、周边 3m×3m 无杂物。**姿势/限位不对会烧电机。**
7. **调试全程吊架。** 厂商文档明确:"调试过程中,请全程使用机器人吊架,以免错误程序失控造成损失。"
8. **行走步态禁止将机器人拎起双脚悬空**(运控无法在所有情况识别离地,可能持续输出扭矩损坏关节)。
9. **`STARTTEACH` 时序**: 每步之间必须 sleep 等运控执行完,防止被下条命令打断(`STARTTEACH → sleep(录制) → SAVETEACH(index) → sleep(等保存) → PLAYTEACH(index)`)。
10. **喇叭/麦克风待真机确认是否接算力板**;若喇叭不在算力板上(标准版),语音走外挂方案。

## 三、开发路线(从浅到深,调试模式优先)

> 当前真机已在手,优先走**失能模式(workmode 30)调试**(低电耗/低风险);需要验证动作/运动时按需使能,并保持吊架保护。

- **阶段 0 — 环境与信任**: SSH 上算力板 → 编译 SDK → 吊架跑官方 `test_high.py` 验证 DDS 链路。
- **阶段 1 — 遥测层(优先失能,不使能电机)**: 只读程序打印 `get_mode/joint_state/imu/bms`;失能状态下**用手推关节**看 pos 变化,校准电机 ID / 弧度 / 正负号方向。**符号约定以真机实测为准,不信文档**(文档 y 方向描述自相矛盾)。
- **阶段 2 — HighController 动作层(吊架)**: 每个出厂动作封装成"边沿触发 + 模式确认"的安全函数:`publish_cmd(...) → 轮询 get_mode 确认进入目标模式 → 持续 DEFAULT`。
- **阶段 3 — 行走控制**: WALK 模式 x/y/z 速度;复用 g1_sim 语义层(`forward/backward/left/right/move(vx,vy,vyaw)/stop`);安全停车三件套(stop + 超时自动停 + 保护模式检测)。
- **阶段 4 — MOSS 集成**: `bodies/bumi` app 的 StatefulChannel,把 workmode 映射为 MOSS 状态(失能/使能/准备/行走/动作/保护);命令命名沿用 g1_sim 语义约定,为 `body-router-app` 契约铺垫。
- **阶段 5 — 示教(教学场景价值最高)**: STARTTEACH/SAVETEACH/PLAYTEACH,让 Bumi 学会老师指定的手势。
- **阶段 6 — 感知**: D435i + IMU;**无头部自由度**,look_at 靠腰 yaw + 整机转向。
- **阶段 7 — LowController(EDU,可选,研究级)**: 电机级 500Hz + RL sim2real(policy.onnx 跑步策略示例),训练框架 `noetix_bumi_lab`。**不作为主线。**

## 四、与 MOSS 复用资产

- **g1_sim 语义层**: `prepare/recover/stand/forward/backward/move(vx,vy,vyaw)/stop` 高层语义 + 自然语言约定("一直往前走"→`go_forward()`),与 Bumi WALK 的 x/y/z **同构**,直接搬运。
- **reachy_mini 架构**: StatefulChannel 状态机、Matrix 装配、`VOICE_MOTION_CTML` 语音+动作编排模板、音频管线(mixer/player 见 `bumi-streaming-audio`)。
- **MOSS app 约定**: `apps/<group>/<name>/` + APP.md frontmatter + `moss apps create` 脚手架。

## Design Index

- 权威开发指南: `.moss_ws/apps/bodies/bumi/docs/Bumi 综合使用文档.md`
- Ghost CTML 可靠性教训: `.moss_ws/apps/bodies/bumi/docs/ghost_ctml_precheck_required.md`
- 音频开发工作流: `.ai_partners/features/workstreams/2026/08/bumi-streaming-audio/`
- 通用命令面/router: `.ai_partners/features/workstreams/2026/08/body-router-app/`
- 开发讨论记录: `discuss/`(本目录)

## Key Decisions

- **K1(主线)**: 只走 HighController。LowController 是研究级深水区,等 HighController 链路跑顺、安全习惯建立后再评估。
- **K2(调试模式)**: 开发优先失能调试,按需短时使能验证动作/运动(吊架保护)。真机 session 节奏 = 开机(必经一次自动使能回零)→ START 回失能 → 优先只读调试 → 需要测动作才短时使能。
- **K3(音频)**: Bumi SDK 无音频接口。扬声器走算力板 Linux 音频(sounddevice)+ MOSS 现成 TTS 管线,复用 reachy mixer/player 移植。详见 `bumi-streaming-audio`。
- **K4(命令命名)**: 命令面命名跟随 g1_sim 语义约定,为 `body-router-app` 的通用契约铺路;但 router 契约定稿前,**每稳定一个命令就进入契约草稿**(能力驱动,防过度抽象)。
- **K5(传感器标定)**: 关节 ID/弧度/正负号以真机遥测实测为准,厂商文档仅作参考。

## Implementation Notes

- **开机成本**: 每次真机 session 都绕不开一次自动全身使能回零,这是固定成本,不能跳过。
- **START 翻转**: 用"发送前先 `get_mode()` 确认当前状态"的方式防护,不要把"使能"当成无条件命令。
- **Python 签名不一致**: 厂商 Python 示例 `publish_cmd(0, 0, ControlCmd.STARTTEACH, 0)` 只有 4 参,与 C++ 5 参签名对不上,需在真机上实测确认。
- **CTML 可靠性**: `bodies/bumi` 的语音文本输出(text__/chunks__)一律 CDATA 包裹,动作指令只走 channel 调用,绝不嵌进文本内容。
- **git 提交纪律**: 含代码变更的提交必须同步更新本 FEATURE.md 的 `updated` / Key Decisions / status_note。