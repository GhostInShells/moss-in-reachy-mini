# Reachy Mini 在 MOSS 蝴蝶架构中的位置

[English](ARCHITECTURE.md) · 简体中文

![MOSS 蝴蝶架构与 Reachy Mini Node](../assets/architecture/moss-reachy-butterfly.zh-CN.png)

[查看完整大图](../assets/architecture/moss-reachy-butterfly.zh-CN.png)

蝴蝶的**左翼 Mindflow**接收感知并仲裁注意力，中间的 **MOSS Ghost** 思考并表达意图，
**右翼 Shell**流式解释 CTML。Matrix 把这些框架能力与独立运行的 Cell 连接起来。

**当前仓库实现的是 Reachy Mini 躯体 Cell，以及 Host 侧的机器人麦克风适配器。**
Ghost、Mindflow、Shell 使用官方 MOSS 框架；本仓库没有另造一套模型运行时。
可选 `.moss/` 工作区提供内置 Ghost 和 Host 配置，身体也可以接到外部兼容 Host。

## MOSS 如何调用 Reachy Mini

1. `NODE.md` 声明身体节点，`main.py` 通过 `Matrix.discover().run(main)` 进入运行时。
2. 硬件运行时组装一个根通道和并列的 `vision`、`body`、`sound`，再调用 `matrix.provide_channel(root)`。
3. 内置 Host 在 mode 中挂载 `build_matrix_channel()`，把已接纳节点的能力通过代理投影到 Host 通道树。
4. MOSS Ghost 看到 Python 风格的命令接口，输出 CTML；Shell 流式解释并通过 Matrix 路由到节点。
5. 节点调用 Python 命令，再经 SDK/daemon 操作机器人；命令结果、图像或错误沿原路径返回，进入后续观察。

内置 Host 常见别名下的调用形式：

```xml
<matrix.mesh.bodies_reachy_mini.vision:look/>
<matrix.mesh.bodies_reachy_mini.body:emoji emoji="😊"/>
<matrix.mesh.bodies_reachy_mini.body:head_move yaw="8" duration="1"/>
<matrix.mesh.bodies_reachy_mini.sound:set_volume level="20"/>
<matrix.mesh.bodies_reachy_mini:say>你好，我是 MOSS Ghost。</matrix.mesh.bodies_reachy_mini:say>
```

以上是调用示例，本次绘图没有执行这些动作。外部 Host 应从当前 mesh 树解析真实别名，
不能假设总叫 `bodies_reachy_mini`。`say`/`mute` 仅在节点启用 TTS 时存在。
两端 network/scope 必须一致，Host 要挂载 mesh 投影，节点需被接纳且命令面已就绪。

```mermaid
sequenceDiagram
    participant G as MOSS Ghost
    participant S as Host Shell / CTML
    participant M as Matrix 通道代理
    participant N as Reachy Mini Node
    participant H as SDK / daemon / 机器人
    G->>S: 流式输出 body:emoji CTML
    S->>M: 按真实节点别名解析命令
    M->>N: 分发身体动作
    N->>N: 取消并等待空闲追踪退出
    N->>H: 头部回正
    N->>H: 执行指定动作
    H-->>N: 动作调用完成
    N->>N: 恢复空闲追踪策略
    N-->>M: 命令结果或错误
    M-->>S: 返回执行结果
    S-->>G: 供后续观察使用
```

## 左翼收到的究竟是什么

| 输入 | 实际路径 | 边界 |
| --- | --- | --- |
| 板载麦克风 | `BodyMicCapture` → `audio/pcm/reachy_mini` 上的 PCM v2 → `ReachyStreamCapture` → 官方 HostListener | 节点负责采集；Host 负责 ASR、轮次判断与监听信号 |
| 相机状态 / 在场信息 | Perceiver 快照 → `vision.named_notices` → Host 通道上下文 | 这是摘要，不是图像，也不代表主动发布了视觉 impulse |
| 摄像头图像 | Ghost 调用 `vision:look` → `CommandTaskResult(observe=True)` 返回近期标注图像 | 按需取图，超过 3 秒的旧帧不会发送 |
| 命令完成 / 错误 | 节点通道 → Matrix 代理 → Host Shell / 观察路径 | 结果不是新的直接传感器输入，也不保证立刻触发一轮模型推理 |
| 本地就绪状态 | `node_presence` 参数；根 `status` 检查 daemon 健康 | Presence 本身不证明远端命令已经同步 |

摄像头不会被连续推送给模型。MJPEG 是独立的预览/媒体入口。
本地人脸检测与空闲追踪也不需要 MOSS Ghost 对每一帧进行推理。

语音识别需启用 Host 的监听入口并配置 ASR Provider；节点采集、发布 PCM 本身不需要 ASR 凭证。

## 架构对应到哪些文件

| 模块 | 在架构里的职责 |
| --- | --- |
| [NODE.md](../NODE.md)、[main.py](../main.py)、[entrypoint.py](../src/reachy_node/entrypoint.py) | 节点发现、入口、仿真状态和根健康检查 |
| [runtime.py](../src/reachy_node/runtime.py)、[moss.py](../src/reachy_node/moss.py) | 资源生命周期、PCM 发布、通道组装和 Matrix 暴露 |
| [HOST/channels.py](../.moss/modes/default/src/HOST/channels.py) | Host 侧 Matrix 与 mesh 通道投影 |
| [HOST/providers/default.py](../.moss/modes/default/src/HOST/providers/default.py)、[stream_capture.py](../src/reachy_node/audio/stream_capture.py) | 把真实机器人 PCM 接为官方 HostListener 的输入源 |
| [vision.py](../src/reachy_node/components/vision.py)、[perceiver.py](../src/reachy_node/vision/perceiver.py) | 相机快照、在场提示、本地/外部检测 |
| [waken.py](../src/reachy_node/state/waken.py)、[head.py](../src/reachy_node/components/head.py)、[head_tracker.py](../src/reachy_node/components/head_tracker.py) | 身体动作、默认空闲追踪、电机互斥与恢复 |
| [sound.py](../src/reachy_node/components/sound.py)、[audio/](../src/reachy_node/audio) | 音频播放、混音、机器人扬声器/采集适配 |
| [thinking.py](../src/reachy_node/integration/thinking.py) | 可选的兼容 Host 思考事件，用于本地姿态反馈；不是模型推理引擎 |

`sound` 控制播放与音量；麦克风是节点运行时的数据流，不在 Sound Channel 里重复做 ASR。
根通道 `say` 使用节点本地的 TTS 与播放器，不把机器人语音输出迁移到外部 Host。

## 蝴蝶之下还有一个本地控制环

唤醒后空闲追踪可见人脸。身体动作先取得共享电机锁，取消并等待追踪退出、回正、执行动作，
最后恢复空闲策略。队列和互斥锁已表达执行状态，不需要增加供模型切换的 `running` 状态。
详见[通道与动作控制](CHANNELS.md)。

不同兄弟能力可以独立推进，但仍遵循 MOSS 的父子占用与命令队列规则。
先发根 `say` 可能让后续子通道动作排队；先分发身体动作，则可以与后来的说话重叠。
架构图不表示多个控制器可以同时任意写同一组电机。

## 图的含义与来源

左右两个 Node 标签表示**同一个躯体 Cell 的输入侧与输出侧**，不是两个节点进程。
中间的真实 Reachy Mini 形象关联两侧路径；上方的 MOSS Ghost 是逻辑推理中枢，
不表示模型必须部署在机器人内部。左边回传感知，右边驱动动作；机器人侧接口是 SDK/daemon，
Node 与 Host 之间的传输则通过 Matrix。

新版总览使用内置图像模型生成，再对照当前代码核对接线与标注；完整提示词见
[图像制作记录](../assets/architecture/IMAGEGEN_PROMPTS.md)。上文的调用时序和源码对应表
保留为更精确的实现说明。本轮视觉更新没有改变机器人运行代码。

蝴蝶概念依据 [MOSS Beta3](https://github.com/GhostInShells/MOSShell/blob/v0.1.0-beta3/README.md)，
与当前固定的 `ghoshell-moss==0.1.0b3` 对应，没有复制参考截图中的人物照片。
