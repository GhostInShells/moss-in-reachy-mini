# capture 层与 macOS VPIO(议题 5 定稿, 2026-07-19)

> 本文记录结论**和看懂结论所需的背景**。读完不应该需要再问"为什么"。

## 0. 这个议题在说什么

capture 层就是"把麦克风里的声音弄进系统"的那部分:打开某个麦克风持续读声音 →
过静音闸门(按了静音,声音在这里被扔掉,不进系统)→ 发布上总线给识别进程用。
它不认字、不懂对话,是纯拾音员。本议题定四件事:①source 的发布方式;
②AEC Swift 工具怎么跟 Python 通信;③一个必须实测的风险;④设备热插拔怎么办。

## 1. 背景:现状哪些是对的(平移即可)

现行 `audio_capture/main.py`(2026-07 已收敛):

- 采集用框架 `MiniAudioCaptureSource`,项目子类 `_DeviceSelectingCaptureSource`
  修了框架选设备的 bug(框架调了不存在的 API 必然退回系统默认;子类按名字
  子串匹配显式选设备,默认 "reachy mini audio",避免 USB 麦冷启动吐静音)。
- 闸门在源头:`_GatedRoleAudioTransport.pub_pcm` 查 `gate.is_open`
  (GIL 原子 bool 读,无锁),静音 = 帧在采集线程直接丢弃,总线零流量。
- mic_key 热键(PTT)已并入采集进程。
- role 后缀流隔离(primary/ambient),role 级 env 覆盖全局 env。

以上全部保留,迁入 `hearing/capture/` 是平移不是重写。
(议题2 已定:audio_capture 纯化为电脑外设采集器,不 import reachy_mini;
瑞奇板载麦 ambient 发布权归 host cell。)

## 2. 结论①:AudioSource 保持推模式(直接经 transport 发布)

**source 拿到声音后直接经 RoleAudioTransport 发布上总线**——这是 MOSS 系统
提供的原生推流能力,照用。gate 维持"transport 包装"形态(发布前查开关)。

曾考虑的拉模式(source 只实现 `read()`,外层循环来取再发布)被否:
理由是"source 不认识总线、便于测试",但代价是给每个源垫一层队列缓冲,
为解耦而解耦。VPIO 源同样是"开线程读管道 → pub_pcm",与 miniaudio 源
(采集回调 → pub_pcm)天然同构,推模式下契约照样统一。

AudioSource(ABC) 契约:start(transport)/stop + 自报格式(格式进 chunk meta
三键 rate/channels/dtype,议题2 定稿,各源发原生采样率)。

## 3. 结论②:VPIO 经 PyObjC 直驱 AVAudioEngine(无 Swift 子进程)

背景:MacBook 内置麦会把自己扬声器放的声音录进去(机器人听见自己说话)。
macOS 系统自带"会议模式"消回声(AVAudioEngine VPIO)。

实现方案:**PyObjC(AVFoundation)直接在 Python 进程内调 AVAudioEngine**,
无需 Swift 子进程、无管道、无进程管理。依赖 `pyobjc-framework-AVFoundation`
(macOS only,已加入 `pyproject.toml` dependencies)。

关键设计:

- **input + output 双开 VPIO**:两个 node 都 `setVoiceProcessingEnabled(true)`,
  任一为 false 则 AEC 不生效。output node 仅用于让引擎感知系统播放的参考信号,
  不需要手动 connect 音频链路——VPIO 内部自动路由。
- **CoreAudio 实时线程 → asyncio 队列**:tap callback 在 CoreAudio 实时线程
  回调,通过 `call_soon_threadsafe` 投递 float32 PCM 到 asyncio Queue,
  pump 协程消费并做重采样(48k→16k int16,scipy resample_poly)、
  声道选择(多声道时按 RMS 选最佳通道)、pack_chunk_v2 打包后经 transport 发布。
- **声道模式**:环境变量 `VPIO_CHANNEL_MODE` 控制多声道策略:
  `best`(默认,按 RMS 选最大声道)、`mix`(声道平均)、`0`(强制 channel 0)。
- **看门狗 + 自动重启**:监控帧到达间隔,超过阈值(默认 2.5s)报 stall;超过
  重启阈值(默认 8s)自动重启 AVAudioEngine,含冷却期防抖。

源文件:`sources/vpio_capture.py`(VPIOCaptureSource, ~400 行),实现
AudioSource ABC。无编译步骤、无缓存目录、无子进程管理。

AEC 生效前提:VPIO 的参考信号是"同一输出设备上系统播放的一切",TTS 经
sounddevice 播到同一默认输出即可,**零接线**。用户戴耳机时无回声可消,无碍。

## 4. 结论③:VPIO 对声纹的影响列为落地验证项

VPIO 消回声的同时附带降噪/AGC(自动增益)——声音被"处理"过。ECAPA 声纹
识别(听声认人)拿的是原始声音,处理后的声音识别是否还准,**未知**。

落地时验证:用现有已录入声纹,对比 VPIO 开/关两种输入下的识别结果。
若明显劣化,备选:声纹走原始流、ASR 走 VPIO 流(双流成本再评估)。

## 5. 结论④:热插拔首版不做自动重连

设备中途拔出 = 报错 + 清晰日志,等人处理;保留现有"按名选 + 回退系统默认"。

理由:自动重连要处理"重连一半又拔""连到错误设备"等一堆边角,是采集层最
容易埋隐藏状态机的地方;而实际场景里拔麦克风基本都是有意行为。等真实需求
出现再加。
