# 音频流契约(议题 2 定稿, 2026-07-19)

> 本文记录结论**和看懂结论所需的背景**。读完不应该需要再问"为什么"。

## 0. 这个议题在说什么

链路里一根具体的管道:采集进程与识别进程之间、跨进程传 PCM 生音频的那段
(stream key `audio/pcm/{role}`)。全链路唯一的生音频传输段。

## 1. 背景知识:Matrix 总线的两种通道(不懂这个就看不懂本议题)

Matrix 总线上有两种**完全不同**的传输机制:

```python
# ① topic 通道 —— 低频、结构化事件(pydantic TopicModel):
transport.pub_topic(MicKeyTopic(...))       # 按键、说完一句话…… 一天几百条

# ② stream 通道 —— 高频、二进制连续流(裸 bytes payload):
matrix.session.pub_stream_delta("audio/pcm/primary", chunk)   # 一秒 ~20 包, 每包 ~9KB
```

**PCM 音频走 stream,不走 topic。** topic 为离散事件设计(JSON 结构体);
音频是每秒几十包的连续二进制流。这是 wheel 的既定分工。

由此,"格式声明放 topic 里"意味着:音频数据在 stream 通道、格式声明在 topic
通道,**两条路**。快递类比:包裹面单(写在包里,到货即知) vs 另发短信(收件人
要自己把短信和包裹对上号——设备热切换瞬间,新格式的包先到、短信后到,就解错)。
故格式声明必须**随包走**。

## 2. 现状:包里已有"面单",唯独漏了格式

stream 的 payload 并非裸 PCM。wheel 的 `pack_chunk`
(`ghoshell_moss/host/speech/capture/miniaudio_capture.py`)线上格式:

```
[4B meta_json_len] [meta JSON] [pcm int16 LE]
    meta JSON 现有键: seq, timestamp, rms_db, bands(三段频谱), is_silent
```

**有序号、时间戳、能量,唯独没有 rate/channels/dtype。** 格式靠什么对表?
静态配置类,两端各自 import 同一个常量:

```python
# wheel contracts/audio.py
class AudioCaptureConfig(ConfigType):
    """Format consensus — consumers read this to know stream parameters."""
    sample_rate: int = 44100          # ← "共识"本体, 硬编码

# listener/main.py:794  读的是配置, 不是包:
audio_gen = _audio_generator(consumer, capture_config.sample_rate, _ASR_SAMPLE_RATE, ...)
```

病根后果(对齐表 #13),robot_audio_capture.py:179 自认:

```python
#  to 44100.  We upsample 16k → 44.1k here so the listener's own
#  44.1k → 16k resampler produces the correct result.
```

机器人麦原生 16k → 上采 44.1k(只为迁就配置)→ listener 又降回 16k 喂 ASR。
双重重采样,零收益。

## 3. 结论①:拓扑按"设备所有权"划分发布者

查证:机器人连接(`ReachyMini(...)`)现有 **3 个**并发持有者——
host cell(moss.py:127, 电机正主)、audio_capture(main.py:243, 只为拉音频又连一次)、
mic_hub(遗留, 录像时再连一次)。"设备所有权"概念在现状中不存在。

定稿拓扑:

```
[host cell 机体进程]  ← ReachyMini 连接唯一持有者(电机已在用)
      └─ 板载麦 16k ──────────────> audio/pcm/ambient ──┐
                                                        ├─> [listener] 订流, 不关心发布者
[audio_capture 进程] ← 只管电脑本地外设                   │
      └─ Mic Air 44.1k / VPIO 48k ──gate──> audio/pcm/primary ┘
```

- 机器人连接收敛为一条;断连/重连逻辑归 host cell 一处。
- audio_capture 纯化:不再 import reachy_mini,`reachy_present`/WebRTC 探测回退
  分支整体消失。
- `ReachyMiniAudioCaptureSource` 不是新写,是**搬家**(audio_capture → host cell)。
- listener 侧零改动——`audio/pcm/{role}` 本就不关心发布者,总线解耦价值在此兑现。

## 4. 结论②:格式三键进 chunk meta JSON

在现有 meta JSON 里加 `rate`、`channels`、`dtype`(首版全链路约定 s16le,
字段存在=契约可演化)。**所有发送者都写,读端只信包,配置对表彻底出局。**

为什么电脑端(44.1k 一直没变)也必须写:读包的是同一段解包代码,同时收多路
(44.1k 电脑 / 16k 机器人 / 将来 48k VPIO)。若"有的写有的不写",读端就要
"没写则猜来源查配置"——老病根未除反添分支。规则唯有统一才成立。
且"电脑端恒 44100"前提本身将破:VPIO(AEC)输出通常 48k,接的恰是电脑麦。

各源发**原生采样率**(机器人 16k 直发 16k),重采样由消费端按自己需要做一次。
双重重采样消失。gate 关闭仍完全断流(#7 隐私决断不变),不发空帧。

## 5. 实施:不改 wheel,项目侧平行实现

wheel 是打包依赖改不了,但**收发两端跑的都是我们自己的代码**,wheel 只提供
基类和两个模块级纯函数。hook 点:

```
发包: ReachyMiniAudioCaptureSource(本仓库, 直接换用我们的 pack)
      MiniAudioCaptureSource 子类(已有 _DeviceSelectingCaptureSource 覆写先例,
      覆写 _make_capture_generator 打包点)
解包: 自己的 Consumer 子类, __anext__ 调我们的 unpack
      (wheel 的 MiniAudioSequentialConsumer.__anext__ 调 unpack_chunk)
```

在 `framework/hearing/contracts/audio.py` 写 `pack_chunk_v2`/`unpack_chunk_v2`,
线上格式与 wheel 完全兼容,只多三个键。兼容性双向闭合:

- 新包 → wheel 旧 unpack:按固定键名取值,多余键不会被碰,安全;
- 旧包 → 我们新 unpack:`meta.get("rate", 44100)` 兜底,滚动升级安全。

本仓库同手法先例(第四次使用):RoleAudioTransport(子类改 stream key)、
_DeviceSelectingCaptureSource(覆写修 bug)、patched_tts_speech(项目侧 patch)。

终态:给 wheel 提 PR 收编三键进官方 pack_chunk,合入后删 v2。
"项目侧先行 → wheel 收编 → 删本地实现"节奏与 HearingSpeechTopic、
ArbitrationPort 一致,是本工作流对 wheel 依赖的标准打法。

## 6. 副作用评估

| 项 | 评估 |
|---|---|
| 旧读者收新包 / 新读者收旧包 | 均安全(JSON 忽略多余键 / get 默认值兜底) |
| 带宽 | +~40B/包, 包体 ~9KB, 忽略不计 |
| "率逐包可变"对消费端的要求 | 无新增负担:listener 现在就是逐包独立 resample_poly(main.py:215), 无跨包状态 |
| 需动 wheel | 否(终态 PR 可选) |
| host cell 进程新增音频发布负担 | 轻量线程发包;host cell 崩→ambient 断流,与现状(机器人连接断→ambient pipeline 死)等价,无恶化 |
