# audio_capture 进程深度剖析

进程位置：`.moss_ws/apps/sensors/audio_capture/` | 代码量：~500 行 | 进程数：1

## 职责边界

audio_capture 是纯采集层——只管"从哪个物理设备采到了什么声音"。不持闸门、不做语义判断、
不读 role 拓扑、不 import reachy_mini。AEC（VPIO）持续运行不受按键影响。

一句话：**持续发布自描述 PCM 流，其余什么都不管。**

## 文件拓扑

```
apps/sensors/audio_capture/
├── APP.md                  # MOSS app 元信息
├── CLAUDE.md               # AI 开发者上下文
├── main.py                 # 进程入口（72 行）
├── config.py               # CaptureConfig（ConfigType）
├── contracts/
│   ├── source.py           # AudioSource ABC
│   └── audio.py            # PcmFormat / PcmChunk / pack_chunk_v2 / unpack_chunk_v2
└── sources/
    ├── vpio_capture.py     # VPIOCaptureSource（PyObjC AVAudioEngine 直驱）
    └── miniaudio_source.py # MiniaudioMicSource（外接麦）
```

## main.py 装配流程

```python
# 1. 读配置
cfg_store = YamlConfigStore（matrix.cell_workspace.configs（））
capture_cfg = cfg_store.read（CaptureConfig）

# 2. 创建 transport（发布 PCM 流 + 持有设备锁）
transport = SourceAudioTransport（matrix=matrix, source_name="mac"）

# 3. 根据配置选 AudioSource 实现
source = VpioSource（...） if capture_cfg.source == "vpio" else MiniaudioMicSource（...）

# 4. source 推入 transport → 持续发布 PCM
await source.start（transport）

# 5. 永久阻塞
await asyncio.Event（）.wait（）
```

关键：source_name 硬编码为 `"mac"`，该进程恒只发布一路 PCM 流。没有 for 循环，没有 role
推导，没有条件分支。

## AudioSource ABC（contracts/source.py）

```python
class AudioSource（ABC）:
    @abstractmethod
    async def start（self, transport: "SourceAudioTransport"） -> None:
        """开始采集，PCM 经 transport 发布。阻塞直到 stop（） 被调用。"""
        ...

    @abstractmethod
    async def stop（self） -> None:
        """停止采集。"""
        ...

    @abstractmethod
    def format（self） -> PcmFormat | None:
        """返回 PCM 格式。VPIO 格式启动后才可知，可返回 None。"""
        ...

    @abstractmethod
    def device_explain（self） -> str:
        """人类可读的设备描述，用于日志。"""
        ...
```

**推模式设计理由**：source 直接经 transport 发布 PCM，不经过队列中介。拉模式（source 产出、
队列缓冲、消费者拉取）曾被评估但拒绝——推模式更简单，且 capture 层只有一个消费者
（listener），不存在需要解耦的多消费者场景。

## PCM 契约（contracts/audio.py）

### 数据结构

```python
class PcmFormat（BaseModel）:
    rate: int        # 采样率（Hz），如 44100、16000
    channels: int    # 声道数，如 1（单声道）
    dtype: str       # 数据类型，如 "int16"

@dataclass
class PcmChunk:
    chunk: np.ndarray     # 原始 PCM 数据
    format: PcmFormat     # 自描述格式元数据
```

### Wire Format — pack_chunk_v2

```
[4B meta_len BE][meta JSON UTF-8][PCM int16 LE]

meta JSON 示例:
{"rate": 44100, "channels": 1, "dtype": "int16", ...}
```

v2 的关键设计：**每个 chunk 自带 rate/channels/dtype 三键**。消费者从包自身取格式，
不查配置表、不硬编码采样率。

### 兼容策略

- `pack_chunk_v2`：始终写入三键 + v2 wire format
- `unpack_chunk_v2`：优先解析 v2 wire format；若 meta JSON 中无三键，legacy fallback rate=44100
- 终态：提 wheel PR 收编三键到官方 `pack_chunk`，之后删项目侧 v2 函数

### 设计动机

旧方案中，"PCM 格式"是全局配置共识（默认 44100），消费者从配置推导采样率。问题：
- 机器人端 16k → 44.1k → 16k 双重重采样，浪费 CPU
- 换麦克风（不同原生采样率）需同步改配置，否则数据错位
- VPIO 格式是系统指定的（不是我们选的），启动前不可知

v2 将格式自描述嵌入每个 chunk，各源发原生采样率，消费端按需重采样一次。44100 "格式共识"
配置退役。

## VPIOCaptureSource（sources/vpio_capture.py, ~400 行）

### 架构

```
Python VPIOCaptureSource.start（transport）
  → PyObjC 直调 AVAudioEngine（进程内，无子进程）
  → input + output 双开 VPIO（setVoiceProcessingEnabled）
  → installTap: CoreAudio 实时线程回调 → call_soon_threadsafe → asyncio Queue
  → transport.acquire_lock（）  ← 设备锁
  → pump 协程: Queue.get（） → 声道选择（RMS best） → resample_poly（48k→16k）
    → pack_chunk_v2 → transport.pub_pcm（）
```

### PyObjC AVAudioEngine 直驱

- `AVAudioEngine.new（）` + inputNode/outputNode
- input + output 双开 `setVoiceProcessingEnabled（true）`（任一为 false 则 AEC 不生效）
- output node 不需手动 connect——VPIO 内部自动路由参考信号
- Tap callback 在 CoreAudio 实时线程，float32 PCM → `call_soon_threadsafe` 投递到 asyncio Queue
- 多声道时按 RMS 选最佳通道（`VPIO_CHANNEL_MODE=best|mix|0`）
- scipy `resample_poly` 48k→16k，输出 int16 mono

### 看门狗 + 自动重启

```
stall 阈值: 2.5s（VPIO_STALL_SECONDS env）
重启阈值: 8s（VPIO_RESTART_STALL_SECONDS env）
重启冷却: 5s（VPIO_RESTART_COOLDOWN_SECONDS env）
自动重启: VPIO_AUTO_RESTART_ON_STALL=1（默认开）
```

tap 停止回调 → 超过重启阈值 → cleanup engine → drain queue → 0.2s 冷却 → restart engine。
重启日志带 attempt 计数，pub AudioRuntimeTopic 报告状态。

### 设备锁

`transport.acquire_lock（）` 确保同一设备不会被多个 source 同时打开（macOS 麦克风是独占资源）。

### 与旧 Swift 方案对比

| | Swift 子进程（旧） | PyObjC 直驱（新） |
|---|---|---|
| 进程数 | 2（Python + Swift） | 1 |
| 通信 | stdout 管道 + JSON 头 | call_soon_threadsafe + Queue |
| 编译 | swiftc 编译 + 缓存 | 无 |
| 声道策略 | 固定 channel 0 | best/mix/0 可配 |
| 重启 | 子进程退避重启 | engine 看门狗重启 |
| 重采样 | 无（Swift 输出原生格式） | scipy resample_poly 48k→16k |

## MiniaudioMicSource（sources/miniaudio_source.py, 121 行）

### 类层次

```
MiniAudioCaptureSource（wheel 基类）
  └─ _DeviceSelectingCaptureSource  ← 项目子类，修复 wheel 选设备 bug
       └─ MiniaudioMicSource（AudioSource）  ← 薄包装
```

### 选设备修复

Wheel `MiniAudioCaptureSource` 的 `_find_device` 调用了错误的 miniaudio API。项目侧
`_DeviceSelectingCaptureSource` 覆写了 `_find_device` 和 `_make_capture_generator`，
用正确的 API 枚举设备并匹配。

**退役条件**：wheel 修复 `_find_device` bug + pack_chunk 官方收编三键后，删此子类，
直接用 `MiniAudioCaptureSource`。

### format 始终已知

与 VPIO 不同，miniaudio 设备的格式在配置时就已知（`CaptureConfig.device` 指定），
`format（）` 不会返回 None。VPIO 格式也是静态已知的（16kHz/mono/s16le），不再依赖
运行时自报。

## CaptureConfig（config.py）

```python
class CaptureConfig（ConfigType）:
    conf_name = "capture"
    source: str          # "vpio" | "miniaudio"
    device: str          # miniaudio 设备名（vpio 时忽略）
```

YAML 路径：`apps/sensors/audio_capture/configs/capture.yml`（cell_workspace）。

## SourceAudioTransport（framework/audio/role_transport.py）

```python
class SourceAudioTransport:
    def __init__（self, matrix: Matrix, source_name: str）:
        # 创建 PCM stream key: audio/pcm/{source_name}
        self._stream = matrix.session.create_stream（f"audio/pcm/{source_name}"）

    async def publish（self, chunk: bytes）:
        """发布一个 PCM chunk 到 Zenoh stream。"""
        ...

    def sub_pcm_stream（self） -> AsyncIterator[bytes]:
        """订阅方（listener）调用，获得异步迭代器。"""
        ...

    async def acquire_lock（self）:
        """获取设备独占锁。"""
        ...
```

stream key 格式：`audio/pcm/{source_name}`。当前 hardcode `source_name="mac"`，所以是
`audio/pcm/mac`。

## 关键设计决定

1. **纯采集，无语义**：不判断"这是不是人在说话"，不判断"该不该听"，只管采。
2. **AEC 持续运行**：VPIO 子进程的 AEC 不随任何按键/状态开关启停。PTT 关时 PCM 照流，
   AEC 不丢收敛状态。
3. **不持闸门**：闸门（软件静音）是 listener 进程的职责。capture 永远是"开麦"的。
4. **不读 role 拓扑**：不再有 `ambient_channel` / `roles（）` 推导。该进程只负责
   一路 PCM 流。ambient（瑞奇板载麦）的发布权归 host cell。
5. **source_name 硬编码**：当前恒为 `"mac"`。多源场景（如同时采内置麦+外接麦）
   需新增 `SourceAudioTransport` 实例，但当前不需要。
