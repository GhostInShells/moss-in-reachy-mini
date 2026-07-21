# 跨进程共享模块

不属于任何单一进程，被 audio_capture / listener / ghost 共同依赖的 framework 层模块。

## 1. HearingTopic（framework/topics/hearing.py, 59 行）

跨进程总线的领域事实载体。listener 发布，ghost 消费。

### 数据结构

```python
class HearingTopic（TopicModel）:
    topic_type = "hearing"          # topic 类型标识

    utterance_id: str               # 话语唯一 ID（UUID）
    kind: str                       # "started" | "partial" | "final" | "aborted"
    text: str                       # ASR 文本（partial 时可能为空）
    source: str                     # 物理源名称（如 "mac"）
    speaker_id: str                 # 声纹 speaker ID（unknown 若未识别）
    speaker_name: str               # 声纹 speaker 名（"unknown" / PersonRegistry 名）
    speaker_status: str             # "unknown" | "identified" | "verified"
    ts_start: float                 # utterance 开始时间戳（monotonic）
    ts: float                       # 当前事件时间戳（monotonic）
    abort_reason: str = ""          # abort 原因（kind="aborted" 时）
```

### 生命周期不变式

```
started → partial* → (final | aborted)

- 一个 utterance 有且仅有一个 started
- 零到多个 partial（非 final 的 ASR 中间结果）
- 有且仅有一个 final 或 aborted（互斥）
```

### 与 SpeechTopic 的关系

- **HearingTopic**：hearing 域的生命周期事件。"谁在说话、说到哪了"。
- **SpeechTopic**：跨域会话窗口。"人类说了什么文本"。ghost 的 speech_module 也发布
  role='ghost' 的 SpeechTopic（TTS 文本），TopicWindow 即会话上下文。

两者是互补关系，不做合三为一。listener 同时发布两者，ghost 两种都消费。

### 命名

`topic_type = "hearing"`，不是 `"hearing/utterance"`。与 `SpeechTopic` 的 `"speech"`
模式一致——topic 类型不含层级路径。

## 2. 声纹归因（framework/identity/attribution/）

### 文件拓扑

```
framework/identity/attribution/
├── __init__.py
├── attributor.py         # VoiceprintSpeakerAttributor
├── embedding_backend.py  # EmbeddingBackend ABC + EcapaEmbeddingBackend
├── speaker_index.py      # SpeakerIndex（聚类 + 识别）
└── contracts.py          # SpeakerAttribution 数据结构
```

### EmbeddingBackend ABC

```python
class EmbeddingBackend（ABC）:
    @abstractmethod
    def embed（self, audio: np.ndarray） -> np.ndarray:
        """输入 float32 音频（16kHz），输出 embedding 向量。"""
        ...
```

### EcapaEmbeddingBackend

ECAPA-TDNN 声纹模型（~235MB）。实现 `EmbeddingBackend`，将音频转为 speaker embedding。
在 listener main.py 中全进程共享一份，经 `_SerializedEmbeddingBackend（threading.Lock）`
串行化多 pipeline 调用。

模型加载失败 → 降级为 `NullEmbeddingBackend`（embed 返回零向量）→ listener 仍正常出
ASR 文本，speaker_id 全退为 "unknown"。

### VoiceprintSpeakerAttributor

```python
class VoiceprintSpeakerAttributor:
    async def attribute（self, audio: np.ndarray, source: str） -> SpeakerAttribution:
        embedding = await asyncio.to_thread（self._backend.embed, audio）
        return self._index.identify（embedding, source）
```

流程：
1. `asyncio.to_thread` 将 ECAPA 推理放入线程池（不阻塞事件循环）
2. `SpeakerIndex.identify` 用 embedding 做聚类 + 识别
3. listener pipeline 侧 `asyncio.wait_for（attribution, timeout=0.5s）` 硬超时 → 降级 unknown

### SpeakerIndex（speaker_index.py, 189 行）

#### 聚类（CLUSTER_THRESHOLD = 0.30）

当 embedding 与所有已知 speaker 的相似度都低于 `CLUSTER_THRESHOLD` 时，创建新匿名 cluster。
否则归入最相似的 cluster。

匿名命名：`cluster:N` → 显示为 "现场观众 N+1"。按 `source` 独立聚类（每个 PCM 源维护各自的 cluster 集合）。

#### 识别（VERIFY_THRESHOLD = 0.40, PROMOTE_THRESHOLD = 0.50）

- 与已知 speaker 的 embedding 相似度 ≥ PROMOTE_THRESHOLD → 直接标识为该 speaker
- 相似度 ≥ VERIFY_THRESHOLD 但 < PROMOTE_THRESHOLD → 标识为疑似（speaker_status="identified"）
- 相似度 < VERIFY_THRESHOLD → 按聚类处理

#### Cluster Identity Inheritance

核心机制：一旦某个匿名 cluster 中的任意一条 utterance 与已知 speaker 的相似度达到
PROMOTE_THRESHOLD，**整个 cluster 的历史和未来 utterance 全部绑定到该 speaker**。

意义：用户第一次说话可能只是短句（相似度不足以过 PROMOTE），但第二次说了长句（过了阈值）。
此时第一次的短句也被追溯标识为同一人——不需要每条 utterance 都独立通过识别阈值。

### SpeakerAttribution 数据结构

```python
@dataclass
class SpeakerAttribution:
    speaker_id: str        # "unknown" | cluster ID | PersonRegistry ID
    speaker_name: str      # 显示名
    status: str            # "unknown" | "identified" | "verified"
    embedding: np.ndarray  # ECAPA embedding（可缓存）
```

## 3. SourceAudioTransport（framework/audio/role_transport.py）

PCM 流发布/订阅 + 设备锁。

### Stream Key 命名

```
audio/pcm/{source_name}

当前：audio/pcm/mac
```

source_name 替代旧 `AudioRole` 枚举（PRIMARY/AMBIENT），语义从"这个人是什么角色"
变为"这路音频来自什么物理设备"。

### 发布侧（audio_capture）

```python
transport = SourceAudioTransport（matrix, source_name="mac"）
await transport.publish（packed_chunk）  # bytes
```

### 订阅侧（listener）

```python
stream = transport.sub_pcm_stream（）
async for chunk in stream:
    pcm = unpack_chunk_v2（chunk）
    ...
```

### 设备锁

```python
await transport.acquire_lock（）  # 确保设备独占
```

Mac 麦克风是独占资源，`acquire_lock` 防止两个进程同时打开同一设备。

## 4. pack_chunk_v2 / unpack_chunk_v2（contracts/audio.py）

### Wire Format 详述

```
Byte 0-3:   meta_len（uint32, big-endian） —— meta JSON 的字节数
Byte 4-...: meta_json（UTF-8）              —— JSON 对象，至少含 {"rate": N, "channels": N, "dtype": "int16"}
之后:       pcm_data（int16, little-endian） —— 原始 PCM 采样
```

### 格式自描述

每个 chunk 的 meta JSON 中必须包含三键：

| 键 | 含义 | 示例值 |
|----|------|--------|
| `rate` | 采样率（Hz） | 44100, 16000 |
| `channels` | 声道数 | 1 |
| `dtype` | 数据类型 | "int16" |

消费者只信包中三键，不从配置推导。

### Legacy 兼容

`unpack_chunk_v2` 解析时，若 meta JSON 中缺少三键（旧格式的 chunk），fallback rate=44100。
这样的 chunk 只有一个来源：旧版 audio_capture（已被替换），新部署不会再产出 legacy 格式。

### 终态计划

提 wheel PR 将三键收编到官方 `pack_chunk`。合入后项目侧删 `pack_chunk_v2` /
`unpack_chunk_v2`，全部改用 wheel 官方函数。
