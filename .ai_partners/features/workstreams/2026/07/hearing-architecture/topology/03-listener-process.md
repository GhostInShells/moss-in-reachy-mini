# listener 进程深度剖析

进程位置：`.moss_ws/apps/sensors/listener/` | 代码量：~1400 行 | 进程数：1（多 pipeline 并发）

## 职责边界

listener 是识别层——消费 PCM 流、跑 ASR、做声纹归因、发布 `HearingTopic`（领域事实）+
`HearingSignal`（路由指令）。**不做仲裁、不做停用词匹配、不做应和决策。** 所有音频源平等对待。

## 文件拓扑

```
apps/sensors/listener/
├── APP.md
├── CLAUDE.md
├── main.py                      # 进程入口（~200 行）
├── gate.py                      # MicGate 三态机（223 行）
├── _pcm.py                      # _resample + _unpack_pcm
├── contracts/
│   └── asr.py                   # TurnPolicy ABC + TurnDecision
├── policy/
│   └── asr_hotwords.py          # AsrHotwordsConfig（ConfigType）
└── recognize/
    ├── pipeline.py              # HearingPipeline（296 行）
    ├── turn_policy.py           # SilenceThresholdPolicy + AdaptiveThresholdPolicy（141 行）
    └── backends/
        ├── volcengine_ctx_asr.py # ContextualVolcengineASR（438 行）
        └── funasr_asr_engine.py  # FunASRWebSocket（318 行）
```

## main.py 装配流程

```python
async def main（matrix: Matrix）:
    cfg_store = YamlConfigStore（matrix.cell_workspace.configs（））
    config = cfg_store.read（ListenerConfig）
    transport = SourceAudioTransport（matrix, source_name="mac"）

    # 1. 身份系统
    identity = IdentityService（...）
    person_registry = PersonRegistry（identity）
    voiceprint_store = VoiceprintStore（...）

    # 2. 热词（PersonRegistry 人名 + AsrHotwordsConfig.words 去重）
    hotwords = list（set（person_registry.names（） + asr_hotwords_cfg.words））

    # 3. ECAPA 声纹模型（全进程共享，加锁串行）
    ecapa = EcapaEmbeddingBackend（...）
    serial_ecapa = _SerializedEmbeddingBackend（ecapa）  # threading.Lock 包装

    # 4. MicGate（进程级，所有 pipeline 共享）
    gate = MicGate（hotkeys_enabled=True）
    await gate.start（）

    # 5. 为每个 source 创建 pipeline
    pipelines = []
    for source in config.sources:
        speaker_index = SpeakerIndex（embedding_backend=serial_ecapa）
        attributor = VoiceprintSpeakerAttributor（speaker_index, timeout=config.attribution_timeout）
        asr = _create_asr_backend（config.asr_backend, cfg_store, hotwords, logger）
        turn_policy = SilenceThresholdPolicy（silence_timeout=config.silence_timeout）
        pipeline = HearingPipeline（
            asr=asr, turn_policy=turn_policy, config=config,
            source=source, attributor=attributor,
            transport=transport, session=matrix.session,
            gate=gate, logger=logger
        ）
        pipelines.append（pipeline）

    # 6. 全部并发跑
    await asyncio.gather（*（p.run（） for p in pipelines））
```

**关键**：main 只做装配，不写任何运行时逻辑。Pipeline 自持 stream/ASR/gate 生命周期，
`run（）` 零参数自循环。

## MicGate（gate.py, 223 行）

### 三态机

```
                    F1/PageUp              F2/PageDown
                 ┌──────────────┐       ┌──────────────┐
                 │   passive    │◄──────│   active     │
                 │  （常闭/静音） │──────►│  （常开）     │
                 └──────┬───────┘       └──────┬───────┘
                        │ 右Option 按下          │ 右Option 按下
                        ▼                       ▼
                 ┌──────────────────────────────────────┐
                 │           ptt_active（按下开/松开关）   │
                 └──────────────────────────────────────┘
```

- **passive**：默认状态，`is_open = False` → deliberate=false。F1 切换到 active。
- **active**：`is_open = True` → deliberate=true。F2 切换到 passive。
- **ptt_active**：右 Option 按住时进入，`is_open = True`。松开强制回 passive。
  PTT 优先级最高——PTT 按下时忽略 F1/F2 状态。

### 键位映射

| 键 | 功能 |
|----|------|
| F1 / PageUp | 切换到 active（常开） |
| F2 / PageDown | 切换到 passive（常关/静音） |
| 右 Option | PTT（按下开，松开强制关） |

### 线程安全模型

pynput 键盘回调在后台线程触发，不能直接调 asyncio API。MicGate 使用**命令队列**模式：

```
pynput 回调（后台线程）
  → gate._command_queue.put_nowait（GateCommand.ACTIVATE）
    主 async task
  → gate._process_commands（） → 状态转换 → gate._state_change_event.set（）
```

API 表面：
- `start（）` → 启动 pynput listener + stdin reader + 状态机 task
- `wait_open（）` → async，等待状态变为 is_open=True
- `on_close（）` → async，等待状态变为 is_open=False
- `stop（）` → 清理所有 listener
- `is_open` → 属性，当前 deliberate 标签值（无锁读取，设计上允许短暂不一致）

### deliberate 标签语义

`gate.is_open` **只控制 deliberate 标签，不截断 PCM**。即使 PTT 关（passive），PCM 照流、
ASR 照跑。ghost 侧 `HearingNucleus` 看到 `deliberate=false` 的信号放入旁听缓冲区，
不打断不回应。

gate close 边沿会直接 abort 当前 utterance（reason=`"gate_closed"`），因为用户明确
表达"不想说了"。

## HearingPipeline（recognize/pipeline.py, 296 行）

### 状态机

```
     ┌──────────────────────────────────┐
     │                                  │
     ▼                                  │
  ┌──────┐   chunk 到达    ┌───────────┴──┐   TurnPolicy 判停  ┌────────────┐
  │ idle │──────────────►│  listening   │─────────────────►│ finalizing │
  └──────┘                └──────┬───────┘                    └─────┬──────┘
     ▲                          │  abort_event / gate_close         │
     │                          ▼                                  │
     │                    ┌──────────┐                             │
     │                    │ aborting │                             │
     │                    └──────────┘                             │
     │                          │                                  │
     └──────────────────────────┴──────────────────────────────────┘
                          回 idle
```

状态只在 `run（）` 内部管理，外部不可见。

### 构造参数

```python
class HearingPipeline:
    def __init__（
        self,
        asr: ASR,                          # ASR 后端（volc 或 funasr）
        turn_policy: TurnPolicy,           # 判停策略（S0 或 S1）
        config: ListenerConfig,            # listener 配置
        source: str,                       # 音频源名称（如 "mac"）
        attributor: VoiceprintSpeakerAttributor,  # 声纹归因器
        transport: SourceAudioTransport,   # PCM 流访问
        session: MatrixSession,            # 用于 pub topic + add_signal
        gate: MicGate,                     # 共享闸门
        logger: Logger | None = None,      # 注入 logger
    ）:
```

### run（） 主循环

```python
async def run（self） -> None:
    await self.start（）  # 进入 PCM stream + ASR 连接
    try:
        while True:
            self._reset（）        # 惰性状态重置（回到 idle）
            deliberate = self._gate.is_open  # 每轮快照

            # 发送 HearingTopic（kind="started"）
            topic = HearingTopic（kind="started", source=self._source, ...）
            await self._session.topics.pub（topic）
            await self._session.add_signal（HearingSignal（hearing=topic, deliberate=deliberate））

            # 读第一个 chunk
            first = await self._read_chunk（）
            if first is None:
                continue

            # 喂 ASR + 迭代 partial segments
            async for segment in self._iter_rest（first, held_audio=[]）:
                decision = self._turn_policy.on_segment（segment）
                if decision.complete:
                    await self._finalize（held_audio, deliberate）
                    break
            else:
                # 循环正常结束（流耗尽）
                await self._finalize（held_audio, deliberate）
    except AbortException as e:
        await self._abort（reason=e.reason）
    finally:
        await self.stop（）
```

**单层 while**：旧实现有双层嵌套 while（外层状态机 + 内层 ASR 迭代），现在摊平为单层。
外层只做状态重置，`_reset（）` 惰性初始化状态变量。

### 关键方法签名与职责

| 方法 | 签名 | 职责 |
|------|------|------|
| `start（）` | `async` | 进入 PCM stream（`transport.sub_pcm_stream（）`），创建 ASR session |
| `_read_chunk（）` | `async → np.ndarray \| None` | 从 stream 读一个 chunk → `_unpack_pcm` → `_resample（16000）`。返回 None 表示流耗尽 |
| `_unpack_pcm（data）` | `bytes → PcmChunk` | 调用 `unpack_chunk_v2` 解析 v2 自描述格式 |
| `_resample（chunk, target_sr=16000）` | `PcmChunk → np.ndarray` | scipy `signal.resample` 重采样到 16kHz |
| `_iter_rest（first, held_audio）` | `async generator → Segment` | 逐块将音频喂给 `ASR.recognize（）`，产出 `Segment（text, is_final）` |
| `_finalize（held_audio, deliberate）` | `async` | 声纹归因 → pub HearingTopic（final）+ SpeechTopic → add_signal HearingSignal |
| `_abort（reason）` | `async` | pub HearingTopic（aborted）+ HearingSignal |
| `stop（）` | `async` | 退出 PCM stream + `asr.close（）` |

### held_audio 累积策略

`_read_chunk` 产出的 numpy 数组追加到 `held_audio: list[np.ndarray]`。finalize 时
`np.concatenate（held_audio）` → 转 float32 → 传给 `VoiceprintSpeakerAttributor.attribute（）`。

不在 `_iter_rest` 外单独开第二条流（Tee 音频流的成本高于直接引用 list）。

### _finalize（） 详细流程

```python
async def _finalize（self, held_audio: list[np.ndarray], deliberate: bool）:
    audio = np.concatenate（held_audio）.astype（np.float32）

    # 1. 声纹归因（带超时）
    try:
        attribution = await asyncio.wait_for（
            self._attributor.attribute（audio, self._source）,
            timeout=self._config.attribution_timeout  # 默认 0.5s
        ）
    except asyncio.TimeoutError:
        attribution = SpeakerAttribution.unknown（）

    # 2. 发布 HearingTopic（kind="final"）
    topic = HearingTopic（
        kind="final", text=final_text, source=self._source,
        speaker_id=attribution.speaker_id,
        speaker_name=attribution.speaker_name,
        speaker_status=attribution.status,
        utterance_id=self._utterance_id,
        turn_id=self._turn_id,
        ts_start=self._ts_start,
    ）
    await self._session.topics.pub（topic）

    # 3. 发布 SpeechTopic（final 人类语音文本，跨域会话窗口）
    await self._session.topics.pub（SpeechTopic（text=final_text, ...））

    # 4. 发射 HearingSignal
    await self._session.add_signal（
        HearingSignal（hearing=topic, deliberate=deliberate）
    ）
```

### _abort（） 详细流程

```python
async def _abort（self, reason: str）:
    topic = HearingTopic（kind="aborted", abort_reason=reason, ...）
    await self._session.topics.pub（topic）
    await self._session.add_signal（HearingSignal（hearing=topic, deliberate=False））
```

abort 的 deliberate 恒为 False——无论是 gate_close 还是流耗尽导致的 abort，
都不应该被 ghost 当作有意发言。

## TurnPolicy（contracts/asr.py + recognize/turn_policy.py）

### ABC 契约

```python
class TurnPolicy（ABC）:
    @abstractmethod
    def on_segment（self, segment: Segment） -> TurnDecision:
        """ASR 产出一个 segment 时调用。返回是否判停。"""
        ...

    @abstractmethod
    def on_silence（self, duration: float） -> TurnDecision:
        """持续静音时调用。用于防丢失兜底。"""
        ...

@dataclass
class TurnDecision:
    complete: bool      # True = 该 turn 结束，finalize
    abort: bool = False # True = 该 turn 作废，abort
```

### SilenceThresholdPolicy（S0, 生产默认）

**策略**：每收到一个 segment 立即判 `complete=True`。因为 volcengine 和 funasr
的服务端 VAD 已经做了分段，listener 端不需要再累积拼接。

**silence_timeout**：如果长时间没有 segment（如用户说了半句停了），`on_silence`
会兜底判 `complete=True`，防止 utterance 永远挂在 listening 状态。

### AdaptiveThresholdPolicy（S1, 备选）

**策略**：与 S0 相反，hold 住 segments 不立即 complete。

- 句末标点启发式：遇到 `。！？.!?` 等标点 → 调短静音阈值（300ms）
- 无标点时 → 静音阈值长（1500ms）
- 灰区（静音在 300~1500ms 之间）→ 调用本地 Qwen 1.5b LLM 单 token 判完整性
  （复用 filler 的 Ollama 基建，0.6s 硬超时降级）

S1 更激进地合并 segments，目标是减少"一句话被 ASR 切成多段"的情况。但代价是尾延迟
更高（等 LLM 判完整），当前生产默认用 S0。

## ASR 后端

### 共同契约

两者均实现 `ghoshell_moss.contracts.asr.ASR`：

```python
class ASR（ABC）:
    @abstractmethod
    async def recognize（self, audio: np.ndarray） -> Segment:
        """喂一段音频，返回 Segment（text, is_final）。"""
        ...

    @abstractmethod
    async def close（self） -> None:
        """关闭 ASR session。"""
        ...
```

pipeline 只依赖此抽象，不感知具体后端。

### ContextualVolcengineASR（volcengine_ctx_asr.py, 438 行）

云端流式 ASR，火山引擎。

**Lazy connection**：构造时不连，等 `recognize（）` 收到第一个音频 chunk 时才建 WebSocket。
避免无声音时长时间占用连接。

**Hotwords → corpus**：启动时将 `static_hotwords` 列表注入 `request.corpus.context.hotwords`。

**降级重试**：若服务端返回特定错误码（不在 `_NO_CONTEXT_RETRY_CODES = {45000081, 45000000}`
中），缓冲当前音频、不带 corpus 重连一次。带 context 失败通常是 hotwords 格式问题。

**`_true_server_error（）`**：修复 wheel 解析服务端响应的 bug——部分正常结束被误判为错误。

### FunASRWebSocket（funasr_asr_engine.py, 318 行）

自托管流式 ASR，Fun-ASR-Nano。

**Persistent WebSocket**：维持长连接，不是逐句重连。

**Per-connection hotwords**：连接建立后发送 `HOTWORDS` text message（JSON），热词列表在
message payload 中。每句识别不需重发。

**stable_ticks partial 判停**：funasr 服务端不提供 is_final 信号。client 侧跟踪连续 N 个
partial 文本未变化（去标点后比较），判定为 stable → 人工标记为 final segment。

**2-attempt reconnection**：连接断开时最多重试 2 次。

## _SerializedEmbeddingBackend

```python
class _SerializedEmbeddingBackend:
    def __init__（self, backend: EmbeddingBackend）:
        self._backend = backend
        self._lock = threading.Lock（）

    def embed（self, audio: np.ndarray） -> np.ndarray:
        with self._lock:
            return self._backend.embed（audio）
```

ECAPA-TDNN 模型（~235MB）全进程共享一份。`threading.Lock` 确保多 pipeline 不会同时调用
GPU/CoreML 推理，避免显存/内存竞争。锁粒度在 embed 级别（~50ms），不影响 pipeline 其他阶段的并发。

## AsrHotwordsConfig（policy/asr_hotwords.py）

```python
class AsrHotwordsConfig（ConfigType）:
    conf_name = "asr_hotwords"
    words: list[str] = []
```

YAML 路径：`apps/sensors/listener/configs/asr_hotwords.yml`（cell_workspace）。

热词在 main.py 装配阶段与 PersonRegistry 的注册人名合并去重为 `static_hotwords`，
两 ASR 后端共用同一份。

## _pcm.py — 工具函数

```python
def unpack_chunk_v2（data: bytes） -> PcmChunk:
    """解析 v2 wire format。优先用 meta JSON 中的三键，缺失则 legacy fallback 44100。"""

def _resample（chunk: PcmChunk, target_sr: int = 16000） -> np.ndarray:
    """scipy.signal.resample 重采样。target_sr 恒为 16000（ASR 输入要求）。"""
```

## 关键设计决定

1. **不做仲裁/停用词/应和决策**：这些全部移入 ghost 进程的 `HearingNucleus`。listener
   只负责"听到什么"（ASR 文本 + 声纹身份），不负责任何"该怎么办"的判断。
2. **所有 source 平等对待**：没有 primary/ambient 分支。每个 source 都跑完整
   pipeline（ASR + 声纹 + 发布），ghost 侧通过 `deliberate` bool 区分行为。
3. **listener 零 env**：所有配置走 yml（ConfigStore + cell_workspace）。无
   `LISTENER_*` 环境变量。
4. **Pipeline 自持生命周期**：不再有 `run_pipeline（source, asr, ...）` 这类外部
   管理函数。`HearingPipeline.run（）` 零参数，main 只管 `gather`。
5. **闸门是 listener 级共享的**：一个 `MicGate` 实例所有 pipeline 共同服从，
   PTT 关 = 所有 source 标 `deliberate=false`。
