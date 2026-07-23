# 整体拓扑图与数据流

## 三层进程拓扑

hearing-architecture 经 hearing-app-migration、listener-main-simplify、
mic-key-retirement、deliberate-speech-model 四轮重构后的实际物理拓扑。
四层逻辑分层（capture/recognize/nuclei/policy）不变，物理目录跨三进程拆散。

```
┌─ audio_capture 进程（.moss_ws/apps/sensors/audio_capture/） ──────────────────┐
│                                                                              │
│  main.py（72 行）                                                             │
│    YamlConfigStore → CaptureConfig（source/device）                            │
│    SourceAudioTransport（matrix, source_name="mac"）                           │
│    → VpioSource 或 MiniaudioMicSource → source.start（transport）              │
│                                                                              │
│  contracts/source.py: AudioSource ABC（start/stop/format/device_explain）     │
│  contracts/audio.py: PcmFormat / PcmChunk / pack_chunk_v2 / unpack_chunk_v2  │
│  sources/macos_vpio.py: VpioSource（AVAudioEngine VPIO, AEC/降噪/AGC）       │
│  sources/miniaudio_source.py: MiniaudioMicSource（外接麦, 选设备修复）        │
│  config.py: CaptureConfig（source: vpio|miniaudio, device: str）              │
│                                                                              │
│  纯采集层——无闸门、无 role、无语义判断。持续发布，AEC 持续运行。             │
│  → 发布 audio/pcm/mac（v2 自描述格式: 每 chunk 带 rate/channels/dtype）       │
└───────────────────────────┬──────────────────────────────────────────────────┘
                            │ Zenoh Stream
                            ▼
┌─ listener 进程（.moss_ws/apps/sensors/listener/） ─────────────────────────────┐
│                                                                              │
│  main.py（~200 行）装配:                                                     │
│    identity = IdentityService / PersonRegistry / VoiceprintStore              │
│    hotwords = PersonRegistry 人名 + AsrHotwordsConfig.words（去重）            │
│    ecapa = EcapaEmbeddingBackend（共享, _SerializedEmbeddingBackend 加锁）     │
│    gate = MicGate.start（） → pynput + stdin reader + 内部状态机 task           │
│    for source in config.sources:                                             │
│      asr = _create_asr_backend（backend, cfg_store, hotwords, logger）          │
│      pipeline = HearingPipeline（asr, turn_policy, config, source,             │
│                                 attributor, transport, session, gate, logger） │
│    → asyncio.gather（*（p.run（） for p in pipelines））                            │
│                                                                              │
│  gate.py: MicGate 三态机（passive/active/ptt_active）                           │
│    F1/PageUp=常开  F2/PageDown=静音  右Option=PTT（按下开/松开强制关）         │
│    → is_open 控制 deliberate 标签, 不截断 PCM                                 │
│                                                                              │
│  recognize/pipeline.py: HearingPipeline（296 行）                              │
│    start（）: 进入 PCM stream（transport.sub_pcm_stream）                       │
│    run（）: 单层 while True:                                                    │
│      deliberate = gate.is_open（每轮快照）                                    │
│      _read_chunk（） → _unpack_pcm → _resample（16k） → held_audio               │
│      → _iter_rest（） 逐块喂 ASR.recognize（）                                    │
│      → 每 segment: TurnPolicy.on_segment（） 判停                               │
│      → _finalize（）:                                                          │
│          VoiceprintSpeakerAttributor.attribute（held_audio）                    │
│          → session.topics.pub（HearingTopic（kind="final"））                    │
│          → session.topics.pub（SpeechTopic）                                   │
│          → session.add_signal（HearingSignal（hearing=topic,                    │
│                              deliberate=deliberate））                         │
│      → _abort（）: HearingTopic（kind="aborted"） + HearingSignal                 │
│    stop（）: 退出 stream + asr.close（）                                          │
│                                                                              │
│  recognize/turn_policy.py: SilenceThresholdPolicy（S0, 生产默认）               │
│    on_segment → 每 segment 立即 complete（volc/funasr 已做服务端 VAD）          │
│    on_silence → silence_timeout 防丢失兜底                                    │
│    AdaptiveThresholdPolicy（S1, 备选）: 句末标点启发式 + LLM 判完整             │
│                                                                              │
│  recognize/backends/:                                                        │
│    ContextualVolcengineASR（云端流式, 438 行） — hotwords→corpus, 降级重试     │
│    FunASRWebSocket（自托管, 318 行） — stable_ticks 判停, 防 stale reply      │
│  两者均实现 ghoshell_moss.contracts.asr.ASR, pipeline 无感知                   │
│                                                                              │
│  contracts/asr.py: TurnPolicy ABC + TurnDecision                             │
│  _pcm.py: _resample（scipy） + _unpack_pcm（v2 自描述解包）                      │
│  policy/asr_hotwords.py: AsrHotwordsConfig（ConfigType, yml 驱动）              │
│                                                                              │
│  识别层——所有音频源平等对待, 只做 ASR+声纹+发布, 不做仲裁/停用词/应和决策。   │
│  → 发布 HearingTopic（kind=started/partial/final/aborted） 到 Topic Bus         │
│  → 发布 SpeechTopic（final text） 到 Topic Bus                                  │
│  → 发射 HearingSignal（hearing=HearingTopic, deliberate=bool） 到 Signal Bus    │
└───────────────────────────┬──────────────────────────────────────────────────┘
                            │ Signal Bus（mindflow）
                            ▼
┌─ ghost 进程（framework/mindflow/hearing_nucleus/） ───────────────────────────┐
│                                                                              │
│  HearingNucleus（Nucleus, 332 行）                                              │
│    add_signal（HearingSignal）:                                                 │
│      deliberate=false → _nondeliberate_buffer（max 16, 旁听不打断）            │
│      kind=started → adapter.user_turn_opened（id） + interject.reset（）          │
│      kind=partial → stop_words.match（text）? → adapter.meta_command（"stop"）    │
│                     + interject.decide（speaking_seconds） → adapter.interject（） │
│      kind=final   → reaction.render（text, speaker） → opening_logos CTML       │
│                     + 合并 ambient side-buffer 为 context                     │
│                     → adapter.user_turn_closed（utt, logos, context）           │
│      kind=aborted → adapter.user_turn_abandoned（id, reason）                   │
│    多意图槽 peek 顺序: meta > interject > utterance                           │
│                                                                              │
│  ArbitrationAdapter（ArbitrationPort, 361 行）  ← ★防腐层★                      │
│    所有 wheel 内部依赖写法（strength=200/FATAL 绕死锁/absorb 改名/bc id 借用）  │
│    集中此单一文件。wheel 出打断原语后整文件替换, 上层零改动。                  │
│    user_turn_opened（id）  → incomplete impulse（strength=200, interrupt=True）  │
│                            + Head enter_listening CTML（经 Impulse.logos）     │
│    user_turn_closed（utt,  → complete impulse + opening_logos（reaction）       │
│                     logos, ctx） + exit_listening CTML + ambient context msg   │
│    user_turn_abandoned（id,→ complete impulse（exit_listening CTML only）       │
│                     reason）                                                   │
│    meta_command（"stop"）   → FATAL interrupt impulse（random confirm phrase,   │
│                             0.5s cooldown guard, 非空 logos 防 wait_ready）    │
│    interject（logos）       → bc impulse（complete, strength=1, interrupt=False,│
│                             借 held_incomplete_id 走 absorb 通道 t0 出声）     │
│                                                                              │
│  signal.py: HearingSignal（SignalMeta） — 单信号, 镜像 HearingTopic             │
│    name="utterance", priority=WARNING, 字段: hearing + deliberate             │
│                                                                              │
│  arbitration.py: ArbitrationPort ABC — 发言权（floor）领域模型                   │
│    五方法, 签名不含 wheel 概念词（impulse/strength 等）                          │
│                                                                              │
│  policy/（★打磨区★, 数据驱动, 499 行）:                                        │
│    contracts.py — ReactionPolicy / InterjectPolicy / StopWordMatcher ABC      │
│    reaction/ — BucketReactionPolicy（7 桶: DO/ASK/POS/NEG/EVAL/WOW/SOCIAL）           │
│                + QwenReactionClassifier（Ollama Qwen 2.5 3b, 0.8s 超时）    │
│    interject/ — WordPoolInterjectPolicy（说 N 秒后随机应和, 防连抽）           │
│    stop_words.py — SubstringStopWordMatcher（归一化去标点子串匹配）            │
│    config.py — 4 ConfigType, yml 留 .moss_ws/configs/hearing/                │
│                                                                              │
│  核层——事实→仲裁意图（薄）; 策略层——数据驱动（改 yml 不重启任何进程）。          │
│  → 产出 wheel Impulse → 仲裁 → Attention → frame → ghost → shell             │
└──────────────────────────────────────────────────────────────────────────────┘

Framework 共享模块（不属任何单一进程）:
  framework/topics/hearing.py      → HearingTopic（跨进程总线, TopicModel 子类）
  framework/identity/attribution/   → SpeakerAttributor + ECAPA + SpeakerIndex
  framework/audio/role_transport.py → SourceAudioTransport（PCM 流 pub/sub + capture lock）
```

## 数据流一句话

`audio_capture` 持续发 PCM → `listener` 消费 PCM、跑 ASR、发 `HearingTopic`（领域事实）+
`HearingSignal`（路由指令）→ `HearingNucleus` 将信号翻译为 `ArbitrationPort` 调用 →
`ArbitrationAdapter` 将领域调用翻译为 wheel `Impulse` → 仲裁 → ghost 回应。

策略层（policy）数据驱动，改 yml 不重启任何进程；防腐层（ArbitrationAdapter）集中所有
wheel 内部依赖，wheel 出打断原语后整文件替换。

## 三条数据通道

| 通道 | 路径 | 承载内容 |
|------|------|---------|
| **PCM Stream**（Zenoh） | audio_capture → listener | 原始音频字节流，v2 自描述格式，key 为 `audio/pcm/{source_name}` |
| **Topic Bus**（Zenoh） | listener → Topic Bus | `HearingTopic`（话语生命周期事实）+ `SpeechTopic`（final 人类语音文本，跨域会话窗口） |
| **Signal Bus**（mindflow） | listener → ghost | `HearingSignal`（hearing=HearingTopic + deliberate=bool），经 `matrix.session.add_signal（）` 注入 ghost 事件循环 |

## 四层逻辑分层 vs 物理目录

物理目录跨三进程拆散，但四层逻辑分层不变。

| 逻辑层 | 职责 | 物理位置 | 归属进程 |
|--------|------|---------|---------|
| **capture** | 纯 IO + AEC，持续采 PCM 发布 | `.moss_ws/apps/sensors/audio_capture/` | audio_capture |
| **recognize** | PCM→事实：ASR + 声纹归因 + 发布，零策略 | `.moss_ws/apps/sensors/listener/` | listener |
| **nuclei** | 事实→仲裁意图（薄），单核单仲裁域 | `src/framework/mindflow/hearing_nucleus/` | ghost |
| **policy** | 数据驱动打磨区：反应/应和/停止词/热词 | `src/framework/mindflow/hearing_nucleus/policy/` | ghost |

层间只经 contracts/ 通信，禁止跨层 import。capture 层的 `AudioSource` ABC、recognize 层的
`ASR` + `TurnPolicy` ABC、nuclei 层的 `ArbitrationPort` ABC、policy 层的
`ReactionPolicy` / `InterjectPolicy` / `StopWordMatcher` ABC 各自定义在所属层的
contracts 文件中，实现方子类化即自动满足契约。
