# 听觉域目标架构

> 2026-07-19 从零制定,不遵循当前实现。核心设计原则:
> **每个会被"打磨"的东西,必须被隔离成可独立演进、可独立评测的单元,打磨它不碰别人。**
>
> 判断标准:换麦克风只动采集层,换 ASR 只动识别层,改一句垫话不重启任何音频进程。

## 一、总体分层:四层 + 一个隔离舱

```
┌────────────────────────────────────────────────────────────────┐
│  策略层 policy/     人格与交互决策(数据驱动, 热改, 带评测集)      │
│    reaction 反应桶 · filler 垫话 · interject 应和 · 停止词/ASR热词 │
├────────────────────────────────────────────────────────────────┤
│  感知层 nuclei/     Utterance 事实 → 仲裁意图声明                │
├──────────────── ArbitrationPort(隔离舱, 唯一 wheel 耦合点) ─────┤
│  识别层 recognize/  PCM → 事实(文本/说话人/时刻), 不含任何策略    │
├────────────────────────────────────────────────────────────────┤
│  采集层 capture/    纯 IO: 设备/AEC/闸门 → 自描述 PCM 流         │
└────────────────────────────────────────────────────────────────┘
         层间只经 contracts/ 通信(topic + abc.ABC), 禁止跨层 import
```

## 二、目录架子(落位 `src/framework/hearing/`)

```
src/framework/hearing/
├── contracts/                  # 稳定契约区 — 改这里需评审, 其他随便改
│   ├── audio.py                #   PcmFormat(rate/channels/dtype) + PcmChunk(自描述, 消灭44100硬编码)
│   ├── utterance.py            #   UtteranceTopic: 唯一话语契约
│   ├── signals.py              #   UtteranceSignal: 唯一听觉信号(镜像 UtteranceTopic, 议题4)
│   ├── asr.py                  #   StreamingASR(ABC) + TurnPolicy(ABC) — 判停语义独立于后端
│   ├── speaker.py              #   SpeakerAttributor(ABC): audio → (speaker_id, embedding, score)
│   └── arbitration.py          #   ArbitrationPort(ABC): 发言权模型五方法(议题4, 签名不含 wheel 内部概念词)
│                               #     user_turn_opened/closed/abandoned + meta_command + interject
│
├── capture/                    # 【进程1】只管电脑本地外设(议题2: 设备所有权划界)
│   ├── source.py               #   AudioSource(ABC): start(transport)/stop + 自报格式(议题5: MOSS 原生推模式)
│   ├── sources/
│   │   ├── miniaudio_source.py #   Mic Air / 内置麦
│   │   └── macos_vpio.py       #   Swift 子进程封装, AEC 在这一格解决(议题5: stdout 管道+首行 JSON 自报格式)
│   ├── gate.py                 #   现 mic_gate 平移(它是对的)+ GatedRoleAudioTransport
│   │                           # 注: 进程装配(原架子图中的 app.py)不进 hearing —— 2026-07-19
│   │                           #     阶段2 实施时用户裁决: Matrix 入口/env 解析/热键接线留在
│   │                           #     .moss_ws/apps/sensors/audio_capture/main.py, hearing 只放库代码
│                               # 注: 瑞奇板载麦(ambient)不在此 —— 发布权归 host cell
│                               #     (机体连接唯一持有者), 走同一流契约, 见
│                               #     design/audio-stream-contract.md
│
├── recognize/                  # 【进程2】(议题6 定稿: taps/admission 取消, 比初稿更薄)
│   ├── pipeline.py             #   UtterancePipeline: 生命周期状态机, ~200 行
│   │                           #     空闲 → 听写中(逐 partial 广播) → 收尾(TurnPolicy 判停
│   │                           #     + attribution 声纹) → 双发 UtteranceTopic+UtteranceSignal → 空闲
│   │                           #     作废出口三种: silence_timeout / mute_flush / no_text
│   │                           #     回声防御无 —— AEC 在采集口物理解决(VPIO + reachymini 机体自带)
│   ├── backends/               #   volcengine.py(线上默认) / funasr.py / qwen.py, 只实现 StreamingASR
│   ├── attribution/            #   ← 原 framework/speaker/ 整体迁入(ECAPA/聚类/声纹库/recognizer 插件)
│   └── app.py                  #   进程入口: 选后端 + 选判停策略, 几十行
│
├── policy/                     # 【ghost 进程内, 或独立可热载】★ 打磨区 ★(议题7: 热改=mtime 检查重读)
│   ├── reaction/               #   第一反应分类(议题7 正名, 原"intent"误导——不路由功能, 只选第一声反应语气)
│   │   ├── classifier.py       #   ReactionClassifier(ABC): text → (type, emotion) 双标签
│   │   ├── qwen_ollama.py      #   现 1.5b 实现, 一次调用吐双标签; 换 3b/云端/生成式 = 新文件
│   │   ├── buckets.yml         #   二维桶(倾向方案未定稿): 类型维→垫话池, 情绪维→表情池, 组合覆写表
│   │   └── eval/               #   评测集 + 跑分脚本(收编 filler_bucket_eval), 两维准确率×p50/p90 延迟报表
│   ├── filler/
│   │   ├── renderer.py         #   (type, emotion) → logos(emotion CTML + 垫话), 防连抽在此
│   │   └── eval/               #   垫话人工盲评清单 + 热词子串守卫测试
│   ├── interject/              #   应和(原名 backchannel, 议题4 改名)
│   │   ├── policy.py           #   应和决策: 耳核报的说话时长 + ghost 状态 → 是否/用何词
│   │   └── words.yml           #   应和词池(禁热词子串守卫测试随迁)
│   ├── stop_words.yml          #   停止词(硬停口令, 供耳核 partial 匹配; 词→命令映射, 留扩展位)
│   └── asr_hotwords.yml        #   ASR 识别提示热词(专名/术语; 人名运行时自 PersonRegistry 合并)
│                               #   注: 两表场景完全不同, 不共用"热词"一名(2026-07-19 用户裁决)
│
└── nuclei/                     # 感知核(议题4 定稿: 单核, 详见 design/arbitration-nucleus.md)
    ├── hearing_nucleus.py      #   HearingNucleus: 唯一耳核, 从零写不继承 AudioNucleus, ≤200 行
    │                           #   started→turn_opened; partial→热词匹配→meta_command
    │                           #   + 时长推导→interject; final→filler policy→turn_closed;
    │                           #   aborted→turn_abandoned; ambient 只进 side-buffer
    │                           #   显式多意图槽(peek 序: meta > interject > utterance)
    └── arbitration_adapter.py  #   ArbitrationPort 的 wheel 实现: 强度200/FATAL绕死锁/absorb改名
                                #   ——所有内部依赖写法+发言权状态机集中在这一个文件, wheel 出原语后整文件替换
```

注:speaker 合并依据——依赖验证为干净单向(speaker→identity, 无反向),消费方全部是
听觉域代码。speaker 是 identity 扩展点 Recognizer 的声音模态实现者,按"实现归属能力域,
契约归属被扩展方"迁入。identity 保持独立;VoiceRecognizer 注册进 IdentityService
发生在 .moss_ws 装配层,identity 对 hearing 零依赖。

## 三、话语契约(议题 1 定稿, 2026-07-19)

设计原则(已写入项目 CLAUDE.md):**topic 契约领域内聚,发布方不关心消费方**——
每个字段/事件的存在理由只能是领域事实,不能是"某消费者需要它"。

查证事实:wheel 只有 3 个 topic(AudioRuntimeTopic/SpeechTopic/GhostStateTopic)+
Signal 信封 AudioSignal(action: SPEECH_STARTED/SPEECH_FINAL/WAKE_WORD/AUDIO_ALERT)。
SpeechTopic 是**跨域会话流契约**:wheel speech_module(ghost TTS 侧)每句也发布
SpeechTopic(role='ghost'),TopicWindow[SpeechTopic] = 会话上下文窗口,human/ghost
同流;且 docstring 明确 final-only("No delta/incremental updates")。

因此**不做"合三为一"**(原方案会把 ghost 的话踢出会话窗口),改为双契约各司其职:

```
SpeechTopic (wheel 所有, final-only, 会话流 —— "说了什么")
  ├─ human final ← hearing 发布
  └─ ghost final ← wheel speech_module 发布
  缺 channel/turn_id/speaker_status → 子类 HearingSpeechTopic(SpeechTopic),
  topic_type() 仍返 "speech":pydantic extra=ignore 保证 wheel 侧用基类还原时
  安全忽略新字段,hearing 侧用子类还原拿全。消灭 meta.creator 偷运,零 fork。
  (同时给 wheel 提 PR 加字段,合入即删子类)

UtteranceTopic (hearing 域新建, 生命周期观测 —— "一句话正在发生什么")
  收编 TranscriptTopic + SpeakingStateTopic(均为生命周期的投影/消费方倒灌产物)
```

```python
class UtteranceTopic(TopicModel):
    utterance_id: str
    kind: Literal["started", "partial", "final", "aborted"]
    text: str = ""                 # partial/final 全量替换; started 可空(见下)
    channel: str                   # "primary"|"ambient", str 不锁 Literal
    speaker_id: str = ""
    speaker_name: str = ""
    speaker_status: Literal["matched","anonymous","unknown","skipped"] = "skipped"
    turn_id: str = ""
    ts_start: float = 0.0          # onset, primary 锚按键时刻
    ts: float = 0.0
    abort_reason: str = ""         # mute_flush | silence_timeout | no_text(议题6 修订: 回声类原因随防御删除)
```

事件流不变式:`started → partial* → (final | aborted)`,恰好一个终态。

议题 1 四个分歧点的裁决(均以领域事实论证,非消费方需要):

1. **aborted 上总线**:utterance 被中止是听觉域事实,报告它是领域完整性要求。
2. **started 独立于首个 partial,text 可空**:开口是物理事件,出字是 ASR 事件,
   二者时间上可分离(300-800ms);契约为 VAD 提前量留空间,首版实现仍可在首
   partial 时发。
3. **channel 用 str**:role 集合是 capture 层配置产物,契约不锁死。
4. **speaker_status 四态**:归因结果(命中/匿名/未知/超时略过)是识别层事实。

final 双发:SpeechTopic 进会话窗口 + UtteranceTopic 关闭生命周期——条数与现状
(Speech+Transcript)相同,但每份契约有清晰域归属。

Signal 信封不自造:直接用 wheel 现成 AudioSignal。fast_command 能否映射
WAKE_WORD action,归议题 4(ArbitrationPort)讨论。

## 四、UtterancePipeline —— 千行 main 的正确形态(议题6 修订)

main.py 乱的本质是生命周期(何时开始/结束一句话)和无关关注点(字幕/音量/
回声防御)搅在一起。议题6 裁决:无关关注点不是"整理进小模块",而是整体不要——

- **回声防御删除**:AEC 在采集口物理解决(macOS VPIO + reachymini 机体自带
  AEC),recognize 不设任何回声逻辑;残余问题回采集层解,不撒 if 进本层。
  初稿的 AdmissionPolicy(三决策点)随之取消。
- **字幕/音量不发**:GUI 订 UtteranceTopic 看字幕、订 PCM 流自算音量,
  消费方自理("发布方不关心消费方"原则)。
- **taps 机制取消**:砍完之后唯一订阅者只剩发 UtteranceSignal,而它与
  UtteranceTopic 镜像,就是 pipeline 广播生命周期的本职(双发),不算特性。
  只剩一个订阅者的订阅机制无存在价值。

```python
class UtterancePipeline:          # 唯一持有 while True 的地方, ~200 行
    """空闲 → 喂 ASR(带 TurnPolicy 判停) → 逐 partial 广播
       → final → attribution 声纹 → 双发 UtteranceTopic + UtteranceSignal → 空闲。
       作废出口三种: silence_timeout / mute_flush / no_text。
       逐句 try(2026-07-17 故障学来, 测试钉住)。不含任何 if xxx_enabled。"""
```

- 判停语义归 TurnPolicy 契约(议题3),`_iter_with_silence_timeout` 兜底随迁——
  同时解决"换后端=换对话节奏":判停参数收归 TurnPolicy 一处,后端只管流式转写。
- 迁移等价性验证:重写前用真实录音喂旧 listener 存事件序列基线,重写后同录音
  喂新 pipeline 比对(事件顺序/final 文本/作废原因,**时间戳不比**);
  以 volc(线上默认后端)为基准,funasr/qwen 冒烟。

## 五、打磨回路

意图桶和垫话能独立打磨的条件:实现可替换 + 效果可度量 + 数据与代码分离。

| 打磨对象 | 独立演进方式 | 度量 |
|---|---|---|
| 意图桶 | IntentClassifier ABC:qwen1.5b/3b/云端各一实现文件;桶定义/few-shot/桶数全在 buckets.yml | eval/ 固定评测集跑分:准确率×p50/p90 延迟,一条命令出对比报表 |
| 垫话 | 垫话池/表情池在 yml,renderer.py 只管组装与防连抽;禁热词子串是守卫测试不是人工约定 | 盲评清单 + "被 LLM 打脸率"(垫话与正式回复矛盾)抽样 |
| backchannel | 节奏参数、词池在 policy 层,改了不重启音频进程 | 真链路录音回放测试 |

测试原则(用户既有约定:真链路优先):recognize/ 用录音 fixture 直喂 pipeline 走真链路(volc 默认后端为基准);
policy/ 用评测集;capture/ 用设备回环冒烟——三层各测各的,互不 mock 对方内部。

## 六、两个关键架构决断

1. **ArbitrationPort 隔离舱是整个方案的支点。** wheel 没有打断原语是现实,短期内所有
   依赖 wheel 内部实现细节的写法(强度 200、FATAL 绕死锁、absorb 改名)不可避免——但必须全部集中在
   arbitration_adapter.py 一个文件,上层只说 `port.declare_barge_in()`。wheel 每次变更
   只有一个文件要对表;将来 wheel 出原语,替换一个适配器,四处内部依赖写法同时退役。
   这是对"不可控依赖"的标准防腐层打法。

2. **策略上移改变应和(interject)数据流向。** 现在是 listener(传感器)决定何时应和;
   新架构里传感器只发 UtteranceSignal 生命周期事实,耳核从 partial 流推导"用户已
   连续说话 N 秒"(议题4:partial 停发=沉默,不会在安静里应和),由 policy 层结合
   ghost 自己的状态决定要不要"嗯"一声——符合"耳朵只报事实"原则,也顺手解决
   交互状态机悬空(#16):需要心智状态的是策略层,它就在 ghost 进程里,直接读,
   不用跨进程契约。

## 七、AEC 方案(#8, P0)

macOS 系统级 AEC:AVAudioEngine input node 开 `setVoiceProcessingEnabled(true)`(VPIO),
系统把同一输出设备上播放的所有音频(含 sounddevice 播的 TTS)当参考信号做硬件调优的
AEC,回声/增益/降噪一起解决。Python 摸不到 VPIO,需 ~100 行 Swift 小工具:
开 voice-processing input → 消回声后 PCM 写 stdout(首行 JSON 自报格式,议题5 定稿)。
接入点:capture/sources/macos_vpio.py 封装为 AudioSource,gate/role 流全部复用,
listener 侧零改动。

拒绝的替代:speexdsp/WebRTC AEC3 软件方案——参考信号虽现成(AudioMixer.subscribe_output),
但采集(miniaudio)与播放(sounddevice)是两个独立时钟域,漂移和延迟估计要自己校,
调到能用往往比写 Swift 还费时间。

## 八、落地顺序(增量,不大爆炸)

1. **立 contracts/ + 删死代码**——UtteranceTopic/PcmChunk/各 ABC 定下来;
   删 framework/listener 整包(~3000 行,零风险)
2. **capture/ 平移 + macos_vpio 新增**——gate 和现有 source 基本平移,AEC 纯新增分支
3. **recognize/ 重写**——唯一真正的重写(千行 main → pipeline+taps),
   录音 fixture 做迁移等价性验证
4. **policy/ 抽离**——桶/垫话/词池搬进 yml + eval 收编,nuclei 变薄
5. **arbitration_adapter 收拢**——四处依赖 wheel 内部实现的写法搬进一个文件,行为不变,纯位置收敛

1、2、4 互相独立可并行;3 依赖 1;5 最后做。每步结束系统都是可运行的。
