# recognize 层:UtterancePipeline(议题 6 定稿, 2026-07-19)

> 本文记录结论**和看懂结论所需的背景**。读完不应该需要再问"为什么"。

## 0. 这个议题在说什么

recognize 层是"把声音变成关于说话的事实"的进程:从总线读 PCM → 喂 ASR 转文字
→ 发布"谁在什么时候说了什么"。它要替掉现在 1157 行的 listener/main.py 大循环
(唯一真正的重写)。对外发什么议题1/4 已定(UtteranceTopic + UtteranceSignal),
本议题定它**内部怎么组织**。

## 1. 背景知识

### 1.1 topic 与流(stream)的区别

总线两种传法,物理性质相反:

- **流** = 水管:连续原始数据(PCM 每秒 16000 采样点),单独一小段无意义,
  错过一段无所谓。适合量大、连续、单条无意义的数据。
- **topic** = 公告板贴条:离散、有结构(pydantic 字段+类型校验)的消息,
  每秒最多几条,**每条都不能丢**——丢一段音频没人察觉,丢一条"说完了"
  就是整句话蒸发。

所以:声音走流,关于声音的事实(UtteranceTopic 四种公告:started/partial/
final/aborted)走 topic。

### 1.2 现状的病

千行循环里除了"转文字"正事,平铺塞着:回声防御(散落多处 if)、字幕上屏、
麦克风音量、发信号、声纹、静音超时兜底、双通道压制……改任何一件要在千行里
找位置,时序 bug 跨特性污染(吃过亏)。

## 2. 结论①:回声防御整体删除,不迁移

原方案是"散落 5 文件的防御收敛进 AdmissionPolicy 一个文件"。定稿更进一步:
**整体删除,不要了**。

理由:回声的正解是 AEC 在采集口物理消除——纯电脑路径有 macOS VPIO(议题5),
**reachymini 机体自带回声消除**,两条路径都有物理解。麦克风口就没有回声,
后面的代码不该再操心。落地顺序上 AEC(第2步)先于 recognize 重写(第3步)。

连锁:AdmissionPolicy(may_start/may_continue/may_publish 三决策点)存在的
唯一理由是装防御,随之**取消**。若上线后仍现残余回声问题,解法在采集层补,
**绝不把 if 撒回 recognize**。(应和词禁含停止热词子串的守卫测试仍随词池
留在 policy 层,那是词面约束不是运行时防御。)

## 3. 结论②:字幕、音量一律不发——消费方自理

- **字幕**:GUI 订 UtteranceTopic 自己显示。"发布方不关心消费方"原则的直接
  应用——耳朵只发话语事实,GUI 是只读观众,不配拥有专门为它服务的代码。
- **麦克风音量**(GUI 上跳动的音量条,现由 listener 专门计算发布):音量不是
  话语事实,连新 topic 都不设;GUI 订总线上的原始 PCM 流自己算响度,零契约。

## 4. 结论③:taps 机制取消,pipeline 单文件成为全部

原方案 4 个 tap(字幕/音量/回声区间重建/发信号),前三个随结论①②死亡,
只剩"发 UtteranceSignal"——而 signal 与 topic 镜像,发它就是 pipeline 广播
生命周期的**本职**(双发),不算特性。只剩一个订阅者的订阅机制无存在价值,
**taps 连同目录取消**。

最终形态:

```
recognize/
├── pipeline.py      # 状态机: 空闲 → 听写中(逐 partial 广播)
│                    #   → 收尾(TurnPolicy 判停 + attribution 声纹)
│                    #   → 双发 UtteranceTopic + UtteranceSignal → 回空闲
├── backends/        # volcengine(默认) / funasr / qwen, 只实现 StreamingASR
├── attribution/     # 声纹认人(原 framework/speaker 整包迁入)
└── app.py           # 装配: 选后端 + 选判停策略, 几十行
```

- 作废出口只剩三种:`silence_timeout`(静音超时)/ `mute_flush`(用户按了
  静音,听写中的半句作废)/ `no_text`(开口后没出字,即假开口)。
  回声类作废原因(echo/tts_barge)随防御删除,UtteranceTopic 的 abort_reason
  注释同步修订(字段本身是 str,契约不变)。
- 逐句 try + 静音超时合成 final 保留(2026-07-17 故障学来,测试钉住)。
- 判停语义归 TurnPolicy(议题3),换后端不再等于换对话节奏。

## 5. 结论④:迁移等价性验证——录音基线对比,volc 为基准

1. 重写**之前**:拿几段真实录音(普通对话/含停顿/含热词各一)喂旧 listener,
   把输出事件序列存成基线;
2. 重写后同样录音喂新 pipeline,比对:事件顺序、final 文本、作废原因;
   **时间戳不比**(毫秒级抖动,比了全是假警报);
3. **以 volc(线上默认后端)为基准跑**——测试测的是线上真实跑的东西;
   funasr/qwen 只是额外实现,做冒烟即可。云端非确定性靠同录音多跑观察
   稳定字段处理。
