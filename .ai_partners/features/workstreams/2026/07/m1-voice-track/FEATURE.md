---
created: 2026-07-09
depends:
- funasr-streaming-listener
- fast-response-filler
- speaker-identity-fusion
description: M1 语音链路总纲（一个月）：T2 单人绑定（常开近讲私有麦 + 翻页笔双键 逻辑静音 + 开放麦双轨，声纹后置）→ T3 聆听反馈（开麦按键事件→聆听姿态+屏幕同拍切聆听态，
  开麦窗口=对话态、静音键=对话态出口，DoA 移出 M1）→ 基3 快速响应路径（partial 命中直出 logos）→ T6 打断/委托/接管状态机（按键=声明/开口=让位/停下=取消）；对应验收点
  A1 A2 A3 F1 F2，并为 T4 跟随渲染供给语义段 ASR 契约。
milestone: M1
priority: P0
status: in-progress
status_note: T3 聆听反馈 2026-07-14 落地收口：聆听姿态+契约③ interaction_state+契约① transcript/mic_level，真机双进程集成验证通过；下一阶段基3
  快速响应
title: M1 Voice Track
updated: '2026-07-14'
---

# M1 Voice Track

> Use `moss features set-status m1-voice-track <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

M1 阶段（截止 ~2026-08-09）中，整条"耳朵→反应"链归本 workstream：
主讲人绑定、聆听反馈、快速响应、演讲礼仪协议——即推进节奏文档的
**线 B 语音**（D1-D10 MVP 交付节目 v1，D6 穿排 / D8 合拢倒排节奏，
见 Implementation Notes 首节）。
验收锚是《我给自己造了一双透明的眼睛》演示，但真验收是 **loop 打通、
能拿来给真实观众讲**（todo"每人 DoD"：从第一周用半成品练；推进节奏
v3 家人场同源）——所以每个
阶段的出口标准是"当天可用态"：T2 完 = 双麦对话可用，T3 完 = 你一开口
它和屏幕都有反应，基3 完 = 一句"停下"立刻生效，T6 完 = 整场演讲礼仪成立。
对应 `~/projects/m1/M1-features-todo.md` 的 T2 / T3 / 基3 / T6 四项与验收点
A1（聆听反馈可感）、A2（单人绑定）、A3（屏幕待机态）、F1（打断即停 1-2s）、
F2（委托应答）。

ASR 底座已就位（`funasr-streaming-listener` completed：5090 vLLM 流式，
final ≈ 语音结束后 ~1s，真 partial，热词），算力问题已随卸载解决。
本 workstream 的主战场是**消费** ASR 输出的三条线，按依赖顺序四个阶段：

1. **T2 单人绑定**（P0，无依赖，最先做）— **私有麦**（Mic Air 常开近讲 +
   翻页笔双键逻辑静音，07-11 选型）绑主讲人进响应通道，Reachy 开放麦进感知通道（感知全开、
   响应有主）；按键 = 身份 + "在对它说"意图的双重声明；主讲说话时压制
   开放麦解决重复收音；声纹只做后置确认，不上实时关键路径。
2. **T3 聆听反馈**（P0，依赖 T2）— A1 换形式：**不做 DoA/转向**（见 Key
   Decisions），主讲人开麦按键（HID 事件 ~0ms，能量 onset 兜底）→ 发
   **私有麦按键事件 topic** → **聆听姿态（与其他状态可感区分，不锁定
   抬头）+ 屏幕立即切"聆听中"**——机器人与屏幕同拍反应，触发纯靠
   通道判定，不等首 partial（~1s）。
   A3 台标呼吸态在 T3 范围内（todo 原文）：本线出"聆听中/待机"状态信号
   并负责联合验收，GUI 呈现载体依赖 T1 定向。
3. **基3 快速响应路径**（P1）— "停下/看这里/别说了"类指令在 partial 流上
   命中、不过大脑直出 logos 给躯体 channel；吸并 `filler-intent-refinement`
   （draft）的 partial 预分类方向。
4. **T6 打断/委托/接管协议**（P1，依赖 T2/T3/基3）— 状态机收敛三种驱动模式
   （AI 纯讲+渲染 / AI 辅助讲+渲染 / AI 只渲染）；F1 打断即停实测 1-2s；
   F2 "你来答"委托应答衔接屏幕上下文（B3，与 T1/T4 对齐）。

横向义务：T4 跟随渲染消费本线的 ASR 流，尽早定语义段事件契约（partial/final/
语义段边界 impulse 格式）；基5 数据采集从 T2 跑通第一天起记录会话——基5 尚无
认领，本线最小落点是保证 listener 日志 + SpeechTopic 留下 partial/final 文本、
时间戳、role、TTS 播放窗口、打断时间差（与 T6 F1 定量共用），不建采集系统。

## Design Index

- 规划视图：`~/projects/m1/M1-features-todo.md`（T2/T3/基3/T6 行）
- 验收点定义：`~/projects/m1/M1-验收锚-ai-eye演示.md`（A1 A2 A3 F1 F2）
- 推进节奏：`~/projects/M1推进节奏/M1推进节奏.md`（D1-D10 MVP 日程、
  线 B 语音 = 本线、烟2/J2/J4、MVP 降级口径）
- ASR 底座：`../funasr-streaming-listener/`（协议、partial 稳定判定、热词）
- 快速响应雏形：`../../06/fast-response-filler/`、`../../06/filler-intent-refinement/`
- 声纹：`../../06/speaker-identity-fusion/`（ECAPA + person 库）、`../../06/unified-identity/`
- DoA 设计（草稿，**M1 移出未转正**）：`../../06/spatial-listening/`

## Key Decisions

- **一个总纲 workstream，不按 T2/T3/基3/T6 拆四个。** 四项共享同一条听觉数据流
  与同一组雏形，拆开会把依赖链变成四份空壳 draft；FEATURE.md 是决策索引不是
  任务票，阶段推进在本文件内追加 section。（2026-07-09，与用户确认）
- **建在本仓库（moss-in-reachy-mini-upgrade），不建在 MOSShell 主仓库。**
  todo 原文写主仓库，但 funasr/声纹/filler 等全部上游 workstream 与实现
  （`.moss_ws/apps/sensors/listener`）都在本仓库，依赖链完整性优先。
  （2026-07-09，与用户确认）
- **T2 用物理通道绑定主讲人，声纹后置；私有麦形态 = 按键麦（PTT）。**
  主讲身份由"哪个麦"决定，不依赖声纹实时判别——声纹准确率（07-08 实测
  score 0.659，且 uv extras 剪掉 torch 会静默降级）不足以扛 A2 的关键
  路径；声纹降级为后置确认/纠错。私有麦是**带按钮的麦克风，平时静音、
  按下才说**：按键同时声明身份（我是主讲）与意图（我在对它说）——
  比常开耳机多解决一层"对谁说"的歧义（耳语/念稿/对观众讲不按键即不进
  响应通道）；且"平时静音→按下有声"让能量出现成为即时的开口信号
  （~100ms 级，先于首 partial ~1s）。（2026-07-09，与用户确认形态）
  **补记**："是否在对机器人说"的实时判断结构性不可实现——语义（内容
  不含收件人信息）、视线（无可靠注视检测）、DoA（已移出且不指向收件人）、
  韵律（不可靠）全部堵死；按键即买断这个判断。推论：观众直接对机器人
  搭话它不应答，响应必须经主讲人委托（F2）——这是设计边界，不是缺陷。
  （2026-07-10，与用户确认）
  **终局方向（记录不排期）**：私有麦/按键是 M1 对
  "对谁说"判断的买断；极致演进 = 弱化乃至丢弃私有麦，靠视觉+听觉
  联动让 ghost 自行判断收件人。reachy mini
  项目此前已定过音视觉同步 features 并实现一部分，基建未完——
  非短期可达，不进 M1。
- **FunASR 特性取舍：只再取"人名热词"，情感/音频事件（SER/AED）显式移出 M1。**
  A1-H1 无验收点需要 SER/AED，且 `serve_realtime_ws.py` 不提供该输出、
  要动服务器（5090 hands-off）。person 库人名自动下发 `HOTWORDS:` 是
  小增量高收益，纳入 T2。`--enable-spk` 会话内匿名聚类不用于身份
  （沿用 funasr-streaming-listener 决策）。
- **DoA/转向移出 M1，聆听反馈改为"通道触发的姿态 + 屏幕同拍反应"。**
  DoA 的核心假设"说话者方向 = 阵列最强声源方向"在真实演讲场景不成立：
  主讲人持私有麦（可能离机器人远），任何旁人说话都比主讲"响"，DoA 会
  指向干扰源；声纹实时判向也不通（准确率低）。A1 换形式：**按键开口
  事件**（PTT 平时静音→按下能量出现，~100ms 级即时检出，纯通道判定
  零误判）发"主讲开口" topic → **微微抬头**短姿态 + GUI 立即切
  "聆听中"——"在听"的可感反馈不依赖方向，且不等首 partial（~1s）。
  spatial-listening 保持 draft 不转正；XVF3800 AEC 盘点一并移出 M1
  （AEC 部分 07-11 已反转回 M1，见下方"播放期开放麦收音"条）。
  （2026-07-09，与用户确认）
- **F1 播放期打断的主解是私有麦，不是 AEC。** 验收锚 Beat 5 的 F1 场景是
  Reachy **正在说话时**被主讲人打断——当前架构边界（无 AEC，TTS gate 丢弃
  播放期麦克风音频）扛不住该验收。解法内生于 T2 双麦架构：按键私有麦
  近讲、物理上远离 Reachy 扬声器、回声弱，TTS gate 改为**只掐开放麦、
  播放期对私有麦保持监听**；主讲人 barge-in 走私有麦通道直达 F1
  （触发时机见"播放期打断三层语义"条）。XVF3800 硬件 AEC
  随 DoA 移出 M1（上一条；07-11 已反转回 T2 验证清单），不阻塞 F1。（2026-07-09，复查验收锚后修正）
- **快速响应命中点放 partial 流，不等 final。** final ≈ 语音结束 ~1s，对
  "停下"类指令仍太慢；partial 首次命中词表即直出 logos。误命中风险由
  词表收窄（高置信短指令）+ 仅主讲人通道生效（T2 绑定）控制。
- **ambient 感知进脑走 nucleus buffer 合并，不走 SpeechTopic。** 慢脑的
  对话历史 = memento Moment 链，输入只来自 nucleus 派发的 impulse.messages；
  SpeechTopic 无进脑消费者（发布者仅 listener 与 speech_module 两处），
  走它等于大脑永远听不见观众。BufferNucleus rebuild 时合并 buffer 内全部
  未过期 signal 的 messages（buffer_nucleus.py:149），故 ambient final 发
  AudioSignal（role metadata、长 stale）入同一 audio_nucleus buffer、
  不触发派发，随下一个 primary impulse 合并进脑——F2"你来答"的语义识别
  因此零代码：观众问题与委托指令同帧可见。拦截必须收在 `_rebuild_impulse`
  cache 构建处：mindflow rank 循环会绕过通知、直接 `nucleus.peek()` 拉取
  `_impulse_cache`（base_mindflow `_rank_nuclei`），只拦 `_notify_impulse`
  出口挡不住这条拉取路径；闸在 rebuild 则 notify、peek、3s 心跳
  `_impulse_beat_loop` 三个出口一起覆盖——ambient 永不作为触发者，
  buffer 里只有 ambient 时 cache 即 None。（2026-07-10 读码核实；
  2026-07-13 实现时发现 peek 拉取路径，拦截点从 notify 下沉到 rebuild）
- **按键麦断连不做 ambient 自动提升。** 风险 1 原降级预案（临时提升
  ambient 为响应通道）取消：断连只做检测 + 告警上屏，人工处理；
  "ambient 永不响应"成为无例外硬边界，机制上更干净。
  （2026-07-10，与用户确认）
- **按键麦形态 = 切换式静音 + 可读按键事件（形态要求不变；派发语义
  07-11 已反转，见下方"开麦窗口 = 对话态"条）。**
  形态：按一下开麦、说完再按静音，静音态无任何音频进系统。选型硬要求：
  按键事件可读（HID 直读），事件即信号——**开麦事件 = "主讲开口"**
  （T3 主触发，~0ms，能量 onset 降为兜底）；**静音事件 = "我去对观众
  说了"**（07-10 原义"我说完了"——窗口内 final 缓冲、静音合并派发——
  已由 07-11 反转废止：final 即时派发，静音键只管对话态出口）。
  每窗口只有一次开麦事件，T3 逐句抬头之忧消失（此点不受反转影响）。
  播放期开麦事件 = 打断流程的起点
  （07-10 稍后修正：按键只出聆听反馈不掐 TTS，让位挂实际开口，
  见下方"播放期打断三层语义"条）。忘按静音、按键咔哒声不做防护（信任主讲人操作）；备选硬件
  无按键事件时用"数字全零 vs 房间底噪"判静音态。
  （2026-07-10，与用户确认；07-11 派发语义反转）
  **补记（07-11 选型落地）**：实物 = Insta360 Mic Air（常开近讲音源，
  USB-C 接收器 2.4G 私有协议、48kHz/24bit——连电脑不走蓝牙，HFP
  窄带之忧消解）+ **外置翻页笔双键 HID** 做逻辑静音。Mic Air 自带键
  三击/长按切静音且大概率无 HID 上报，不满足硬要求——"按键事件
  可读"改由外置按键等价满足：**双键无状态**（一键=mic_open、
  一键=mic_mute，杜绝单键 toggle 的状态失步）；"静音态无音频进系统"
  改为**逻辑静音**——麦常开，listener 侧闸门丢弃 PCM（复用 TTS gate
  同一模式），对下游效果与硬件静音等价。静音瞬间收尾：mic_mute 后
  flush 在途 utterance、强制锁 final（07-11 稍后修正：flush 出的 final
  照常即时派发，**不做合并等待**，见"开麦窗口 = 对话态"条）。附带收益：麦物理常开 = 风险 8
  "锁定常开"档天然存在。（2026-07-11，与用户确认）
- **播放期打断三层语义：按键 = 声明、开口 = 让位、"停下" = 取消。**
  修正上条的"F1 掐 TTS 直接挂按键事件"——按键是无声动作，一按它就
  噤声体感怪。改为：**开麦按键 = 声明**（"我要说话了"→ 聆听反馈照常
  出：姿态 + 屏切聆听态，TTS 继续讲）；**实际开口 = 让位**（私有麦
  检出人声：能量 onset ~100ms 或首 partial ~1s，烟2 实测定档，1-2s
  验收线两档都过）→ TTS 停下听你——**非断点续播**：说的是别的话则
  慢脑合并理解后**重新生成**接续内容（不从原句续读），这是现有
  SPEECH_STARTED 打断机制的自然延续；**"停下"命中 =
  取消**（基3 快速路径，终止当前任务而非只让位）。三层覆盖面互不
  可替代：按键只在播放期有打断相关语义、热词还管"没在说话时停动作/
  停思考"、慢脑管一切复杂意图。副作用：开麦后未开口期间 TTS 持续
  播放且私有麦 gate off，回声混入窗口变长——风险 4 相似度兜底权重
  上升。（2026-07-10，与用户确认）
- **播放期开放麦收音：目标态 = 不 gate（AEC 实测门控）。** 反转
  07-08/07-09 的"无 AEC"口径——那是未实测的保守假设（fast-response-
  filler 收口时的推理，非事故实录），团队确认 ReachyMini 硬件
  （XVF3800）自带 AEC 且在位（控制表含 `AEC_ASROUTONOFF` 等 AEC 后
  ASR 输出通路）。且 T2 双麦架构下风险结构已变：ambient 永不派
  interrupt impulse、SPEECH_FINAL 只入 buffer——**自我打断循环在
  ambient 通道结构性不可能**，残余风险仅剩"自己的话混进 buffer 污染
  context"。改法：ambient 实例目标配置 = 播放期继续收音（gate off），
  前置验证进 T2 验证清单（TTS 播放期开放麦自转写率 +
  `AEC_AECCONVERGED`/`AEC_RT60` 读数）；兜底两层——相似度过滤
  （识别文本 vs 当前 TTS 播放文本，风险 4 同一机制扩展到 ambient）+
  实测不过退回 TTS gate（env 一行，零代码回退）。收益：解除风险 6
  "播放期观众话语丢失"的接受边界。**F1 关键路径不变**：打断仍只走
  私有麦（ambient 永不响应），AEC 只还感知完整性，不上响应通路。
  （2026-07-11，与用户确认）
- **开麦窗口 = 对话态；回合边界回归自动检测；静音键 = 对话态出口。**
  反转 07-10"静音键 = 回合边界"的派发口径：开麦窗口内 final **不缓冲、
  不等静音，照常即时派发**（07-08 已验链路原样），"说完了没"由
  stable_ticks（~1s，可调）自动判定。**按键只管"对谁说"（open = 我在
  跟它聊 / mute = 我去对观众说了），不管"说完没"**——一个窗口跨多轮
  问答：你问它答、开口打断、"停下"、追问全在窗口内完成，不需要每回合
  按键。mic_mute 仍一键两用：flush 在途 utterance 照常派发（最后一句
  不丢，还省掉 ~1s 稳定等待）+ 闸门关闭。动因：按回合按键在对聊节奏下
  不可接受（每轮两次）；且演出结构里对它说的话本来就短，抢答风险小。
  代价 = 窗口内长句停顿 >1s 被提前派发（抢答）——第一道解法是调参
  `FUNASR_STABLE_TICKS`（"半句切断"节解法 1，按主讲人语速实测定档），
  恢复路径 = "停下"+重说。**连带撤销：句中 backchannel 整体移除**
  （见 T3 步骤 5）——对话态内 final 即派发，它的回应就是回答本身；
  对观众讲述（静音态）时它出声应和，用户明确不要。附带收益：宽限窗
  合并派发、filler 触发点搬迁两项改动取消，mute 收尾 = 现有 EOF flush
  路径原样。（2026-07-11，与用户确认）
- **按键硬件落定 = 无线四键小键盘（快捷键）；默认态反转 = 启动即静音。**
  修正 07-11 选型的两处口径：① 外置按键实物从翻页笔双键换为**无线
  四键小键盘**，触发走系统快捷键→pynput 全局热键——**热键路径即真机
  路径**，不再是 stub 过渡（hidapi 设备层直读方案随翻页笔一并撤销；
  page_up/page_down 绑定保留不碍事）。双键无状态语义不变：一键映射
  ctrl+o=mic_open、一键 ctrl+p=mic_mute；余下两键闲置备用（T3/基3 若
  需专键再启用）。source 字段口径：快捷键触发统一报 `stub` 不改——
  下游只认 event 不认 source，改名收益为零。② 默认态从"启动即开"
  反转为**启动即静音、按键才开麦**（标准 PTT 语义）：实现落在
  mic_key 发布侧——**静音态心跳**（静音期间每 2s 重发 mic_mute，
  open 后停发；闸门只看最新一条，重发幂等）。不用"启动单发一条"：
  TopicWindow 是活订阅无回放，若发布落在 listener 订阅建立之前即
  永久错过 → 空窗口=恒开、首句裸奔（理论竞态——实际 bringup 里
  mic_key 排末位、listener 订阅在 ECAPA 加载前建立，未实测触发；
  心跳的现实收益是覆盖 listener 中途重启）。
  open 不心跳——其 ts 是 T2-5 onset 锚点，重发会污染。**listener 的
  "空窗口 = 恒开"语义原样保留**，无发布者部署零影响的性质不变，
  闸门零改动；心跳顺带覆盖 listener 中途重启场景。连带修正：07-11
  "麦物理常开 = 风险 8 锁定常开档天然存在"的附带收益，现需按一次
  open 才成立。（2026-07-14，与用户确认）

## Implementation Notes

### 推进节奏对齐（线 B · D1-D10 MVP，2026-07-10 增）

本线 = 推进节奏文档的**线 B 语音**（负责人南浩东），线内验收点映射：
B-1 拾音链路 ↔ T2、B-2 聆听反馈 ↔ T3、B-3 热词打断 ↔ 基3(MVP档)+F1、
B-4 委托通路 ↔ T6·F2。四阶段依赖顺序不变，但节奏由 D 日程倒排：

- **D2 定案会（接口冻结，此后各线互不等待）**——本线需带三份草案到会
  （字段冻结稿全在"横向接口"节）：① T4 语义段事件契约（送线 A）；
  ② **私有麦按键事件 topic**（原"主讲开口"，线 A GUI 聆听态与 T2 压制
  同源消费）；③ 状态 topic（A3 呼吸态 + J2 屏端停 + thinking 状态底座）。
  同时**同步术语**：节奏文档线 B 仍写"蓝牙耳机"（早于选型决策），
  D2 对齐为 Mic Air 常开 + 翻页笔双键逻辑静音口径（影响 E 剧本线的
  按键动作设计——主讲人
  何时按键是台词骨架的一部分）。
- **D5-D6 烟2"打断广播三端"（F1 冒烟，提前于 T6）**：声/体/屏**同秒停**
  拉通一次，不求质量——T2 双实例半成品 + primary gate OFF + 现有
  interrupt impulse 链 + interrupted 状态 topic 上屏。屏端是第三端：
  F1 不只停声与体，**状态 topic 必须同拍通知 GUI**（T3 步骤 3 的
  状态机制因此被烟2 依赖，不能排在 D6 后）。
  **烟3"答题引用现场"（D6，线 C 主导）的输入路径也在本线**：
  "你来答"经 primary 进 ghost（B-4）+ 观众提问经 ambient 进 context
  （T2 步骤 4）——两件都需 D6 前半成品可用。
- **D6 晚穿排（节目 v0）**：T2 双麦对话可用态参加，缺件人工顶替。
- **D7 线内验收**：B-1~B-4 逐项过；没过的当晚 PM 拍板降级，不硬扛。
- **D8 合拢**：J2（喊停即全停）、J4（谁主讲屏听谁 + 现场感证明——
  A2 是现场感证明的一半）；J1（人讲画面跟）消费本线 ASR 流，契约
  D2 冻结后线 A 自走；B2/F1 定量指标以 D8 实测数据定。
- **MVP 降级口径（推进节奏文档拍板）**：基3 MVP = **热词硬停顶替**——
  词表可收到"停下"一个词、映射只做"中断+TTS 停"，"看这里"等完整
  词表与映射进打磨期；A2 允许拾音档位差（"旁人说话它转头不理"非
  MVP 硬指标）；F4 收窄为本场引用（利好 F2 降级路径：memento 本场
  上下文即达标）；基5 降为 PM 每日例行——本线日志落点义务不变。

### 现状锚点（代码实况，2026-07-09 复核；行号 2026-07-12 对齐 dev 合并后的 listener，07-13 T2 落地后有漂移，锚以函数/日志名为准）

- listener 主循环 `.moss_ws/apps/sensors/listener/main.py`：单 source
  （MatrixAudioTransport ← `sensors/audio_capture` PCM）；backend 选择 :263；
  SPEECH_STARTED 在首个非 final 结果触发 :418，**后续 partial 仅日志
  :410——这就是基3 的接入点**；SPEECH_FINAL → ECAPA 声纹归属（0.5s 超时退
  unknown :465）→ SpeechTopic + SPEECH_FINAL signal :434-515。
- TTS gate 三道 + cooldown：pre-call 等待并 drain :367、pump 中 abort :128、
  post-call 窄竞态 :444、发布后 500ms cooldown :520。
  **`LISTENER_DISABLE_TTS_GATE=1` 按进程关闭 :234——双实例架构下
  "只掐开放麦"零代码：私有麦实例设此变量即可**（修正此前"需拆 gate"的判断）。
- 消费端：`src/framework/mindflow/filler_audio_nucleus.py`
  （home mode `nuclei.py` 以同名 `audio_nucleus` 覆盖 stock）。
  SPEECH_STARTED → incomplete impulse（interrupt=True）**即时**派发（零延迟
  barge-in）；SPEECH_FINAL → 锁外异步填 impulse.logos（垫话）再派发。
  **logos 直出躯体的通路已被 filler 验证**：nucleus 填 logos → articulator
  t0 发 command_logos → shell 执行。
- **ASR 后端同构切换已现成**（funasr 仅局域网可用，外网场景需切换）：
  listener 三后端（volcengine/qwen/funasr）同一
  `ASR` contract，`LISTENER_ASR_BACKEND` 一行 env 切换，backend 构造
  之后 main.py 完全后端无关——外网/离场演示切 volcengine 云端（含
  ContextualVolcengineASR 热词与上下文注入），无需内网穿透。差异面
  只在 final 时序手感（volcengine ~700ms vs funasr stable_ticks ~1s，
  stable_ticks 定档实测按所用后端做），基3 词表命中在后端无关层，
  切后端零改动。

### 全链路图（T2/T3/基3/T6 在同一条数据流上的位置）

```text
════ 音源层（T2 · A2 单人绑定）═══════════════════════════════════════════

   主讲人                                其他人 / 环境
     │                                       │
 Mic Air 近讲（物理常开）             Reachy 开放麦（XVF3800 四麦阵，
     │ [翻页笔双键 HID ─► 契约②]        硬件 AEC 消自声）
     ▼                                       ▼
 audio_capture（设备A）              audio_capture（设备B）
 （一进程双 role AUDIO_CAPTURE_ROLES/LISTENER_ROLES=primary,ambient，07-14
  薄壳合并；REACHY_AUDIO_DEVICE 双实例显式指定，禁 default 捡到 Mac 内置麦）
     │                                       │
     ▼                                       ▼
 listener·role=primary                listener·role=ambient
 · TTS gate OFF → 播放期保持监听      · TTS gate 目标 OFF（AEC 实测
 · 逻辑静音闸门（mic_muted 丢 PCM；     门控，不过则退回 ON）
   mic_mute 时 flush 在途句）         · 结果只发感知级 signal
 · 主讲 utterance 中 ──压制──►          （不 interrupt）  "感知全开、
 · FUNASR_HOTWORDS = person库人名                          响应有主"
   + 项目术语（两路 WS per-connection 各自下发）
     │                                       │
     ▼                                       ▼
 FunASR WS ×2（5090 vLLM，RTF<0.08，final ≈ 语音结束后 ~1s）
 （外网/离场：LISTENER_ASR_BACKEND=volcengine 一行切换，下游全不变）

════ 识别流（listener main.py 识别循环，primary 音轨）═════════════════

 首个 partial ──► SPEECH_STARTED signal（complete=False）:418
 后续 partial ──► [基3 新增] 命中词表（停下/看这里/别说了）:410
       └──► [T3 新增] 契约① kind=partial 上屏 + 音量级 ~10Hz
            （说话中聆听反馈两层，07-12，渲染归线 A）
 final(~1s)  ──► ECAPA 声纹后置归属（0.5s 超时退 unknown）:465
                  └──► SpeechTopic + SPEECH_FINAL signal :434-515

════ 消费层（nucleus → mindflow → shell）═════════════════════════════

 primary SPEECH_STARTED ─► incomplete impulse 即时派发 ─► 慢脑让位
   ├ 思考期打断：已验（stop_reason: interrupted）
   ├ 播放期打断：靠 primary gate OFF 成立 ──────────── T6 · F1（1-2s）
   └ ambient SPEECH_STARTED 不派 interrupt（nucleus 分流拦截）
 （T3 姿态/屏幕不挂此处——由契约②按键事件驱动，见"状态外化"层）

 [基3] 命中 ─► complete impulse 直接填 logos=CTML ─► articulator t0
   └ 复用 filler 已验通路；仅 primary 生效 ─────────── 基3 · 快速响应

 primary SPEECH_FINAL ─► filler 垫话填 logos ─► 即时派发 ─► 慢脑接续（已验）
   （对话态内每轮 final 一派，回合边界 = stable_ticks 自动判定，07-11 口径）
   └ "你来答" ─► ghost 正常通路 + 屏幕上下文(B3) ────── T6 · F2
 ambient SPEECH_FINAL ─► 只入 buffer（长 stale，永不派发）
   └ 随下一个 primary impulse 合并进脑 ──────── F2 语境 / F4 本场引用

════ 状态外化（T3 · A1 姿态 + A3 屏幕同拍反应）════════════════════════

 开麦按键事件（HID ~0ms，能量 onset 兜底）─► 契约②私有麦按键事件 topic
   ├─► 聆听姿态短动作（可感区分，不锁定抬头、不判方向）
   └─► GUI 立即切"聆听中"视觉态（台标呼吸态；载体依赖 T1，
       本线出信号 + 联合验收）——人一按键，机器人和屏幕同拍反应
 静音按键事件（HID）─► 对话态出口：flush 在途 utterance 照常派发 ─► 闸门关
 SPEECH_STARTED/FINAL + TTS 播放态 + interrupt 事件
     ─► listening/idle/interrupted 状态维护（interrupted → 烟2/J2 屏端停）

 （DoA/转向：移出 M1，spatial-listening 保持 draft；XVF3800 AEC
   已随 07-11 反转回 M1 = T2 验证清单实测门控，见 Key Decisions）
```

### T2 单人绑定 — 具体实现

1. **定双实例音源接法**（第一步）：设备选择已有——`sensors/audio_capture`
   的 `_DeviceSelectingCaptureSource` 按 `REACHY_AUDIO_DEVICE` 环境变量
   选设备（main.py:24-45）。剩余未知只有"双实例是否撞同一 topic/设备锁"：
   两套 audio_capture+listener 以不同 env 拉起（或建薄壳第二 app 如
   `sensors/listener_ambient`，复用同一 main），实测定形态。（落地初为薄壳、
   2026-07-14 收敛为一进程双 role，见 T2 落地记录 1）
2. **listener 加 `LISTENER_ROLE=primary|ambient`**：main.py 读 env；
   role 写进 SpeechTopic（现有 `role` 字段或新 metadata）与 AudioSignal
   metadata——**不动 ghoshell_moss 核心**，信号语义靠 metadata 传递。
3. **primary 实例配置**：`LISTENER_DISABLE_TTS_GATE=1`（main.py:234 现成
   机制）+ Mic Air RX 设备名（USB 音频设备）+ **逻辑静音闸门**（读契约②
   事件，静音态丢弃 PCM——复用 TTS gate 模式加一个条件；mute 后 flush
   在途 utterance 强制锁 final、照常派发，不做合并等待——对话态出口）；ambient 实例 = Reachy 开放麦，**目标
   同样 gate off**（播放期继续收音，AEC 实测门控，见 Key Decisions
   07-11 条；自转写实测不过则退回保留 gate，env 一行零代码回退）。
4. **nucleus 分流**：`filler_audio_nucleus.py` 按 metadata 分流——primary
   走现有全链路；ambient 的 SPEECH_STARTED 不派 interrupt impulse，
   SPEECH_FINAL 只入 buffer 不派发（机制见 Key Decisions"ambient 感知
   进脑"条）：ambient 实例 signal 设长 stale（`LISTENER_SIGNAL_STALE_SECONDS`
   分钟级，按"观众提问→你来答"的现场间隔实测）+ buffer_size 调大，
   随下一个 primary impulse 合并进脑；**膨胀有界**：长时间不碰
   primary 时 ambient 持续入 buffer——
   现机制本身就是时间窗，stale 到期自动出队 + buffer_size 上限截断，
   这两个参数即定量答案；更聪明的摘要/压缩不进 M1。拦截收在 `_rebuild_impulse`
   cache 构建处（覆盖 notify / peek / 3s 心跳三个出口，见 Key Decisions
   "ambient 感知进脑"条）。ambient 消息的呈现（慢脑如何分清"现场旁人"
   与主讲人）开工定措辞——**含匿名观众的可读命名**：本地栈已有会话内
   匿名聚类（`framework/speaker/speaker_index.py` 先聚类后识别，未登记者
   得 `cluster:<session>:<n>`，两个陌生观众自动分开），但 cluster ID 只到
   SpeechTopic 的 speaker_id，进脑 Message 的 name 对匿名者为空——
   **大脑消息里陌生观众彼此不可分**。修法：呈现层把 cluster 序号透传成
   可读 name（如"现场观众1/观众2"）。`CLUSTER_THRESHOLD=0.30` 为真人音
   校准值，现场需再校准，分得开是 best-effort。
   **说话人分离的三层**：主讲/非主讲 = 物理通道判定（零误判，A2 本体）；
   开放麦内部谁是谁 = ECAPA 后置归属 + 匿名聚类（:465 对 ambient 实例
   免费继承，utterance 级 diarization 已够 M1，unknown 仅质量不足兜底）；
   utterance 内重叠分离不做（无验收点需要，FunASR `--enable-spk` 不接）。
   准确率提升归 speaker-identity-fusion/unified-identity 后续，M1 不承诺。
5. **压制开放麦**：primary utterance 进行中压掉 ambient 通道，解决同一
   句话双通道重复入系统。**粒度 = utterance 级，不是 open→mute 整窗**
   （07-11 反转后窗口 = 整段对话态，整窗压制会丢掉它回答期间家人的
   插话，抵触 AEC 反转的"观众插话进 buffer"）。起点分两种：**对话态
   首句挂 mic_open 事件**（HID ~0ms，按键到开口有天然间隙，零裸奔）；
   **窗口内后续句挂 primary 能量 onset**（~100ms，与 T6 档A 同一份
   代码）或 SPEECH_STARTED（首 partial ~1s）兜底，残余裸奔期由时间戳
   追溯取消兜底（风险 3）。**终点 = 该句 primary final 落定即释放**，
   它回答期间 primary 无人说话，ambient 全开。DoA 移出 M1 后**结果级丢弃和设备级暴力关闭都可行**
   （原"保设备开"的理由是 DoA 侧信道，已不存在）；结果级仍是首选——
   零延迟恢复、无设备状态管理，窗口一过旁人说话立刻进感知。
   协调机制候选：primary 发 speaking 状态 topic，ambient listener
   订阅后自持 gate；或 nucleus 侧按时间窗压制。开工实测定。
6. **人名 + 术语热词**：main.py 里 `person_registry` 的构造（:332）提到
   backend 构造（:263）之前，人名 join 进 `FUNASR_HOTWORDS` 默认值
   （engine 支持每 utterance `HOTWORDS:` 动态下发，也可运行时更新）。
   **项目术语一并进默认热词表**：莫斯/MOSS、Reachy、
   Ghost、CTML 等——防"moss→mos/most"类劣化；funasr-streaming-listener
   已实测热词有效（"莫斯"→"陌生"被修正），primary/ambient 两路 WS
   per-connection 各自下发。
7. **验证**：双进程集成测试（沿用 chatroom 验证法，不写单测）——两实例
   同跑，主讲人经私有麦说话→响应，旁人经开放麦说话→只进感知；
   TTS 播放中主讲人开口→打断（F1 前置验证）；**stable_ticks 对聊定档**：
   按主讲人真实对聊语速实测 `FUNASR_STABLE_TICKS` 1 vs 2 的抢答率
   （对话态反转后的第一道防线，见"半句切断"解法 1/1.5 阶梯）；
   **AEC 门控实测**：
   TTS 播放期 ambient gate off 跑一轮，统计自转写率（转写出机器人
   自己话的比例）+ 读 `AEC_AECCONVERGED`/`AEC_RT60`——判定 ambient
   播放期收音是否成立（Key Decisions 07-11 条），不过退回 gate。

### T2 落地记录（2026-07-13，七步全落地，双进程集成验证通过）

设计留给开工的待定项定案与实测效果：

1. **双实例形态**（步骤 1 实测定）：初版 = 薄壳 app（`sensors/audio_capture_ambient`
   / `sensors/listener_ambient` 壳内强制 role env 后 runpy 执行原 main），
   一份代码两实例绕开 Matrix per-app-dir 进程锁。**2026-07-14 收敛为一进程双
   role（commit 3a882e4）**：一个 app 目录 = 一进程 = 一 cell，锁问题消失，
   薄壳删除，改为主 app 内按 `AUDIO_CAPTURE_ROLES` / `LISTENER_ROLES`（默认
   `primary,ambient`）跑双 role pipeline；listener 双 role 共享一份 ECAPA
   （省 ~235MB，embed 加 threading.Lock 串行），匿名聚类仍按通道独立。env
   落点 `.moss_ws/.env`（Mic Air 设备名 + funasr 后端；role 变量已删，由默认
   值起双 role，单 role 调试设 `LISTENER_ROLES=primary`）。
2. **role 载体**（步骤 2）：SpeechTopic 借 `meta.creator="listener/<role>"`
   （pydantic extra=ignore 加不了新字段），Signal 用 metadata 顶层
   `channel` 键；nucleus 按 channel 分流。
3. **契约② 全链路**（步骤 3）：topic 落 `src/framework/audio/mic_key.py`
   （source 枚举按"只增不改"加 `stub`）；发布者定为独立小 app
   `sensors/mic_key`——stub 兼真机：stdin o/m/q + pynput 全局热键
   （ctrl+o=open / ctrl+p=mute；ctrl+m 弃用——终端里即回车会误触 TUI；
   page_up/page_down 已预接，翻页笔到手即插即用），home mode bringup
   自动拉起。实测：mute→闸门关 ~30ms；句中 mute 76ms 内锁 final
   照常派发；turn_id 正确串联。`LISTENER_MIC_GATE=0` 关闸门；
   空窗口 = 恒开，无发布者部署零影响。
4. **nucleus 分流落地 + 两处实现期修正**（步骤 4）：拦截点从 notify
   下沉 `_rebuild_impulse`（peek 拉取路径，见 Key Decisions 07-13 补记）；
   incomplete pop 后 ambient 缓冲存活修复。匿名命名落呈现层：
   cluster N→"现场观众N"、无归属→"现场旁人"，已登记者保留真名。
5. **压制开放麦定案 = primary 发 speaking 状态 topic + ambient 结果级
   丢弃**（步骤 5 两候选实测定前者）：`src/framework/audio/speaking_state.py`
   `SpeakingStateTopic`（started/ended + utterance_id）。started.ts 为
   回溯 onset——对话态首句锚 mic_open 按键时刻（零裸奔），后续句
   SPEECH_STARTED − `LISTENER_SUPPRESS_LEAD`（默认 1s，能量 onset 起点
   未做，等 T6 档A 代码再共享）；ended 在 final/TTS abort/mute flush/
   静音超时一律发（不发会误压后续旁人话语）。ambient final 与任一
   区间重叠即整句丢弃，`LISTENER_SUPPRESS_PRIMARY=0` 关。实测：
   主讲重复句 8/8 全压（开放区间命中与关窗后时间戳回溯两路径均验），
   主讲说完旁人紧接开口照常进感知。
6. **默认热词**（步骤 6）：identity 栈提前到 backend 构造前，默认表 =
   person 库人名 + `_PROJECT_HOTWORDS`（莫斯/幽灵/MOSS/Reachy/Ghost/
   CTML）+ `LISTENER_ASR_HOTWORDS`；`FUNASR_HOTWORDS`
   **改合并语义**——env 是追加不是覆盖，
   设一个词不再挤掉人名表。primary/ambient per-connection 各自下发，
   volcengine 复用同表。实测 "你知道MOSS吗" 识别正确（此前劣化
   mos/BOSS）。
7. **验证已过/遗留**（步骤 7）：主讲→响应、旁人→只进感知+随下轮
   合并进脑、双通道去重、逻辑静音进出——已过。**遗留三件不阻塞 T2
   收口**：stable_ticks 对聊定档、AEC 门控实测（ambient 播放期 gate off
   自转写率）——均需真实对聊/播放场景，归 D 日程实测；F1 播放中
   主讲打断（primary gate OFF 配置）未专项验证，归 F1/烟2。另：
   person 库人名现值为拼音（"nan"），改中文名后热词与进脑称呼
   收益才兑现。

### T3 聆听反馈 — 具体实现（DoA 移出 M1 后）

1. **触发源 = 开麦按键事件（外置翻页笔双键 HID，07-11 选型）**：
   开麦事件即"主讲开口"时刻——hidapi 设备层直读，发**私有麦按键
   事件 topic**（契约②，~0ms，不走 ASR 链路）；能量 onset 检出
   （primary listener 进程内，~100ms，qwen 引擎已有雏形可搬）降为
   按键失灵时的兜底。这是 T3 的主触发，不是兜底。按键同时驱动机器人
   姿态与屏幕状态，不等首 partial（~1s）。SPEECH_STARTED（首 partial）
   保留为打断/慢脑链路的触发，与本 topic 各司其职。
2. **姿态反馈：聆听态与其他状态可感区分，具体动作不锁定**——核心要求
   是"听我说话"和别的场景有姿态/状态上的差异（微抬头只是候选之一，
   idle 微动/姿态定格等开工试体感；2026-07-10 用户口径；**声音候选**：
   非播放态下可加一声短垫话——"嗯？"类——作聆听应答，
   播放期不出声以免撞 TTS，开工一并试体感）。消费
   私有麦按键事件 topic 出一个短姿态
   （head 命令或现成短 move）。**派发机制开工验证**：姿态若走
   complete impulse 会每次开口拉起一轮 ghost——错。候选：incomplete
   impulse 若走 articulator logos 通路则直接填短 CTML；否则 nucleus
   绕过 impulse 直发 body channel 头部命令；第三候选（07-11 核证）：
   head 组件已有 **IdleMode 机制**（`src/moss_in_reachy_mini/components/
   head.py` `switch_idle_mode`，呼吸 idle `BreathingMove` 已在跑，
   人脸追踪也走它）——聆听态做成一个 IdleMode，`listening ⇄ idle`
   切换复用现成机制而非新造状态机。**防逐句重复**：双键逻辑静音
   下每个开麦窗口只有一次开麦事件，抬头天然一次；静音事件重置状态，
   冷却窗参数免拍。动作要求：短（<1s）、不与 TTS/运动仲裁
   冲突（自己在说/在动时跳过）。
3. **屏幕同拍反应（A3）**：同一 topic 驱动 GUI 立即切"聆听中"视觉态；
   listening/idle/interrupted 状态由 SPEECH_STARTED/FINAL +
   AudioRuntimeTopic（TTS 播放态，listener 已订阅）+ interrupt 事件
   维护（interrupted 态为烟2/J2 屏端停所需）；格式与 GUI 组对齐后定
   （D2 定案会草案③），载体依赖 T1。
   **说话过程中的持续反馈（2026-07-12 定）**：按键反馈是一次性的，
   开麦后长说话期间屏幕要持续可感"在听"。两层分工（参照 MOSShell
   PR#98 aether 的已验手法——即时性来自本地能量、语义确认来自
   partial 上屏，全程不出声）：① **partial 实时上屏**（语义确认层，
   首包 ~1s，M1 进）——契约① `kind=partial` M1 打开发布，listener
   partial 流现成（main.py:410），渲染归线 A；FunASR partial 整段
   重解码会文本回改，渲染只追加稳定前缀、尾部灰显。② **能量脉动**
   （即时层，<50ms，M1 试）——listener 侧发布 primary 音量级（能量
   已算，~10 行，节流 ~10Hz），线 A 拿它驱动聆听态视觉微动；打磨期
   实测体感，不行即关。躯体侧说话中微反应为预案（受步骤 2 姿态通路
   三候选约束，不排 M1）；出声应和维持撤销（步骤 5）。与垫话的整体
   设计接口：反馈强度不随极短语音抖动——稳定前缀渲染 + 节流即天然
   阻尼，短 final 垫话门槛见基3 步骤 6。
4. **联合验收（A1+A3 合一场景）**：主讲人开麦按键 → 机器人出聆听姿态、
   屏幕同拍切聆听态；旁人说话 → 都不动。双进程集成测试 + 真机。
5. **句中 backchannel——撤销（2026-07-11）**：07-10 曾设计开麦窗口内的
   中间 final 触发轻量应和（档0 点头 / 档1 规则稀疏出词 / 档2 小模型
   选词），前提是"静音键 = 回合边界"——窗口内 final 只缓冲不派发，
   应和填充等待感。随"开麦窗口 = 对话态"反转（见 Key Decisions
   07-11 条），窗口内 final 即时派发，它的回应就是回答本身，句中应和
   失去存在位置；对观众讲述（静音态）时它出声应和，用户明确不要。
   **整体移除，不迁移**。回合末垫话 = fast-response-filler 已有通路，
   照旧不受影响（触发点仍是每个 final 派发时，零改动）。
   说话过程中的**非声音**持续反馈由步骤 3 补位（partial 上屏 +
   能量脉动）——补的是撤销后留下的"说话中无反馈"空窗，不是恢复
   出声应和本身。

### T3 落地记录（2026-07-14，1-4+联合验收全落地，真机双进程集成验证通过）

设计留给开工的待定项定案与实测效果（契约字段落地口径见"横向接口"节
"契约落地口径"）：

1. **触发源**（步骤 1）：契约② mic_open 事件为主触发照设计落地
   （mic_key app pynput 热键即真机路径，见 Key Decisions 07-14 条）；
   能量 onset 兜底未做（留待 T6 档A 代码共享），状态机侧以
   `speech_started`（首 partial）作 idle→listening 的无按键部署兜底。
2. **姿态定案 = IdleMode 第三候选**（步骤 2 三候选实测定）：
   `IdleMode.listening` + `ListeningMove`（0.6s 过渡到专注位：微抬头
   pitch -8°、天线竖起 ±40° 后小幅微颤——定住无呼吸起伏，与
   BreathingMove 可感区分）。**形态从"一次性短动作"改为持续姿态**：
   enter 挂 mic_open、exit 挂 mic_mute，开麦窗口内全程保持——"防逐句
   重复"命题随之消失。head `on_idle` 派发循环重构为事件中断式
   （`asyncio.wait` FIRST_COMPLETED），顺带修掉既有 bug：无限时长
   Move（呼吸）播放期间 `set_idle` 永不生效。接线在 host cell
   channel.py（MicKeyTopic window → `Head.notify_mic_key`，线程池回调
   `call_soon_threadsafe` 进事件循环）；head_tracking 态 enter no-op、
   仅 listening 态 exit 恢复前态。垫话「嗯?」（声音候选）维持不做，
   钩子 = 消费契约③ idle→listening 迁移即可挂。
3. **契约③ 状态机**（步骤 3）：listener app 内纯状态机类
   `interaction_state.py`（无 IO 可单测）+ main.py 100ms 边沿检测 loop
   （mic 事件按 ts 增量消费、TTS 播放态边沿**特意不吃**
   `LISTENER_DISABLE_TTS_GATE`——primary 平时 gate-disabled 跑，
   状态机仍需真实 TTS 边沿）+ 5s 同 seq 心跳；`final` 在识别主循环
   SPEECH_FINAL 后内联 apply。interrupted 态定义就位、无真实触发（F1 接）。
4. **契约① 两条流**（步骤 3 说话中持续反馈）：partial/final 上屏走新
   `TranscriptTopic`（载体修正见契约落地口径）；能量脉动走
   `MicLevelTopic`，挂 `_audio_generator` 的 on_chunk（chunk meta 已带
   rms_db，零额外计算），~10Hz 节流——天然只在"开麦且未静音"期间
   有流，静音即停。两者均仅 primary/单实例发布，各有 env 开关。
5. **联合验收实录**（步骤 4，2026-07-14 真机双进程）：mic_open →
   聆听姿态 **2ms** + state=listening；说话 → partial 全量替换逐条
   上屏 + mic_level 7-9 条/s；final → thinking；TTS → speaking，播完回
   listening；mic_mute → 姿态恢复 breathing + idle，mic_level 停流；
   静音态说话只进 ambient、姿态/状态都不动（"旁人说话→都不动"等价
   场景）。边界：speaking 中 mute 直接回 idle；重复 mute 状态机去重
   （seq 不增、不发）；speaking 中再 open = 新 turn 切回 listening；
   静置心跳同 seq 重发验证通过。**遗留两件不阻塞收口**：
   ① "tracking 中 mute 不误恢复姿态"真机未构成场景（人脸未录入、
   追踪未触发），该逻辑单测已覆盖，人脸录入后顺手回归；② 启动
   bringup 窗口——listener 先于 mic_key 就绪的几秒内空窗口=恒开，
   期间说话首句会漏进 primary，首条 mute 心跳到达即自愈（07-14
   默认态反转条已载明的理论竞态，本轮实测踩中一次，量级 ~4s）。
   单测：listener `tests/test_interaction_state.py`（迁移表/seq/心跳）+
   主项目 `tests/state/test_head_listening.py`（姿态区分/中断切换/
   线程安全/边界）；调试嗅探器 `.moss_ws/scripts/t3_topic_sniffer/`。

### 基3 快速响应 — 具体实现

> MVP 口径（推进节奏 D1-D10）：**热词硬停顶替**——词表先只收
> "停下"（+近义变体），映射只做"中断+TTS 停"（即 B-3 热词打断，
> 服务烟2/J2/F1）；"看这里"等指令词表与头部命令映射进打磨期。
> 机制按下述完整版实现，MVP 只是词表和映射表的裁剪，不是另一条路。

> **实现参照 = MOSShell PR#98（aether 全双工）**："停下"类打断在
> 火山 ASR 链路已做通，listener 侧可直接搬（只搬代码不合仓库）：
> ① 词表 `_WAKE_WORDS` 9 词（立刻停下/立即停下/
> 马上停下/快停下/停下/别说了/不要说了/先停/闭嘴）；② 归一匹配
> `_wake_word_hit`（去标点空白后子串命中）；③ 命中三动作——
> AudioRuntimeTopic `device_name="interrupt"` 带外急停 +
> `new_interrupt_signal` 语义路径 + 本地 abort。**关键教训**：只走语义
> interrupt 路径打断延迟可达 ~29s（Mindflow 仅在 attention/action 边界
> 查 abort，且 TTS 已缓冲 27s 音频）——PR98 为此加 host 侧带外急停
> watcher（`_audio_interrupt_loop`，env `MOSS_ENABLE_AUDIO_INTERRUPT_
> TOPIC=1` → 直接 `shell.clear()`），并修 `BaseTTSSpeech.clear()` 连
> 后端 TTS + 播放器缓冲一起清（原实现只清文本）。**版本差距（已对
> 本仓库 .venv 核实）**：ghoshell_moss 有 `new_interrupt_signal`/
> `InterruptNucleus`，无 `_audio_interrupt_loop`/`interrupt_on_complete`，
> `BaseTTSSpeech.clear()` 在但是否清播放器未核——基3 落地二选一：
> 升级依赖拿带外急停，或先语义路径 + 实测三停延迟（PR98 教训预示
> 大概率需要带外档），F1 验收线 1-2s 是判据。

1. **listener 侧命中**：main.py 识别循环（:410）内，对每个非 final 的
   `result.text` 匹配命中词表（停下/看这里/别说了等高置信短指令，
   词表放 app 配置或 env）；命中 → 发专用高优 signal（复用 AudioSignal
   metadata 标 fast_command，**不改 ghoshell_moss 的 AudioAction 枚举**——
   改枚举要动 MOSShell 主仓库，M1 内避开）。
2. **utterance 内去重**：FunASR partial 是整段重解码（非增量），同一命中词
   会在后续 partial 反复出现——每 utterance 一次性触发标记，防连发。
3. **nucleus 出反应**：`filler_audio_nucleus.py` 收 fast_command signal →
   complete impulse 直接填 `logos` = 对应 CTML（停下→中断+TTS 停；
   看这里→头部命令）——**复用 filler 已验证的 logos→articulator t0 通路**，
   映射表放 nucleus。保持"感知产信号、核出反应"分层。
4. **命中句 final 的处置 = 放行（默认行为，不加拦截）**：命中 utterance
   的 SPEECH_FINAL ~1s 后照常派发，慢脑对"停下"自然回一句确认
   （"好的"类）——即停靠快速路径已保证，随后的简短应答**是确认反馈
   而非缺陷**（它停了且听懂了为什么停）；memento 历史天然完整。
   残余风险 = 慢脑回应可能展开啰嗦，用 persona/MODE.md 文案约束
   （被喊停后只简短确认，零代码），实测啰嗦再调；若实测确实碍事，
   降级方案 = 静音合并时窗口仅命中词则不派发、留 buffer 随下轮进脑
   （与 ambient 同一手法）。（2026-07-10，与用户确认放行）
5. **仅 primary 生效**（T2 的 role metadata 控误触发）；ambient 音轨命中
   不触发。
6. **垫话体验调优**（体验感是 DoD 的一部分，不是顺带）：起 Ollama
   （qwen2.5:1.5b）验证意图分桶（07-08 复验只走了兜底池）；随后把
   `filler-intent-refinement` 中**不依赖分类器改动**的部分在本阶段做掉——
   逐句过 `FILLER_BUCKETS` 的 phrases，删/改越权预设用户处境的措辞
   （EXCITED/PROUD/GRATEFUL 是重点），标准沿用 fast-response-filler 的
   两条硬测试（用户已说完话、大模型能自然续接）+ 不用干瘪语气词。
   桶合并（ATTENTIVE 删除、CHECK/THINK 合并）因需改分类 prompt + 重测
   准确率，仍留 filler-intent-refinement，M1 不强求。
   **极短语音的表现失调**：聆听反馈与 final 后垫话要
   整体设计——单字/语气词级的过短 final 触发垫话会显得失调；垫话
   触发加最短长度门槛（过短则跳过垫话直接进慢脑），阈值实测定，
   PR#98 有同款教训（碎片 final 丢弃）。
7. **验证**：partial 命中到躯体动作的端到端延迟实测（目标：明显快于
   final ~1s 路径）；误触发率靠词表收窄观察。

### T6 打断/委托/接管 — 具体实现

1. **F1 打断即停——三端同秒（声/体/屏，烟2 口径）**：链路件全就位后
   （T2 primary gate off + 现有 interrupt impulse 链），补两个衔接：
   ① TTS 让位——播放期开麦按键只出聆听反馈不掐 TTS，主讲人**实际
   开口**（能量 onset ~100ms / 首 partial ~1s，烟2 定档）→ interrupt
   impulse → 慢脑让位 + TTS 暂停 + 运动中止 → 回聆听态。
   **定档判据 = 误触率优先于速度**（07-11）：对话态播放期让位慢 ~1s
   几乎无感，误让位才是体验杀手（非断点续播——一次误触 = 掐话 +
   可能一条垃圾文本进脑）。partial 档对非人声环境音**结构性免疫**
   （要服务端 VAD 判出人声 + 解码出字才触发，engine 空 partial 一律
   吞掉是既有硬规则）；能量档只看音量，门响/碰杯会误触。人声干扰
   两档都拦不住：自己的 TTS 回声靠相似度过滤（风险 4），旁人凑近
   说话靠近讲物理衰减，残余接受。
   **"开口即让位"的智能感考量**：aether（PR#98）
   的口径是普通语音不打断、只词表命中才停——"一开口就打断"显得不
   智能。本线结构不同：让位只在对话态（开麦后）+ primary 通道生效，
   开口前按键已声明意图，且让位≠取消（温和停下听你，慢脑合并重想）；
   若实测体感仍显唐突，降级 = 让位也收窄到词表命中（与基3 同链路），
   排练实测定。
   "停下"命中（基3）升级为取消任务（三层语义见 Key Decisions）；② **屏端同拍**——
   interrupted/listening 状态 topic 即时发出，GUI 停"讲述中"视觉态
   （复用 T3 步骤 3 的状态 topic，烟2 前必须就位）。
   实测定量：开口时间戳（onset/首 partial）→ TTS 静音时间戳，日志统计，
   验收线 1-2s，D8 合拢（J2）实测后定数（B2/F1"实测后定"出自这里）。
2. **F2 委托应答**："你来答" final 走正常 ghost 通路，不做硬编码触发——
   语义识别交给慢脑（persona/MODE.md 文案通路，零代码优先）；
   语境衔接靠屏幕上下文 topic（B3，等 T1/T4 定格式后消费）。
   **降级路径**：验收锚原文只要求"针对刚才的语境回答"——B3 未就绪时
   F2 以对话上下文（memento）过验收，屏幕衔接为增强，不被 T1/T4 卡死。
   **慢脑"不回应"的可达性开工验证**：委托口径预设
   慢脑可自主选择回一声或沉默（如让位后 flush 进脑的"行了行了"），
   这要求链路允许空输出轮次（无 TTS）——未验证过；不可达则兜底 =
   persona 收敛为最短确认应答。
   **隐式前提**：观众的提问经开放麦（ambient）进系统——F2 能"接住刚才的
   语境"依赖 T2 步骤 4 的"ambient SPEECH_FINAL 进 context"，T2 实现时
   ambient 不可裁掉 context 注入。
3. **三种驱动模式**（AI 纯讲/辅助讲/只渲染）：优先 MODE.md/persona/macro
   零代码通路表达模式差异，状态机代码只管"当前模式 + 切换"；模式切换
   指令走基3 快速路径（如"你来讲"/"我来讲"进词表）。宿主形态
   （states_channel vs mode 切换）开工时按最小改动定；**模式切换的
   状态设计留协作评审点**——宿主形态定案前与相关同事对齐一次。
   **打断语义随模式变**：AI 纯讲时 primary SPEECH_STARTED = 打断（F1）；
   人讲模式（辅助讲/只渲染）时 primary 语音 = 正常讲述输入（T4 驱动源），
   **不派 interrupt impulse**——nucleus 派发策略需感知当前驱动模式
   （T2 分流逻辑扩一个模式维度，不是新机制）。
4. **验证**：按验收锚 Beat 5 场景整场跑——打断、追问、委托三个时刻
   连续发生，双进程集成测试 + 真机。

### 横向接口：D2 三份契约草案（字段冻结稿，带会对齐）

公共约定：三份契约由 **`turn_id`（开麦窗口 ID）** 串联——mic_open 生成、
语音事件携带、状态迁移引用、mic_mute 关闭；线 A 拿它做段落分组
（MVP 段落级跟随的天然单位）。冻结规则：**只增不改**。

**契约① T4 语义段事件**——载体沿用现有 SpeechTopic，不发明新 topic。
增量字段：`kind`（partial/final；**partial 发布 M1 打开**——说话中
聆听反馈的语义确认层，见 T3 步骤 3；env 开关保留随时可关，现状
partial 仅日志 :410 即接入点）、
`channel`（primary/ambient；`role` 保持 human/ghost 语义不动，
speech_module 同 topic 发 ghost 语音）、`utterance_id`（复用 batch_id
字段——模型里现成但 listener 现未填 :489，实现时按 utterance 生成）、`turn_id`（ambient 置空）、`ts_start`（utterance 起点，线 A
算 B2 延迟同源）。语义段边界 M1 = final（服务端 VAD 锁句即语义段）；
段落边界 = turn。契约覆盖 ambient（channel 字段已备），实现按需——
风险 8 若拍"线 A 消费 ambient 流 + 声纹过滤"路线，协议零改动。
MVP 跟随渲染是段落级（B1 降级口径），final 近似语义段恰好够用；
partial 级**跟随渲染**（J1 画面跟）仍进打磨期——partial 发布 M1 打开
只服务聆听反馈上屏，两件事解耦。**能量级低频流**（~10Hz，说话中
反馈的即时层，见 T3 步骤 3）发布载体（SpeechTopic 增量 vs 独立
轻量 topic）D2 一并定。**T4 讲述驱动源**（风险 8）
同场议：Mic Air 物理常开，静音态近讲音频 M1 先丢弃、留 env 开关
可转感知通道供 T4 渲染跟随（近讲质量，仍不反哺响应通道）；
开关时机 D2 与线 A 对齐。ambient 流 + 声纹 best-effort 过滤降为备选。

**契约② 私有麦按键事件 topic**（"主讲开口"升格版——按键 = 对话态
进出后天然载两种事件）：`event`（mic_open/mic_mute）、`source`
（hid/energy，能量 onset 兜底；07-13 落地按"只增不改"加 `stub`）、
`turn_id`（open 生成、mute 关闭）、
`ts`。消费方清单：T3 姿态（open）、GUI 聆听态（open）、T2 压制开放麦
（open = 首句压制起点；utterance 级，见 T2 步骤 5）、primary 逻辑静音闸门 + flush 在途 utterance（mute）、
基5 日志（全部）。
发布者放哪（primary listener 进程内读 HID vs 独立小 app）是线内实现
决策，不进契约（07-13 已定独立小 app `sensors/mic_key`，stub 兼真机，
见 T2 落地记录 3）。

**契约③ 状态 topic**：`state`（idle/listening/thinking/speaking/
interrupted）、`trigger`（mic_open/mic_mute/tts_start/tts_end/
interrupt——07-11 删 timeout：状态 = 最后一次按键，无静默超时自动
转移）、`turn_id`（可空）、`ts`/`seq`（单调序号，乱序
保护）。迁移图：idle --mic_open→ listening --final 派发→ thinking
--tts_start→ speaking --tts_end→ listening（窗口仍开，多轮循环）；
mic_mute（任意态）→ idle；speaking --开口让位→ interrupted →
listening（烟2/J2 屏端停即消费 interrupted）。
**thinking 态进契约但内容不归本线**：本线只发状态字段（F3"超 3s 必有
反馈"的状态底座），思考内容外化上屏归线 C，D2 说一声。**晚加入者
同步进契约**：当前状态每 N 秒心跳重发（同 seq），GUI 重启后不做状态
推断。（2026-07-10，三个开放点已定：thinking 进契约③、channel 新
字段不动 role、契约① 覆盖 ambient 实现按需）

**契约落地口径（T3 落地，2026-07-14——消费方对接以本节为准）**：

三个 topic 均已上总线，schema 在 `src/framework/audio/`（manifest 注册
`.moss_ws/src/MOSS/manifests/topics.py`），发布者均为 primary listener：

- **契约③ = `audio/interaction_state`**（`InteractionStateTopic`）：
  字段 `state` / `trigger` / `turn_id` / `ts` / `seq`。trigger 落地枚举
  按"只增不改"扩为 `mic_open/mic_mute/speech_started/final/tts_started/
  tts_ended/heartbeat/interrupt`（tts_start/tts_end 定名为过去式；增
  `speech_started` = 无按键部署的 idle→listening 兜底、`final` = →thinking
  迁移、`heartbeat` = 心跳标记）。心跳 N=5s（`INTERACTION_STATE_HEARTBEAT`），
  同 seq 重发当前态——**消费方必须按 seq 去重**（seq 未变 = 非新迁移，
  只用于迟到订阅者对齐，晚启动的屏 ≤5s 拿到当前态）。UI 映射建议：
  listening=字幕框亮起 / thinking=转圈 / speaking=播报态 / idle=息屏。
- **契约① 上屏载体修正 = 独立 `audio/transcript`**（`TranscriptTopic`），
  不是 SpeechTopic 增量——wheel 的 SpeechTopic pydantic `extra=ignore`
  加不了字段，D2 冻结稿的字段集原样搬进新 topic：`kind`（partial/final）、
  `text`（**partial 为全量替换文本，非增量——整行覆盖渲染，勿拼接**）、
  `utterance_id`（一句一 id，字幕行定位键；final 到达即冻结该行）、
  `turn_id` / `channel` / `seq`（句内递增，乱序留大弃小）/ `ts` / `ts_start`。
  感知链路（SpeechTopic/AudioSignal）原样不动，两者并行发布。
  `LISTENER_PUBLISH_PARTIALS=0` 可关。
- **契约① 能量级 = 独立 `audio/mic_level`**（`MicLevelTopic`，D2 待定项
  落定为独立轻量 topic）：`rms_db` / `turn_id` / `ts`，~10Hz 节流
  （实测 7-9 条/s），说话约 -30dB、安静约 -60dB。**只在开麦且未静音期间
  有流——没消息本身就是"麦关着"的信号**，不要按数据缺失处理。
  `LISTENER_MIC_LEVEL=0` 可关。

接入方式（进程内已有 Matrix）：`from framework.audio import ...` 后
`matrix.session.topics.create_window_for(Model, max_size=N)` +
`window.on_change(cb)`——**回调来自线程池**，进事件循环需
`call_soon_threadsafe`。现成参考消费者 = `.moss_ws/scripts/t3_topic_sniffer/`
（`moss script run t3_topic_sniffer`，可直接对真机跑，去重/全量替换/
频率统计逻辑齐全），GUI 侧从它抄起最快。

### 半句切断与上下文补全（横切：思考时的听觉完整性）

> 2026-07-11 更新：随"开麦窗口 = 对话态"反转（窗口内 final 即时派发），
> 主讲人侧的切断回归**活风险**（07-10 曾由"静音键 = 回合边界"消解）；
> 解法 1（调参 stable_ticks）是第一道防线，按主讲人语速实测定档，
> 恢复路径 = "停下"+重说。ambient 通道与跨说话人场景同样适用本节解法。

一般原则：**慢脑每次开始思考，应拿到当下听觉世界的完整快照——所有通道
（primary/ambient）、所有人：已说完的 + 正在说的**。两个具体场景：
主讲人句中停顿被提前判 final（`FUNASR_STABLE_TICKS=1` 的 partial 稳定
判定 + 服务端 2s VAD），慢脑拿半句开始思考；以及多人场景下 C 的话触发
思考时，A 正对 B 说到一半，慢脑看不见 A 的半句。
现有机制已兜住的部分：续说触发 SPEECH_STARTED → 思考期打断（已验）→
重新思考时前后半句都在历史里；ambient SPEECH_FINAL 走感知级进 context
（T2 步骤 4），别人**说完的**话下一轮思考天然可见。
缺口 = 慢脑把切断的两条消息当两轮对话读、停顿过久时半句已被答掉、
**正在说的 partial 对慢脑完全不可见**（main.py:410 仅日志）。
解法按成本从低到高，T2 跑通后按实测上：

1. **调参**：`FUNASR_STABLE_TICKS` 1→2（final 多等 ~1s），切断率 vs
   尾延迟实测权衡；私有麦通道可与开放麦取不同值。
   **解法 1.5（预案，抢答实测频繁才上）——尾部完成度自适应 ticks**：
   stable partial 定稿前看尾部形态——终止标点/疑问尾（。？！/吗/呢/吧）
   → 1 tick 照常定稿（对聊里提问占大头，走快路）；逗号/连接词尾
   （然后/就是/但是/那个…）→ 多等 1-2 ticks 再定。性质 = 查表启发式，
   **不是意图识别**：判的是"说完没"（写在话的表面）不是"对谁说"
   （结构性不可判，仍由按键买断）；语义活是服务端标点模型干的，
   客户端只看尾字。失败模式软——完整句误判半句 = 多等 1-2s，半句
   误判完整 = 退回现状不更坏。engine 内 ~10 行，只改定稿耐心、
   不动派发链路。没实测证据前不写。（2026-07-11，与用户确认为预案）
2. **续句 hint（零代码优先）**：慢脑侧加事实性提示"上一条用户消息可能是
   被切断的半句，合并理解后作答"——与 filler 已验证的
   `_FILLER_CONTINUATION_HINT` 同一手法（只陈述事实，不加禁令）。
   配套一条 persona/文案层约定：用户表达"还没说完/别急"类信号时，
   只短应或保持沉默等待，不展开回答——切断句被抢答后的表现维持
   不靠派发侧缝合（机制上必然分段），靠脑侧合并 + 打断自愈 + 这条
   语义约定三层。
3. **续句合并窗（nucleus 侧）**：final 派发后 N 秒内（N 实测定，~3s 量级）
   同 role 再次 SPEECH_STARTED→FINAL，`filler_audio_nucleus.py` 把前后
   文本拼成一条完整 impulse 再派发（复用其锁外异步派发结构）；
   若前半句思考已被打断废弃则天然无重复，若已答完则退化为普通新一轮。
   **primary 通道不上**——合并窗每句多等 ~3s，直接吃掉对话态的响应
   速度；留给 ambient/跨说话人场景。（2026-07-11，与用户确认）
4. **在途 partial 快照（跨说话人补全）**：listener 缓存各通道最新 partial
   （低频更新，不逐条发），nucleus 填 impulse 时附快照上下文——
   "（开放麦：有人正在说：'……'，未说完）"。慢脑由此知道有人话说一半，
   既能把别人的前半段话纳入理解，也获得**开口时机**的判断依据
   （"什么时候开口"命题的第一块实料）。说话人标签 best-effort
   （声纹后置，unknown 兜底），内容完整性不依赖身份准确率。

### 场景推演：已知风险与对策（2026-07-09）

按真实演讲现场逐帧推演出的风险清单，开工时对号处理
（改按键方案后已重估）：

1. **私有麦链路单点故障**（T2，最严重；07-11 选型后重估）：故障点
   拆成两个——① **Mic Air 没电/断连/超距**：逻辑静音下麦常开、主机
   持续收 PCM，断连 = 音频流消失/USB 设备异常，**与静音态（音频仍在
   流，只是被闸门丢弃）从通道上可分了**（比硬件静音形态的检测更容易）；
   listener 检测流中断 → 告警上屏，人工处理。② **翻页笔没电/失灵**
   （新故障点）：dongle 在而 TX 没电不可主动检测（按了没反应）——
   对策 = 便宜买双份备用 + 能量 onset 兜底可临时顶开麦触发（对话态
   进出退化为能量判定，降级可用）。不做 ambient 自动提升（见 Key
   Decisions，保持"ambient 永不响应"无例外）。
2. **自指演示误触发快速指令**（基3，按键方案后大幅缓解）：讲"你可以喊
   '停下'"之类引用时不按键 → 引用只进 ambient，不触发快速路径。
   残余风险 = 按键状态下说出词表词（如对它下达指令时口误），量级小；
   快速路径临时开关（env/指令）保留作兜底。
3. **压制窗前裸奔期**（T2 步骤 5，按键方案后收窄）：对话态**首句**压制起点从
   SPEECH_STARTED（首 partial ~1s）提前到**开麦按键事件**（HID ~0ms、
   T3 同源 topic），裸奔期接近零；**窗口内后续句**（07-11 utterance 级
   压制）起点退回能量 onset（~100ms）/SPEECH_STARTED，**追溯取消**
   ambient 在途 utterance（按时间戳回溯）从残余兜底升为窗口内每句的
   常规兜底。（07-13 已按此落地：首句 mic_open 锚 + 后续句 lead 回溯 +
   结果级时间戳重叠判定，见 T2 落地记录 5）
4. **私有麦回声破防**（F1）：破防场景 = 播放期开麦后未开口的窗口
   （三层语义修正后 TTS 继续播、私有麦 gate off，窗口比"按键即停"
   原设计长）。兜底权重上升：识别文本与当前 TTS 播放内容做相似度比对，像自己的话即
   丢弃（listener 已订阅 AudioRuntimeTopic，播放文本可得）。
5. ~~私有麦收到非对机器人的话~~（按键方案后消灭）：耳语/念稿/对观众讲
   不按键即不进响应通道——按键本身就是"在对它说"的意图声明。
   例外 = 人讲模式下主讲人按键讲述（T4 驱动源），语义随模式变，
   归 T6 模式状态机。
6. **机器人说话期观众话语丢失**（T2/T6，07-11 目标解除）：原口径 =
   ambient gate ON，播放期观众提问被丢、明示接受。硬件 AEC 确认在位后
   反转（见 Key Decisions 07-11 条）：目标 = 播放期 ambient 继续收音，
   观众插话进 buffer 随下轮派发进脑，Beat 5 追问不再丢。**兜底**：
   自转写实测不过 → 退回 gate，接受边界恢复、排练时追问调度在静默期
   （导演线约定保留为兜底，不提前撤）。
7. **实物到手实测清单**（T2 第一步；选型已定 = Mic Air + 翻页笔双键，
   见 Key Decisions 07-11 补记）：① Mic Air RX 的 USB 音频行为
   （实收采样率、设备名、断连表现——风险 1 检测依据）；② 翻页笔
   hidapi 设备层直读（免键盘焦点、切窗口不丢）+ 按键到 topic 延迟；
   ③ 逻辑静音闸门 + mute 后 flush 锁 final 的收尾时序；④ 双实例 =
   双 WS 连 5090，确认 serve 端多客户端并发（RTF<0.08 算力无虞，
   纯服务实现问题）；⑤ **演示机 Mac 内置麦克风必须排除**——双实例
   设备名显式指定（`REACHY_AUDIO_DEVICE`），不允许
   default 兜底捡到内置麦，演示前检查表加"系统输入设备核对"一项。
   原"蓝牙 HFP 窄带砸 ASR"之忧消解——连电脑走
   USB RX 2.4G 私有协议（48kHz/24bit），不走蓝牙。
8. **T4 讲述驱动源与静音态的张力**（跨线，对齐 T4 认领人）：主讲人对
   观众讲述（不开麦）时话音的去处——**07-11 选型后已有天然解**：
   逻辑静音下 Mic Air 物理常开，静音态私有麦音频可选择性转感知通道
   （主讲人话音以**近讲质量**供 T4 渲染跟随，**仍不反哺响应通道判定**，
   声纹过滤都省了）。M1 先做丢弃，留 env 开关；开关时机与线 A 在
   D2 对齐。ambient 流 + 声纹 best-effort 过滤降为备选路线。
9. **打断后 CTML 执行状态不回灌**（跨线协作点）：
   一轮 ghost 输出 N 个 CTML、打断发生时只执行了前 X 个——对话历史
   里慢脑看不到哪些执行了哪些没有，打断重想时可能重复或漏做动作；
   shell 在单轮执行内拿得到 CTML 执行情况，缺的是回灌进对话历史的
   通路。归属记忆线，本线义务 = interrupt 事件与时间点
   进基5 日志供对齐，验证与打磨跨线做。

### 起点状态（2026-07-09）

- 聆听反馈 SPEECH_STARTED 线已整机验收（07-08）：funasr 真 partial 触发
  ~1s，慢脑生成中开口→让位已验；本线在其上补聆听姿态（形式不锁定）与
  屏幕同拍聆听态（DoA 已移出 M1）。
- fast-response-filler 实测垫话走 DEFAULT_FILLERS 兜底池（Ollama
  qwen2.5:1.5b 未起），意图分桶体验未验——基3 阶段先起 Ollama 一并验证。
- 声纹整机链路通（录入→归属→pin→大脑）但大脑不采信声纹身份
  （persona/语义接入缺口，归 unified-identity，本线不扩）。
- mode 需 audio_nucleus、env 写 `.moss_ws/.env`（会遮蔽项目根 .env）、
  listener 有锁假启动——沿用 07-08 已通链路的配置约定。

## Open / Next

M1 完成后的后续优化（按当前判断排序，不进 M1 排期）：

- **情感/音频事件（SER/AED）接入**：FunASR 模型本身支持，但
  `serve_realtime_ws.py` 不输出该字段，需改 5090 服务端（hands-off，
  改动方案客户端侧准备好、由用户上服务器应用）。接入后可做：语气感知的
  聆听反馈（听出主讲人激动/疲惫）、音频事件驱动感知（掌声/笑声进 context，
  给慢脑现场氛围实料）。
- **DoA/spatial-listening 转正**：等有可靠定位手段的场景（主讲人不持
  私有麦、或多模态融合视觉定位后），按其既有设计 Phase 0-5 推进
  （XVF3800 AEC 验证已提前进 M1 T2，见 Key Decisions 07-11 条）。
- **声纹准确率提升**：开放麦内部"谁是谁"从 best-effort 到可信
  （归 speaker-identity-fusion / unified-identity 线）。
- **垫话桶合并**：ATTENTIVE 删除、CHECK/THINK 合并 + eval harness 重建
  （留在 filler-intent-refinement）。