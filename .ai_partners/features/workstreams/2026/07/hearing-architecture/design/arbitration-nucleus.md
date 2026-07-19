# 仲裁防腐层与耳核(议题 4 定稿, 2026-07-19)

> 本文记录结论**和看懂结论所需的背景**。读完不应该需要再问"为什么"。

## 0. 这个议题在说什么

ghost 和用户共享一条声道,同一时刻只该有一个人说话。所以必须有东西持续回答
**"此刻谁可以说话"**——用户插话 ghost 要让位、喊"停下"要 1s 内闭嘴、用户长篇
大论时 ghost 要能"嗯"一声、用户说完 ghost 要接管。

wheel 的 mindflow 仲裁系统在回答这个问题,但它的词汇表里**只有数字比大小
(impulse strength/priority),没有"用户开口了"这类对话概念**。于是我们的四个
打断类功能,每个都靠逆向 wheel 内部算术硬挤进去(下详)。本议题定:
①对话的领域模型与防腐层接口;②项目侧 Signal/Nucleus 的重设计。

## 1. 背景知识:wheel 仲裁机制与 AudioSignal

### 1.1 仲裁 = 强度比大小

各感知方往 mindflow 投 **impulse**(冲动),带 priority(-1~5 档)与 strength
(0~300 数值)。仲裁规则(base_attention):优先级高者胜;同优先级比强度
(同源 ×1.1 加成);FATAL 永远胜;**同 id 的 complete impulse 被无条件吸收
(absorb)**,不比强度——这是"首包抢注意力、尾包送内容"的机制。
wheel 对 nucleus 有反向回调:pop(你的 impulse 被消费)/suppress(被压制),
**按 nucleus 路由**。

### 1.2 AudioSignal(不改,原样用)

wheel 的信号信封,全部内容就是:`action: AudioAction(SPEECH_STARTED/
SPEECH_FINAL/WAKE_WORD/AUDIO_ALERT) + speech_topic`。listener 用它向 mindflow
投递"听到了什么"。本方案不改它一个字;WAKE_WORD 能否用于硬停,降级为
adapter 内部实现选择(首版照抄现状 FATAL 路子,行为不变优先)。

## 2. 现状:四处内部依赖写法 + 三个结构病

### 2.1 四处内部依赖写法(每处都逆向 wheel 内部实现)

("内部依赖写法"指:wheel 没提供正式接口,于是绕过接口、把实现建立在
wheel 内部实现细节之上——wheel 内部一改,行为静默失效,无任何报错提示。)

| 功能 | 依赖内部实现的手法 | 位置 |
|---|---|---|
| barge-in 让位 | `_BARGE_IN_STRENGTH=200`:逆向"默认100×1.1同源=110,防守方3s保护窗恒110,110<110判负"的算术,填200硬赢 | filler_audio_nucleus.py:85 |
| "停下"硬停 | FATAL 短路 + **logos 必须非空**绕 BaseAction.wait_ready 吞 None 死锁(空则整机变聋,真机踩过) | fast_command_nucleus.py:46 |
| 句中应和 | 三层连环:冒用 STARTED impulse 的 id 借"同 id 无条件 absorb"通道出声;strength=1(0是保留语义会被短路);用户 FINAL 撞 id 去重再改名 `{id}::final` 绕开 | filler_audio_nucleus.py:383,460 |
| 说完接管 | complete impulse 携垫话 logos t0 直发(此路本身正确) | filler_audio_nucleus |

wheel 任何内部变更(如 1.1 改 1.05)→ 四处静默失效,无编译/测试期信号。

### 2.2 项目侧 Signal/Nucleus 的三个结构病(用户质疑后确诊)

1. **一个信号名 "audio" 塞四种领域事件,靠 metadata 自定义标记区分**:
   `metadata["fast_command"]`=元指令、`metadata["backchannel"]`=应和节拍、
   `metadata["channel"]`=通道、无标记=正常话语。后果:每个监听者要先挡掉
   别人的信号(代码自称"对偶挡板")——wheel 本有按信号名扇出的机制,
   我们没用,在 metadata 里自搞了一套标记协议。
2. **FillerAudioNucleus 682 行上帝核**:垫话策略(Qwen/桶表/词池)、barge-in
   强度、冒 id 写法、ambient 合并、identity pin 五个域混居。与 listener 千行
   main 同病根:新特性无落点,只能长在已有类上。backchannel 冒 id 正是
   新特性无处安放的直接后果。
3. **发言权状态机隐式**:"谁持有发言权"散落在 `_held_incomplete_id` /
   `_bc_used_id` / `_bc_impulse` 三个私有变量与 pop/suppress/clear 的交互
   约定里,无一处代码能回答"当前局面是什么"。

## 3. 结论①:领域模型 = 发言权(floor),从需求正推

设计方法裁决:**不从四处内部依赖写法倒推接口**(那只是给现有手法起体面名字),从
"对话局面变化"正推。ArbitrationPort(abc.ABC,contracts/arbitration.py)
五个方法,签名中禁止出现 strength/impulse/absorb 等任何 wheel 内部概念词:

```python
class ArbitrationPort(ABC):
    # —— 用户话轮生命周期 ——
    async def user_turn_opened(self, utterance_id): ...
        # 用户开口,发言权被索取,ghost 应让位
    async def user_turn_closed(self, utt, opening_logos, context): ...
        # 话轮结束,发言权移交 ghost;opening_logos = t0 垫话(ghost 话轮的开头)
    async def user_turn_abandoned(self, utterance_id, reason): ...
        # 假开口(咳嗽/回声误判/中途放弃),发言权归还
    # —— 两个不走话轮的特殊通道 ——
    async def meta_command(self, cmd): ...
        # 元指令:"停下"不是对话内容,是对"对话本身"的控制,最高优先
    async def interject(self, logos): ...
        # 应和:用户话轮期间出声但不夺权
```

从零正推(而非倒推)多出来的价值:

- **`user_turn_abandoned` 是全新语义**:假开口应归还发言权(被掐断的播报
  理论上可恢复)。今日 wheel 做不到,adapter 首版空操作——但接口占位,
  将来能做时上层零改动。倒推法永远不会产出它。
- **"让位"与"清场"解绑**:turn_opened 只声明发言权被索取;让位方式
  (立停/降音量/可恢复暂停)是心智域策略,不进接口。
- **"停下"升格为元指令通道**:类型不同于打断,是对对话本身的控制;
  将来"小声点""等我一下"都是 meta_command,不加方法。
- **垫话正名 opening_logos**:它是 ghost 话轮的开头(t0 先出口,LLM 正文
  续上),名字说领域事实,不说实现技巧。

命名裁决:backchannel 统一改名 **interject / 应和**(信号→端口→policy 目录)。

## 4. 结论②:单信号——耳朵只说一件事

**信号只有一种 `UtteranceSignal`(kind = started | partial | final | aborted)**,
与 UtteranceTopic 完美镜像,携 text/channel/speaker/ts_start。听觉进程零解读,
只报"一句话正在发生什么"。

曾经的三信号方案(+MetaCommandSignal、+UtteranceBeatSignal)被用户推演否决,
两条理由均成立:

1. **热词匹配进核(ghost 进程),MetaCommandSignal 不设**。partial 反正流到
   ghost,匹配是一次字符串查找,延迟无损;热词表随之住进 policy 层——
   **改热词不再重启任何音频进程**(对齐表 #2"热词表硬编码在传感器进程"
   就此解决)。领域上更干净:识别层职责是"PCM→文本事实","'停下'这个词
   特殊"不是识别层该有的知识。
2. **应和节拍由 partial 流推导,UtteranceBeatSignal 不设**。ASR 只在有人声
   出字时吐 partial——partial 流本身就是"还在说"的物理证据。核自记
   ts_start、观察 partial 是否持续,即得"已连续说 N 秒";且自动修正瑕疵:
   用户沉默思考时 partial 停发,时长不增长,不会在安静里"嗯"一声。
   (取代早前"tap 发节拍事实"方案。)

## 5. 结论③:单核 HearingNucleus——一个仲裁域一个核

**判断标准:一个仲裁域 = 一个核。** 整个耳朵在 mindflow 里是一个竞争注意力
的参与方,其诸多意图(让位/硬停/应和/接管)共享同一个发言权状态机;且
wheel 的 pop/suppress 回调按 nucleus 路由——拆成多核就得把一个天然整体
拆碎再用管道缝回去(曾考虑的三核方案死于此)。

682 行上帝核的病根不是"东西都在一个核里",而是 **policy 与 wheel 内部依赖写法也长
在里面**。两样抽走后,单核剩纯粹的"事实→意图"翻译+局面状态,预计 ≤200 行:

```python
class HearingNucleus:            # 从零写,不继承 AudioNucleus
    # started  → port.user_turn_opened
    # partial  → ①热词匹配(词表问 policy)命中 → port.meta_command
    #            ②刷新说话时长 → 问 interject policy → 要应和则 port.interject
    # final    → 问 filler policy 拿 opening_logos → port.user_turn_closed
    #            (ambient side-buffer 在此合并进 context)
    # aborted  → port.user_turn_abandoned
    # ambient  → 只进 side-buffer,永不触发,随下个 final 合并
```

诚实交代的代价与对策:

- **单核多意图槽**:FastCommandNucleus 当年独立,技术原因是 wheel `peek()`
  一核一槽,硬停与语音 impulse 相抢。单核把问题收回——但 bc 侧槽先例已证
  一核可管多槽;病在那是继承 AudioNucleus 后打的补丁。HearingNucleus 从零
  设计**显式多意图槽**(peek 序:meta > interject > utterance),是结构设计,不是变通。
- **partial 全量进信号总线**(原来只有 STARTED/FINAL 进):每秒几个,
  wheel 信号通路为此量级设计,无碍。

## 6. 结论④:arbitration_adapter——内部依赖写法的唯一集中文件

port 唯一实现,五个方法翻译成今天的 wheel 动作,**行为一字不变,纯位置收敛**:

| port 方法 | adapter 内部(=今天的内部依赖写法原样搬入) |
|---|---|
| user_turn_opened | incomplete impulse,strength=200 压保护窗 |
| user_turn_closed | complete impulse 携 opening_logos;曾借 id 出声则改名 `{id}::final` 绕去重 |
| user_turn_abandoned | wheel 无恢复能力 → 首版空操作,接口占位 |
| meta_command | FATAL interrupt impulse,logos 非空防 wait_ready 死锁 |
| interject | 冒 held incomplete id 走 absorb 通道,strength=1 |

发言权状态机(今日三个隐式私有变量)在 adapter 有唯一的家;HearingNucleus
把 pop/suppress 回调转交给它。wheel 升级只核对此一文件;wheel 出原语后整
文件替换,四处内部依赖写法同时退役。

## 7. 结论⑤:policy 归属(意图识别/垫话/热词/应和词池)

现 FillerAudioNucleus 内的 Qwen 5 桶分类→查表出垫话+表情,本质是**人格策略**
("听到什么话,第一声反应用什么语气"),归 policy 层:

```
policy/                        # (目录名与桶维度后经议题7 修订: intent → reaction 二维桶)
├── reaction/classifier.py     # ReactionClassifier(ABC): text → (type, emotion)
├── reaction/qwen_ollama.py    # 现 ollama 调用平移(0.6s 硬超时/预热/保活)
├── reaction/buckets.yml       # 二维桶定义/few-shot/垫话池/表情池 → 纯数据
├── reaction/eval/             # 收编 filler_bucket_eval
├── filler/renderer.py         # (type, emotion) → CTML logos(表情+垫话,防连抽)
├── interject/policy.py        # 应和决策:说话时长+ghost 状态 → 是否/何词
├── interject/words.yml        # 应和词池(禁热词子串守卫测试随迁)
├── stop_words.yml             # 停止词(硬停口令, 供核内 partial 匹配)
└── asr_hotwords.yml           # ASR 识别提示热词(专名/术语, 与停止词场景不同不共名)
```

数据流变化:核不养分类器,`filler_policy.render(text)` 一个 ABC 调用拿
opening_logos;分类仍锁外异步(~150ms)、超时回退模板,时序性质不变。
收益:改桶/垫话=改 yml;换分类器=换实现文件;均不碰核、不重启音频进程。

## 8. 端到端场景(用户插话问天气,ghost 正讲故事)

1. 用户开口 → 听觉进程发 `UtteranceSignal(started)` → 核 →
   `port.user_turn_opened` → adapter 造 strength=200 impulse → ghost 让位;
2. 说到第 5 秒 → partial 持续流入,核见时长达标 → 问 interject policy →
   `port.interject("嗯。")` → adapter 冒 id 走 absorb → "嗯"一声,用户话不受扰;
3. 说完 → TurnPolicy 判轮结束 → `UtteranceSignal(final)` → 核问 filler policy
   拿垫话 → `port.user_turn_closed` → t0 垫话出声,LLM 正文接上;
4. (某日)咳嗽一声,started 后无字 → `UtteranceSignal(aborted)` →
   `port.user_turn_abandoned` → 今日空操作,将来可恢复被掐断的播报。

## 9. 已知框架坑(动 adapter 必读,与 FEATURE.md 同步)

- BaseAction.wait_ready 吞 None 哨兵死锁:effort='none' 且 logos 为空 →
  attention 卡死第 1 帧,FATAL 压制一切后续语音,整机变聋(Ctrl+G 打断
  功能曾因此回滚)。对策:凡 effort='none' 的 impulse logos 必须非空。
- 应和词/确认语禁含停止热词子串(TTS 回声漏回麦克风 → 自触发打断回环),
  守卫单测随词池迁入 policy 层。
