# policy 层:第一反应分类与打磨机制(议题 7 定稿, 2026-07-19; §3 定稿 2026-07-22,修订 2026-07-23)

> 本文记录结论**和看懂结论所需的背景**。读完不应该需要再问"为什么"。
> 桶维度已定稿(§3):维持 1D-7 桶,二维方案数据不支持、暂缓。

## 0. 这个议题在说什么

policy 层是打磨区:垫话、表情、应和词、热词——要反复调的人格内容。
现状病:桶定义和例句硬编码在 682 行核里、热词表硬编码在传感器进程,
**改一个词 = 改代码 + 重启进程**。本议题定三件事:①分类架构与桶维度;
②热改机制;③评测收编。

归属已在议题4 结论⑤定死(policy 层,ghost 进程内),且接口分两层:

- **对核的稳定接口**:`filler_policy.render(text) → opening_logos(垫话+表情)`。
  桶几维、用不用桶,核零感知——本议题的一切内部选择都不外泄。
- **policy 内部可替换点**:分类器 ABC,换实现文件即换方案。

## 1. 背景:这东西的真实职责(名字曾误导)

历史名"意图识别"听起来像"理解用户想干什么然后路由执行"——不是。
它的全部工作:用户说完话,正式回答(LLM)要 1-2 秒;这段沉默需要**立刻**
出一声反应("嗯,让我想想""哇!")。分类器只决定**第一声反应用什么语气**,
不影响正式回答,不路由任何功能。

**正名:reaction(第一反应分类)**,目录 policy/intent/ → policy/reaction/。

## 2. 结论①:架构 = 桶分类 + 人工词池(用户原始设计,维持)

曾对比的三方案:

| 方案 | 好处 | 坏处 |
|---|---|---|
| **A. 桶 + 人工池(定稿)** | 延迟有界(~150ms,0.6s 超时兜底);口吻完全可控(池是人工写的);可测(分类有标准答案) | 粒度粗;偶尔"打脸"(垫话与正文矛盾) |
| B. 小模型直接生成垫话 | 贴合内容 | 延迟不定;口吻不可控;**不可测**;禁热词子串守卫防不住现编的词 |
| C. 纯规则(标点/句式) | 零延迟 | 太笨,"我难受"和"我升职了"同一个反应 |

裁决依据(领域观察):**人对别人说话的第一声反应本来就是粗粒度的**
("嗯/哇/哎呀/哈哈"就那几类),桶不是将就,是符合事实。"打脸"的病根
不在桶太少,在**垫话池里混进了有内容的句子**("嗯,让我想想"永远不打脸)
——清理池子的事,不是换架构的事。方案B 不封死:作为可替换实现,
拿同一套 eval 跑分对比,用数据裁决。

## 3. 结论②(2026-07-22 定稿,2026-07-23 修订):维持一维 7 桶,二维暂缓

一维的病,具体例子:"怎么办啊,我电脑坏了"——按类型是**求助提问**
(垫话该"我看看啊"),按情绪是**着急**(表情该关切)。一维必须二选一,
扔哪个桶都丢一半。病根:一个标签装不下两个正交事实。

二维方案的论证:分类器产出两样东西——
- **垫话说什么** ← 话语**类型**(INQUIRY/DIRECTIVE/SHARING/SOCIAL,4 档)
- **表情什么样** ← **情绪**(POS/NEG/NEUTRAL/SURPRISED,4 档)
- 4×4=16 组合,一次模型调用吐双标签,池子只维护 4+4=8 份。

**2026-07-22 评测裁决:二维暂缓,维持一维 5 桶。**

评测设计:115 条标注语料,3 模式(1D-5/1D-23/2D)× 2 模型(qwen2.5:1.5b/3b)。

| | 1D-5桶 | 1D-23桶 | 2D-Type | 2D-Emotion | 2D-Joint |
|---|---|---|---|---|---|
| **1.5b** | 59.1% p50=278ms | 65.2% p50=348ms | 47.8% | 62.6% | 36.5% |
| **3b** | 80.9% p50=401ms | 80.9% p50=520ms | 67.0% | 75.7% | 55.7% |

发现:

1. **3b 全面碾压 1.5b**(1D-5 从 59%→81%),延迟仍可接受(p50 401ms)。
   1D-5 + 3b 是当前最优解。
2. **2D 联合准确率远低于 1D**(3b: 55.7% vs 80.9%)。拆开看情绪维尚可(75.7%),
   类型维拖后腿(67.0%)。
3. **类型维的两个硬伤**:SOCIAL 几乎全军覆没(1.5b 0/20, 3b 6/20),模型倾向把
   寒暄/附和误判为 SHARING。SURPRISED 情绪也很难(1.5b 1/10, 3b 3/10)。
4. **23 细桶在 3b 上没比 5 桶好**(都是 80.9%),强模型下粗桶粒度已够。

裁决:维持一维 5 桶(WORK/POS/NEG/WOW/SOCIAL)。二维方案的代码资产

**2026-07-23 修订:扩至 7 桶,WORK 拆 DO+ASK,新增 EVAL 认知表态桶。**

优化 desc/egs 后,qwen2.5:3b 在 1D-7 达 93.0%(107/115,p50~260ms),与 1D-6 持平。
7 桶方案采纳理由:准确率不降,SOCIAL 桶边界更干净(不再混入 AGREE 类表态),
EVAL 桶为认知判断提供专用垫话("嗯…有道理"/"我明白你的意思"),比归入 SOCIAL
的通用语气词("诶"/"在呢")更贴切。剩余 8 条错例多为标注歧义("没有你我可怎么办
呀"标注 POS 但字面读 NEG)或"帮我查""是不是"类关键词歧义,3b 层面难以根除。

生产配置:`reaction_buckets.yml`(7 桶 DO/ASK/POS/NEG/EVAL/WOW/SOCIAL)、
`reaction_classifier.yml`(model: qwen2.5:3b, timeout: 0.8s)、
`dataset.py`(C7_MAP, AGREE→EVAL)。评测脚本 `--mode 1d-7`。
(classifier_2d.py / qwen_2d.py / reaction_buckets_2d.yml)保留在仓库中,
若将来解决 SOCIAL/SHARING 混淆问题可快速复活。换方案只改 policy/reaction/
内实现与 yml,核与管道零改动。

## 4. 结论③:热改 = 文件修改时间检查

数据全进 yml(buckets.yml / interject/words.yml / stop_words.yml /
asr_hotwords.yml),代码不含词。
每次用词表时查文件 mtime,变了就重读——**改完保存,下一句话生效**,
不重启任何进程。拒绝更重的方案(文件监听服务/reload 命令):
为几 KB 的文件建通知基础设施不值。

## 5. 结论④:评测收编

- filler_bucket_eval 留在 `.moss_ws/scripts/filler_bucket_eval/`(运维资产,不进 framework 包);
  标注集按 23 细桶打标,支持三种模式(`--mode 1d-7` / `--mode 1d-23` / `--mode 2d`),
  一条命令出**准确率 × p50/p90 延迟**报表——换分类器/改桶定义
  后跑一下即知好坏。
- 垫话人工盲评清单 + "打脸率"抽样(垫话与正式回复矛盾)。
- 应和词/垫话禁含停止热词子串的守卫测试随词池迁入(防 TTS 回声漏回
  麦克风自触发打断,议题4 §9 已记)。

---

## 6. 交接指南(2026-07-19 补,致接手人)

**第一反应分类、热词、应和词池这三块将交给专人打磨。本节假设你第一次接触
本项目,自成一体:现状代码在哪、搬到哪、你对外的接口是什么、哪些坑绝对
不能踩。**建议先读本文 §0-§5 与 `design/arbitration-nucleus.md`(理解你的
产出物被谁消费),再读本节动手。

### 6.0 三块的共同图景

用户说话 → 听觉进程转成文字 → ghost 进程里的耳核(HearingNucleus)拿到文字
→ **问你的 policy 层三个问题**:

1. 这句 partial 里有没有**热词**(如"停下")?→ 有就硬停 ghost 正在说的话;
2. 用户说了挺久了,要不要"嗯"一声**应和**?用哪个词?
3. 用户说完了,LLM 正式回答还要 1-2 秒,这个空档**第一声反应**说什么、
   什么表情?(= 第一反应分类 + 垫话渲染)

你的三块全部是**纯策略 + 纯数据**:不碰音频、不碰仲裁、不碰进程管理。
词表和桶定义全在 yml,改完保存下一句话生效(mtime 热改,§4),不重启任何进程。

### 6.1 第一反应分类(reaction)

**当前代码**(已从旧 `filler_audio_nucleus.py` 迁出,旧文件已删):

- **库代码**:`src/framework/mindflow/hearing_nucleus/policy/reaction/`
  - `classifier.py` — `ReactionClassifier(ABC)`: text → 桶 CODE,永不生成文本
  - `qwen_ollama.py` — `QwenReactionClassifier`: Ollama 实现 + `build_classify_system()`
    从桶 desc/egs 动态拼 system prompt
  - `policy.py` — `BucketReactionPolicy`: 分类→查桶→渲染 opening_logos CTML
  - `classifier_2d.py` / `qwen_2d.py` — 二维分类器(暂缓,保留以备复活,§3)
- **数据**:`.moss_ws/configs/hearing/`
  - `reaction_buckets.yml` — 7 桶(DO/ASK/POS/NEG/EVAL/WOW/SOCIAL),
    每桶 desc/egs/emojis/phrases + fallback_fillers
  - `reaction_classifier.yml` — 分类器连接参数(enabled/url/model/timeout/keep_alive)
  - `reaction_buckets_23.yml` / `reaction_buckets_2d.yml` — 23 细桶/二维桶(eval 用)
- **模型**:qwen2.5:3b(生产),1.5b(低配降级)。
  **选型有历史**:1.5b 在 23 细桶仅 38%,收敛到 5 桶 59%;
  2026-07-22 重测 3b 在 1D-5 桶达 80.9%(+22pp),p50 401ms。
  2026-07-23 优化 desc/egs 后 1D-7 达 93.0%(p50~260ms)。改桶/换模型前先跑 eval。
- **硬超时 0.8s**(3b p50~260ms 留足余量):超时回退中性模板,绝不拖慢链路。
- **keep_alive=30m** 保活:冷启动 ~9s 正好砸在要掩盖的场景上,必须常驻。
- **分类器开关**:`ReactionClassifierConfig.enabled = false` 可整体关闭,纯走随机模板。
  原四个 `FILLER_*` env 已退役,配置收编进 ConfigStore。
- **并发约束**:分类调用在 `run_in_executor` 线程里跑,绝不在感知事件循环上同步等 HTTP。

**你对外的唯一接口**(核只认这个,别的都是你的内政):

```python
filler_policy.render(text: str, *, speaker: str = "") -> opening_logos: str
# 返回形如 '<reachy_mini:emotion emoji="🧐"/>我看看哈，'
# —— emotion CTML 在前(触发表情动作),垫话文本在后(被 TTS 发声)
# speaker 非空时前置 <identity:pin name="X"/> 把说话人钉进关注池
```

桶几维、用不用桶、换生成式,核零感知。桶维度已定稿为 1D-7(§3),
二维方案暂缓但代码资产保留(classifier_2d.py / qwen_2d.py / reaction_buckets_2d.yml),
将来解决 SOCIAL/SHARING 混淆后可快速复活——只要 render 签名不变。

**硬约束(每条都有事故背书)**:

1. **垫话池只许放无内容的语气词**("嗯,让我想想"),禁止有具体结论的句子
   ——LLM 正式回答可能与之矛盾("打脸",§2 定性:病在池子不在桶数)。
2. **垫话禁含停止热词子串**(见 6.2 的词表,含"等下/等等/等一下"系):
   TTS 说出的垫话会经回声漏回麦克风,命中热词=机器人自己打断自己的回环。
   有守卫单测,词池改动必须过它。
3. **表情 emoji 只能选动作时长 ≤4s 的**(对应 `body.EMOJI_MAP` →
   reachy_mini_emotions/*.json 的 time 末值):垫话是盖 3-5s 延迟的,
   动作比窗口长就会压住正式回复。
4. 分类器**只选桶代号,永不生成文本**——判错顶多语气略偏,不会穿帮。
   这是方案 A 对方案 B(生成式)的根本安全优势,换实现时不得破坏。

**评测**:`.moss_ws/scripts/filler_bucket_eval` 是现成工具(标注集+跑分,
支持 `--mode 1d-7` / `--mode 1d-23` / `--mode 2d` 三种模式)。
改桶/换模型的裁决标准 = 准确率 × p50/p90 延迟报表,不靠感觉。

### 6.2 停止词与 ASR 热词

今天两张表挤在"热词"一个名字下,**场景完全不同,不共名**(2026-07-19
用户裁决):**停止词**是硬停口令(对话控制),**ASR 热词**是识别提示
(降专名误字)。各自一个 yml:

| 用途 | 现状位置 | 内容 | 目标文件 |
|---|---|---|---|
| ①停止词(硬停口令) | `.moss_ws/apps/sensors/listener/config.py` `_FAST_COMMAND_STOP_WORDS` | 九词:立刻停下/立即停下/马上停下/快停下/停下/别说了/不要说了/先停/闭嘴 | `policy/stop_words.yml` |
| ②ASR 热词(识别提示) | 同文件 `_PROJECT_HOTWORDS` + env + 已注册人名 | 莫斯/MOSS/Ghost/CTML/Reachy… 喂给 funasr/volcengine 降低专名误识别 | `policy/asr_hotwords.yml` |

**①的现状流程**(已从旧 `fast_command_nucleus.py` 迁出,旧文件已删):
listener 进程在 partial 上做归一化子串匹配(去标点空白后 `in` 判断),
命中即发 fast_command 信号;ghost 侧 HearingNucleus 将 "stop" 映射为
FATAL 打断 + 随机确认语(好。/好的。/OK。/收到。/嗯,停了。)。

**新架构的变化**:匹配从 listener 进程**移进耳核**(HearingNucleus 看
partial 流,词表问 policy 层拿)→ 命中调 `port.meta_command`。于是改停止词
不再重启音频进程——这正是这块进 policy 层的理由(议题4 结论②)。
②ASR 热词仍要送达 ASR 后端,来源统一为 asr_hotwords.yml;人名不进 yml,
仍从 PersonRegistry 运行时取、启动时合并(人名有自己的注册来源,抄进
yml 会出现两份真相)。**停止词也并入 ASR 热词提示**(运行时单向合并,
单一来源仍是 stop_words.yml):让 ASR 把"停下"转写对,是对同音误字
("停下"→"听下")的治本手段,比在匹配端做拼音模糊更靠源头。

**硬约束**:

1. **确认语(FAST_COMMANDS 的 logos)必须非空**——wheel 的
   `BaseAction.wait_ready` 会把空 logos 的 None 哨兵当首个 delta 吞掉,
   attention 卡死第 1 帧,FATAL 压制一切后续语音,**整机变聋**
   (真机踩过,Ctrl+G 打断功能因此回滚)。此约束在 adapter 层兜底,
   但你改确认语池时也别清空。
2. **确认语禁含停止热词子串**(如"停下了"含"停下")——回声自触发回环,
   同 6.1 约束 2。
3. 加停止词时想想回声面:太常见的日常词(如单字"停")会被正常对话误触发。

**停止词匹配方式(首版定子串,长期未定稿——以效果为最终裁决)**:

首版沿用归一化子串匹配(零延迟、真机验证过)。它的两个已知弱点与
对应思路,记在这里供后续探索,**都不是定死的方案**:

- **漏报**(ASR 同音误字,"停下"→"听下"):首选治本手段是上面的
  "停止词并入 ASR 热词提示";若仍不够,可探索匹配端拼音模糊。
- **误报**(叙述句里带词,"我叫他别说了他还不听"):已推演过的候选——
  句首锚定/短句守卫(partial 流式下命中时句子未长成,守卫基本失效,
  收益存疑)、音频关键词模型 KWS(延迟最低但新增模型基建,且把"停下
  特殊"的知识塞回音频进程,分层倒退)、小模型语义判断(能分清命令 vs
  引用,但 150-300ms 加在硬停路径上太贵)。缓释因素:停止词只在 ghost
  发声期有意义,而那时用户开口本来就是 barge-in 该让位,误停 ≈ 让位得
  更彻底,代价天然低——所以首版不预防性设防,真机出现实际误报再加
  "仅 ghost 发声期武装停止词"一类轻守卫。
- 探索的裁决标准不是方案优雅度,是**效果**:误停率 / 停不下来率 /
  硬停延迟,拿真机或录音回放数据说话。匹配逻辑住在耳核问 policy 的
  边界后面,换方案不动核外任何代码。

### 6.3 应和词池(interject words)

**当前代码**(已从旧 `filler_audio_nucleus.py` 迁出,旧文件已删):

- **库代码**:`src/framework/mindflow/hearing_nucleus/policy/interject/policy.py` —
  `WordPoolInterjectPolicy`(decide + reset,话轮结束清节奏窗)。
- **数据**:`configs/hearing/interject_words.yml` — 词池 + 情感档 + 节奏窗参数。
- 词池示例:嗯。/嗯嗯。/对。/是的。/嗯哼。/哦。/这样啊。/然后呢?/
  嗯,你说。/我在听。/有意思。/真的呀?/哈哈。/原来如此。
- 情感档:neutral/comfort/tender——只取"专注倾听者"软档语气,
  避开 excited/angry 过火情绪(经火山 voice schema 逐句生效)。
- 防连抽:`_pick_no_repeat` 独立 key,同一个词不连续抽中。

**节奏逻辑**(已从 listener 进程 `_BackchannelPacer` 迁入 policy 层):
耳核从 partial 流推导"用户已连续说 N 秒"(partial 停发=沉默,不会在
安静里应和),把时长+ghost 状态交给 `WordPoolInterjectPolicy` 决策——
是否应和、用哪个词。节奏参数(本句有声 3~5s 均匀随机首触发,
之后 6~10s 随机重触发;非聆听态不触发)在 `interject_words.yml`
可调。词池进 `configs/hearing/interject_words.yml`。

**你对外的接口**:耳核问你"现在要不要应和",你答(是/否, 词)。决策输入
= 说话时长 + ghost 自身状态(在 ghost 进程内直接读,不跨进程)。出声路径
不归你管(`port.interject`,adapter 的事)。

**硬约束**:

1. **词池任何一条禁含停止热词子串**——含"等下/等等/等一下"这类扩展面。
   这是三块中最容易踩的坑:应和词天生就是"嗯/等等我想想"这类口癖,
   而"等等"正是潜在停止词。守卫单测(现 `test_backchannel_nucleus`)
   随词池迁入,改词必过。
2. 应和词必须**超短、中性、不夺权**——它在用户话轮**期间**出声,长句会
   变成抢话。
3. 节奏参数(3~5s/6~10s)是体感调优的起点值,可改,但"沉默不应和"
   的性质要保住(由 partial 推导时长天然保证,别绕开它)。

### 6.4 三块的验收共性

- 全部数据进 yml,代码里不残留词表/桶定义;
- 改 yml 保存 → 下一句话生效,全程不重启进程(mtime 热改,§4);
- 守卫测试(热词子串)与评测(桶准确率×延迟)是改动的裁决者,不靠人肉判断;
- 你的改动永远不需要碰 capture/recognize/nuclei 三层与 wheel——
  如果发现需要碰,说明分层被破坏了,先停下来和架构负责人对齐。

---

## 7. 已知问题（2026-07-23，均属 wheel 侧）

### 7.1 say_partial 不接受 emotion 参数

`ghoshell_moss.core.speech.speech_module.py` 的 `say_partial` 签名只有
`voice` / `as_default` / `tone`，没有 `emotion`。当前变通：

- 项目侧 `WordPoolInterjectPolicy._render()`（`policy/interject/policy.py:60`）
  把 emotion 塞进 `voice` dict 传递：`<say voice:dict="{'emotion': 'happy'}">word</say>`
- 功能上能工作，voice dict 会被透传到 TTS 层
- 终态应在 wheel 侧给 `say` / `say_partial` 加 `emotion` 参数，
  再清理项目侧的 voice dict stash

### 7.2 CTML emoji 解析偶发报错

`BucketReactionPolicy._render_bucket()` 产出的
`<reachy_mini:emotion emoji="🤔"/>` 经 Impulse.logos 进入 wheel CTML
解释器时，底层 `xml.sax` (expat) 解析器偶发抛 `SAXParseException`，
触发 `InterpretError("CTML parse fatal error: …")`。

- 发生在 wheel 侧 `ghoshell_moss.core.ctml.token_parser.CTMLSaxHandler`
- **不影响分类**：分类正确、桶命中正确，仅在 CTML 解析阶段报错，
  垫话文本和表情动作可能因此被丢弃
- 根因未定位，怀疑与 expat 处理特定 emoji 码点或 SAX 的 `_parse_attr`
  fallback 路径（`literal_eval` 对 emoji 抛 SyntaxError 后返回原字符串）
  有关
- 归属 wheel，项目侧无需处理
