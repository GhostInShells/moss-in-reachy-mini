# ghost 侧 HearingNucleus 深度剖析

代码位置：`src/framework/mindflow/hearing_nucleus/` | 代码量：~1200 行 | 进程：ghost

## 职责边界

HearingNucleus 是听觉域在 ghost 进程中的唯一入口。它消费 `HearingSignal`，
将领域事实（"用户说了一句话"）翻译为 `ArbitrationPort` 调用（"打开发言权"），
再经 `ArbitrationAdapter` 翻译为 wheel `Impulse`（仲裁系统的物理原语）。

核本身是**薄的**——只做分发和参数组装。策略（反应/应和/停止词）在 policy 子包中，
数据驱动，改 yml 不重启进程。

## 文件拓扑

```
src/framework/mindflow/hearing_nucleus/
├── nucleus.py              # HearingNucleus + HearingNucleusMeta
├── signal.py               # HearingSignal（SignalMeta 子类）
├── arbitration.py          # ArbitrationPort ABC
├── arbitration_adapter.py  # ArbitrationAdapter（★防腐层★, 361 行）
└── policy/
    ├── contracts.py        # ReactionPolicy / InterjectPolicy / StopWordMatcher ABC + InterjectDecision
    ├── config.py           # 4 ConfigType（yml 在 configs/hearing/）
    ├── stop_words.py       # SubstringStopWordMatcher
    ├── reaction/
    │   ├── policy.py       # BucketReactionPolicy
    │   └── classifier.py   # QwenReactionClassifier
    └── interject/
        └── policy.py       # WordPoolInterjectPolicy
```

## HearingSignal（signal.py）

```python
class HearingSignal（SignalMeta）:
    name: str = "utterance"       # Signal bus 上的名称
    priority: Priority = WARNING  # 优先级
    hearing: HearingTopic         # 镜像 HearingTopic（完整生命周期数据）
    deliberate: bool = True       # 意图标签（True=有意发言, False=旁听）
```

**设计要点**：单信号类型。旧设计有四种信号（started/partial/final/aborted 各一种 +
metadata 标记复用），现在 `HearingTopic.kind` 区分事件类型，`deliberate` 区分路由策略。
一个 `name="utterance"` 的信号承载全部听觉事件。

## HearingNucleus（nucleus.py, 332 行）

### add_signal 分发逻辑

```python
class HearingNucleus（Nucleus）:
    def add_signal（self, signal: HearingSignal）:
        topic = signal.hearing

        # 非有意发言 → 旁听缓冲区
        if not signal.deliberate:
            self._nondeliberate_buffer.append（topic）
            if len（self._nondeliberate_buffer） > 16:
                self._nondeliberate_buffer.pop（0）
            return

        # 按 kind 分发
        if topic.kind == "started":
            self._on_started（topic）
        elif topic.kind == "partial":
            self._on_partial（topic）
        elif topic.kind == "final":
            self._schedule（self._on_final（topic））  # 异步化
        elif topic.kind == "aborted":
            self._on_aborted（topic）
```

### _nondeliberate_buffer

- 容量：最大 16 条
- 内容：旁听到的 `HearingTopic`（final 文本）
- 用途：当 `deliberate=true` 的 final utterance 到达时，合并 buffer 中最近的
  ambient 文本作为 context，传给 `user_turn_closed`（让 ghost 知道"周围在聊什么"）
- `_on_final` 结束后清空 buffer

### 各方法职责

| 方法 | 触发时机 | 行为 |
|------|---------|------|
| `_on_started（topic）` | 用户开始说话 | `adapter.user_turn_opened（id）` + `interject.reset（）`（新话轮清应和节奏） |
| `_on_partial（topic）` | 说话中，ASR 产出 partial | `stop_words.match（text）` → 命中则 `adapter.meta_command（"stop"）`；`interject.decide（speaking_seconds）` → 命中则 `adapter.interject（logos）` |
| `_on_final（topic）` | 一句话说完 | `reaction.render（text, speaker）` → `opening_logos` CTML；合并 `_nondeliberate_buffer` 为 context；`adapter.user_turn_closed（utt, logos, context）`；清空 buffer |
| `_on_aborted（topic）` | 说话中断 | `adapter.user_turn_abandoned（id, reason）` |

### _schedule 异步化

`_on_final` 需要调 `reaction.render（）`（可能是本地 LLM），是 async 方法。但
`add_signal` 是同步的（Nucleus 框架约束）。`_schedule` 将 `_on_final` 放入
asyncio task 队列，不阻塞信号处理循环。

### 多意图槽 peek 顺序

```
meta > interject > utterance

同一时刻只处理一种意图：
1. meta（停止词命中）→ 最高优先，立即打断
2. interject（应和节奏到）→ 中等优先，在无 meta 时触发
3. utterance（话轮开/关）→ 基础意图，前两者都不触发时才推进
```

## HearingNucleusMeta（nucleus.py）

IoC 工厂，从容器装配 HearingNucleus 的全部策略依赖：

```python
class HearingNucleusMeta（NucleusMeta）:
    def create（self, container） -> HearingNucleus:
        return HearingNucleus（
            adapter=ArbitrationAdapter（...）,
            reaction=BucketReactionPolicy（
                classifier=QwenReactionClassifier（...）,
                buckets=container.config（ReactionBucketsConfig）,
            ）,
            interject=WordPoolInterjectPolicy（
                words=container.config（InterjectWordsConfig）,
            ）,
            stop_words=SubstringStopWordMatcher（
                words=container.config（StopWordsConfig）,
            ）,
        ）
```

## ArbitrationPort ABC（arbitration.py）

```python
class ArbitrationPort（ABC）:
    @abstractmethod
    async def user_turn_opened（self, utterance_id: str） -> None:
        """用户开始说话，申请发言权。"""
        ...

    @abstractmethod
    async def user_turn_closed（
        self, utterance_id: str, opening_logos: str, context: list[str]
    ） -> None:
        """用户说完一句话，归还发言权 + 附带 ghost 反应和上下文。"""
        ...

    @abstractmethod
    async def user_turn_abandoned（self, utterance_id: str, reason: str） -> None:
        """用户中断说话（假开口 / gate_close / 流耗尽），归还发言权但不回应。"""
        ...

    @abstractmethod
    async def meta_command（self, command: str） -> None:
        """元命令，如 "stop"（停止词命中）。"""
        ...

    @abstractmethod
    async def interject（self, logos: str） -> None:
        """句中应和，如 "嗯" / "对"。"""
        ...
```

**签名设计原则**：五方法从发言权（floor）领域模型正推，不含 wheel 内部概念词
（impulse、strength、absorb 等）。`abandoned` 是正推独有产物——区别于 `closed`
（说完有回应）的场景，`abandoned` 表示"开了口但没说完"，只还发言权不回应。

## ArbitrationAdapter（arbitration_adapter.py, 361 行）★防腐层★

这是整个 hearing-architecture 的支点文件。所有依赖 wheel 内部实现（仲裁机制的物理原语）
的写法全部集中在这一个文件中。wheel 出打断原语后整文件替换，上层（HearingNucleus）零改动。

### 内部状态

```python
class ArbitrationAdapter（ArbitrationPort）:
    _held_incomplete_id: str | None  # 当前持有的 incomplete impulse id
    _bc_used_id: str | None          # 最近一条 bc 借用的 id
    _bc_impulse: Impulse | None      # 最近一条 bc impulse
    _last_stop_ts: float = 0         # 最后一次 stop 的时间戳（0.5s cooldown）
```

### user_turn_opened（id）

```python
async def user_turn_opened（self, utterance_id: str）:
    impulse = Impulse（
        id=utterance_id,
        complete=False,        # incomplete → 持有发言权
        strength=200,          # 魔法数——压过 wheel 保护窗默认值
        interrupt=True,        # 允许打断当前 TTS
        effort=Effort.AUTO,
        logos=[
            f'<reachy_mini:set_idle mode="listening"/>',  # Head 聆听姿态
        ],
    ）
    self._held_incomplete_id = utterance_id
    await self._arbitrate（impulse）
```

**为什么 strength=200**：wheel 仲裁的保护窗有默认强度阈值。低于阈值的 impulse 会被忽略。
200 是逆向工程得出的"一定高于保护窗"的值。wheel 出打断原语后不再需要。

**为什么 logos 里放 CTML**：`Impulse.logos` 原本是给 LLM 看的文本。这里借用它传递 CTML
命令（Head 姿态切换），因为 impulse 没有专门的"副作用"字段。这是防腐层要隔离的
hack——wheel 出原语后 logos 回归纯文本。

### user_turn_closed（utt, logos, context）

```python
async def user_turn_closed（self, utterance_id: str, opening_logos: str, context: list[str]）:
    impulse = Impulse（
        id=utterance_id,
        complete=True,                     # complete → 归还发言权
        logos=opening_logos,               # reaction.render（） 产的 CTML
        strength=200,
        effort=Effort.AUTO,
        messages=[],                       # 用户原话
        context=[msg（t） for t in context], # ambient 旁听上下文
    ）
    impulse.logos += f'<reachy_mini:set_idle mode="breathing"/>'  # Head 退出聆听
    self._held_incomplete_id = None
    await self._arbitrate（impulse）
```

### user_turn_abandoned（id, reason）

```python
async def user_turn_abandoned（self, utterance_id: str, reason: str）:
    impulse = Impulse（
        id=utterance_id,
        complete=True,  # 还发言权
        logos=f'<reachy_mini:set_idle mode="breathing"/>',  # 只退聆听，无 reaction
        strength=200,
        effort=Effort.AUTO,
    ）
    self._held_incomplete_id = None
    await self._arbitrate（impulse）
```

与 `closed` 的差异：没有 `opening_logos`（不需要 ghost 回应）、没有 messages/context。
用户假开口或中断时，只还发言权，不说话。

### meta_command（"stop"）

```python
async def meta_command（self, command: str）:
    if command != "stop":
        return

    # 0.5s cooldown guard（防重复触发）
    now = time.monotonic（）
    if now - self._last_stop_ts < 0.5:
        return
    self._last_stop_ts = now

    confirm = random.choice（STOP_CONFIRM_PHRASES）  # "好的" / "嗯好" / ...
    impulse = Impulse（
        id=f"{utterance_id}-stop",
        complete=True,
        strength=1000,    # FATAL——绕 wheel wait_ready 死锁
        interrupt=True,
        effort=Effort.HARD,
        logos=confirm,    # 必须非空，否则 wheel 吞 impulse
    ）
    await self._arbitrate（impulse）
```

**为什么 strength=1000（FATAL）**：wheel `BaseAction.wait_ready` 有 bug——吞掉 None 哨兵
会导致死锁（Ctrl+G 打断功能因此回滚过）。FATAL 等级的 impulse 走的是另一条不经过
`wait_ready` 的路径，绕过了死锁。wheel 修复 `wait_ready` 后不再需要。

**为什么 logos 必须非空**：空 logos 的 FATAL impulse 会被 wheel 框架吞掉——整机变聋。
这是已知框架坑（记录在 CLAUDE.md）。

**为什么随机确认词**：用户喊停后 ghost 说"好的"/"嗯好"之类的短确认，语气自然。词池
不含停止热词子串（避免"好"触发二次停止）。

### interject（logos）

```python
async def interject（self, logos: str）:
    # 借 held_incomplete_id 走 absorb 通道
    impulse = Impulse（
        id=self._held_incomplete_id,  # 借用 incomplete 的 id
        complete=True,                # complete → t0 立即出声
        strength=1,                   # 最低强度——不跟用户抢
        interrupt=False,              # 不打断当前 TTS
        effort=Effort.NONE,
        logos=logos,                  # 应和词（如 "嗯" / "对"）
    ）

    # bc_used_id 碰撞 → rename {id}::final 绕过 attention 去重
    if self._held_incomplete_id == self._bc_used_id:
        impulse.id = f"{impulse.id}::final"
        self._bc_used_id = None

    self._bc_impulse = impulse
    await self._arbitrate（impulse）
```

**为什么借 held_incomplete_id**：wheel 的 attention 系统按 impulse id 做去重——
同一 id 的 complete impulse 会 absorb（吸收）之前的 incomplete impulse，在 t0 立即
出声。应和利用这个机制：bc impulse 与 open impulse 同 id，被当作"open 的完成"，
t0 出声。这是对 wheel 内部 absorb 通道语义的借用——防腐层要隔离的 hack。

**bc_used_id 碰撞**：如果连续两次应和（用户说了很久），第二次的 impulse id 与第一次相同，
会被 attention 去重。解决：rename 为 `{id}::final`，让 attention 认为是不同的 impulse。

## policy/ 打磨区

### 契约（contracts.py）

```python
class ReactionPolicy（ABC）:
    @abstractmethod
    async def render（self, text: str, speaker: SpeakerAttribution） -> str:
        """输入用户说的话 + 说话人身份，输出 opening_logos CTML。"""
        ...

class InterjectPolicy（ABC）:
    @abstractmethod
    async def decide（self, speaking_seconds: float） -> InterjectDecision:
        """根据已说话时长决定是否应和。"""
        ...

    @abstractmethod
    async def reset（self） -> None:
        """话轮结束，清空节奏状态。"""
        ...

class StopWordMatcher（ABC）:
    @abstractmethod
    def match（self, text: str） -> str | None:
        """匹配停止词，返回命中的词或 None。"""
        ...

class HotwordProvider（ABC）:
    @abstractmethod
    def hotwords（self） -> list[str]:
        """返回当前有效的热词列表。"""
        ...

@dataclass
class InterjectDecision:
    interject: bool   # 是否应和
    logos: str        # 应和词（如 "嗯"）
```

### BucketReactionPolicy（reaction/policy.py, 89 行）

```
text + speaker → QwenReactionClassifier.classify（text, speaker） → bucket CODE
  → buckets[bucket_CODE] → CTML 模板渲染 → opening_logos
```

7 个生产桶：DO / ASK / POS / NEG / EVAL / WOW / SOCIAL。每桶一份 CTML 模板（含表情 + 简短垫话）。
分类器返回 None 时 fallback 到中性桶。

**对核接口**：`render（text, speaker） → str`。换桶方案 = 换 policy 内实现，核零感知。

### QwenReactionClassifier（reaction/classifier.py）

- 模型：Ollama Qwen 2.5 3b
- 超时：0.8s 硬超时 → 降级返回 None → BucketReactionPolicy fallback 中性桶
- 输入：用户说的话 + 说话人身份（speaker_name）
- 输出：7 桶 CODE 之一
- 配置：`ReactionClassifierConfig`（ConfigType），yml 在 `configs/hearing/reaction_classifier.yml`

### WordPoolInterjectPolicy（interject/policy.py）

```
decide（speaking_seconds）:
  if speaking_seconds < 首触发阈值: return NO
  if 与上次应和间隔 < 重触发间隔: return NO
  if 随机不中: return NO
  从词池随机选词（不含停止热词子串）
  return InterjectDecision（interject=True, logos=word）
```

**防连抽**：维护上次应和的时间戳和已用词记录，避免同一话轮内重复说同一个应和词。
**非聆听态不触发**：`decide` 只在 `_on_partial` 中调用，而 `_on_partial` 只在
deliberate=true 时进入。

### SubstringStopWordMatcher（stop_words.py）

```
match（text）:
  normalized = 去标点 + 去空格 + 小写（text）
  for word in stop_words:
    if word in normalized:
      return word
  return None
```

- 词表：`StopWordsConfig`（ConfigType），yml 在 `configs/hearing/stop_words.yml`
- 同 utterance 只触发一次（HearingNucleus 侧维护 `_stop_triggered` 标志）
- 归一化去标点子串匹配——"停 下"（有空格）和"停下"（无空格）都能命中

## 关键设计决定

1. **单核单仲裁域**：所有听觉事件进一个 `HearingNucleus`，显式多意图槽（meta/interject/utterance），不乱建核。
2. **防腐层集中**：所有 wheel 内部依赖写法在 `ArbitrationAdapter` 一个文件中。上层
   `HearingNucleus` 说领域语言（`user_turn_opened`），不说 wheel 原语（`Impulse（strength=200）`）。
3. **策略数据驱动**：改 yml 不重启任何进程。桶/应和词/停止词全走 ConfigStore。
4. **核薄策略厚**：HearingNucleus 本身 ~330 行只做分发+组装。策略逻辑全部在 policy/
   子包中，独立测试、独立替换。
5. **deliberate 在核层决定行为**：listener 只管贴标签，ghost 侧 nucleus 根据标签决定
   是否打断/回应/旁听。两种行为路径共享同一套 nucleus 代码。
