---
created: 2026-07-23
updated: '2026-07-28'
depends: []
description: 独立 Resource Channel App：跨 scheme 资源搜索 + 统一 LRU 桶 + genkits 生成素材 Topic 自动入桶，替代 reflex 的全量资源推送，建立"资源是可查询的工具"心智模型。
milestone: null
priority: P2
status: in_progress
status_note: >-
  2026-07-28 修复与增强：
  （27）EmbeddingRanker._load_model() 改为缓存感知策略：先检查本地缓存，命中则走离线加载
  （local_files_only=True），避免 HuggingFace 不可达时 HEAD 请求超时卡死启动（每个可选配置文件
  5 次重试 × ~120s 超时 → 进程被 Circus 超时 kill）；缓存未命中才尝试在线下载。

  （28）模型加载全链路诊断日志：_is_cached 文件级检查（config.json / tokenizer.json /
  model.safetensors）、加载路径选择（cache HIT → OFFLINE / cache MISS → ONLINE）、
  加载耗时（load / encode 分段）、搜索模式（embed_active=True/False）、
  build 失败详情。方便排查不同机器上的差异化表现。

  （29）【BUG 修复】Searcher._fetch_candidates() 遗漏 limit 参数 —
  list_infos(scheme=s) 默认 limit=50，pil-image 的 75 个候选中后 25 个（含查理芒格图，
  JSONL 第 75 行）被静默截断，导致 search_resources 结果全部来自尾部随机采样（全 [探索]），
  Embedding 向量虽已预编码但因候选缺失而无效。修复：加 limit=9999 拉全量。
  根因分析：main() 的 build 传了 limit=9999（拿全 75 个编码），但搜索路径没传，
  造成"Embedding 就绪但候选集不全"的假象。

  2026-07-24 进度（续）：
  （1）~（26）同上。
title: Resource Channel
updated: '2026-07-28'
---

# Resource Channel

> Use `moss features set-status resource-channel <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

### 现状问题

当前资源进入 AI context 的唯一路径是 `reflex` app 的 `context_messages()`，它对
`ResourceRegistry` 做无差别全量拉取——所有 scheme 的所有资源（locator + description）
每轮注入 `<moss_dynamic>`。这导致：

1. **注意力稀释**：AI 在每轮 context 中看到所有图片、视频、webm 的 description，
   无法区分"当前任务相关的"和"无关的"
2. **幻觉诱导**：context 中存在课程名 + 简介（如 "静夜思 — 李白《静夜思》赏析"），
   触发模型训练数据补全，AI 在未 load_course 的情况下"幻想讲课"
3. **不可扩展**：资源量增长 = context 线性膨胀。当前百级可承受，千级即超 token 预算

根本原因：**披露模式是"全量推送"，而非"按需查询"。** ResourceRegistry 的寻址体系
（scheme://host/path）设计合理，但 reflex 把它当作 context 数据源倾泻，而不是
当作查询后端让 AI 按需访问。

### 目标

将资源暴露从"被注入的 context 背景"转变为"可交互的 Channel 能力"：

- AI 在每轮 context 中只看到资源类型存在性（scheme + 计数）和近期使用的资源桶
- AI 需要具体资源时主动调 `search_resources` 查询，结果入桶并在后续轮次可见
- genkits 生成的素材通过 Topic（`AssetGenerated`）自动入桶，AI 零操作
- 桶内统一 LRU 淘汰，无需手动 pin
- 课程资源（moshi-course）归 moshi channel 独立管理，本 channel 不接管

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

### 1. 部署形态：独立 App（非 Host 内置 Channel）

**选择**：作为独立 MOSS App（`apps/tools/resource_channel/`），独立进程 + Matrix 通讯。

**理由**：
- App 可独立启停、热更新，不影响 host 生命周期
- 未来迁移路径清晰（已是最独立形态）
- 与其他 App（genkits、moshi、reflex）对称——都是"器官"而非"脊柱"

**代价**：跨进程 latency（每轮 context_messages 和 search 调用都经 Matrix）。一阶段
观察实际延迟，必要时可通过 ChannelProxy 的缓存机制优化，不提前做。

### 2. 桶（Bucket）：统一 LRU 管理

**结构**：单一桶，所有资源统一 LRU 淘汰，不再区分搜索区/钉住区。

| 入桶方式 | 触发者 | 说明 |
|---------|--------|------|
| Topic 推送 | genkits 等生成器 | `AssetGenerated` topic → resource_channel 自动入桶 |
| 搜索入桶 | AI 调 `search_resources()` | 搜索结果自动入桶 |

**容量**：20 条，LRU 先进先出。Topic 推送和搜索入桶平等对待——最近使用的保留。

context_messages 中展平展示：

```
【资源桶】
  [pil-image] pil-image://.../moon.jpg "月夜图"（由 genkits/image 生成）
  [local-webm] local-webm://.../ch1.webm "武陵人捕鱼"（由 genkits/video 生成）
  [pil-image] pil-image://.../spring.jpg "春景图"（搜索匹配）

【可用资源】
  pil-image (247) | local-video (15) | local-webm (8) | local-audio (12)
  用 search_resources(query) 搜索，生成素材自动入桶
```

### 3. 素材自动入桶：AssetGenerated Topic

**核心机制**：genkits 生成完成时，除保留现有 Signal 通知 Ghost 外，额外 publish 一个
`AssetGenerated` Topic 事件。resource_channel 订阅该 topic，收到事件后自动将 locator 加入桶。

**链路**：
```
genkits/image: generate() 完成
  ├── Signal("图片已生成: xxx")           ← 保留，通知 Ghost（AI）"生成完成"
  └── publish AssetGenerated topic       ← 新增，resource_channel 自动消费
        │
        ▼
resource_channel 订阅 AssetGenerated
  → on_asset_generated → bucket.add(locator, description, source="generated")
    → 下轮 context_messages 自动可见
```

**为什么用 Topic 而不是 Signal**：
- Signal 是发给 Ghost（AI）的通知，AI 还需要手动调用 `pin`——多了"忘记 pin"的风险
- Topic 是 Channel 间的 pub/sub，resource_channel 直接消费——AI 零操作，100% 覆盖
- 未来任何生成器（不限于 genkits）只需 publish `AssetGenerated` 就能接入

**AssetGenerated TopicModel**：
```python
class AssetGenerated(TopicModel):
    """素材生成完成事件。生成器发布，resource_channel 消费入桶。"""
    locator: str         # 资源 locator（pil-image://... / local-webm://...）
    scheme: str          # 资源 scheme（pil-image / local-webm / local-audio）
    prompt: str = ""     # 生成时的 prompt，作为桶内 description
    tag: str = ""        # 生成时的 tag
    source_app: str = "" # 来源 app（genkits/image, genkits/video）

    @classmethod
    def topic_type(cls) -> str:
        return "resource/asset_generated"

    @classmethod
    def default_topic_name(cls) -> str:
        return "resource/asset_generated"
```

**涉及的生成器**：
| App | 发布时机 |
|-----|---------|
| genkits/image | `generate()` 同步完成时 publish |
| genkits/video | `_watch_completion()` 轮询到 COMPLETED 时 publish |

### 4. 搜索：跨 scheme + BM25 文本检索

**接口**：
```
search_resources(query: str, scheme: str = "", limit: int = 20)
```
- `scheme=""` → 搜所有已注册 scheme（除 `moshi-course`）
- `scheme="pil-image"` → 只搜图片
- `limit` 默认 20，防止桶溢出
- 搜索结果自动入桶
- 空结果返回明确消息："未找到匹配 'xxx' 的资源（已搜: pil-image, local-video, local-webm）。"

**query 质量门禁**：query 长度 < 2 时拒绝搜索并提示"请用至少两个字的描述词"。
防止单字匹配过多。

#### 4a. 架构：Searcher + Ranker 分离

搜索分两层——Searcher 负责跨 scheme 拉取候选 + 质量门禁 + 截断入桶，Ranker 负责
对候选集打分排序。**Ranker 是可插拔的策略接口**，一期 BM25，未来换 embedding
只写新 Ranker，Searcher 和 Channel 接口完全不动。

```
search_resources(query, scheme, limit)
        │
        ▼
┌─────────────────────────────┐
│  Searcher                    │
│  1. 从 ResourceRegistry      │
│     拉取候选资源列表          │
│  2. query 质量门禁           │
│  3. 交给 Ranker 打分         │
│  4. 截断 top-N，返回结果     │
│  5. 结果自动入桶             │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│  Ranker (接口)               │
│  rank(query, candidates)     │
│    → list[ScoredResource]    │
│                              │
│  一期:  BM25Ranker           │
│  二期:  WeightedRanker       │
│  三期:  EmbeddingRanker      │
└─────────────────────────────┘
```

```python
class ScoredResource:
    info: ResourceInfo       # 原始资源信息（locator, description, scheme）
    score: float             # BM25 或向量相似度分数，0~N，用于排序
    match_type: str          # "bm25" | "weighted" | "semantic"，供调试

class Ranker(ABC):
    @abstractmethod
    def rank(self, query: str, candidates: list[ResourceInfo]) -> list[ScoredResource]:
        ...
```

#### 4b. 一期：BM25Ranker（BM25 + jieba 分词）

**为什么是 BM25**：
- 经典信息检索算法，Elasticsearch 的默认排序内核。不依赖模型或 GPU，纯统计
- 输出连续分数而非 0/1 二分——"春景"匹配"春景图"和匹配"春天的景色"得分不同
- IDF 自动压低高频词权重（"的""是"天然不被重视，"桃花"权重高）
- k1/b 参数提供调优空间：改参数不写代码
- Phase 3 做向量检索时 BM25 + embedding 混合排序（hybrid search）是业界标配

**分词**：jieba（纯 Python，几十 KB）。中文查询和描述切分成词再做 BM25：

```
"春天的景色" → ["春天", "的", "景色"]
"武陵人捕鱼" → ["武陵", "人", "捕鱼"]
```

**BM25 分数示意**（k1=1.5, b=0.75）：

```
query = "春景图"

候选 description             BM25 分数
"春景图"                      12.4    ← query 的三个 token 都精确命中
"春日景色图"                   8.7    ← token 部分重叠
"春天的景色，远山和江水"         5.2    ← "春""景"命中但文档长稀释了分数
"春景"                        4.1    ← 命中两个 token，但短文档
"武陵人捕鱼"                   0      ← 无命中
```

**参数**：`k1=1.5`（词频饱和，控制一个词出现多次的边际贡献）、`b=0.75`（文档长度归一化，
b=1 时长文档不受优待，b=0 时长度不影响分数）。初始用默认值，效果不满意时调参。

**实现**：`rank_bm25` 库或自己实现（公式 30 行），通过 IoC 注入给 Searcher。

#### 4c. 未来升级路径

| 阶段 | Ranker | 说明 |
|------|--------|------|
| 一期 | BM25Ranker | BM25 + jieba 分词 |
| 二期 | WeightedRanker | BM25 基础上叠加 tags/字段 权重 |
| 三期 | EmbeddingRanker | 内部存向量，`build()` 预编码全量 description；rank 时 query 向量化 + cosine 相似度 |

**一期 → 三期只换一行**：

```python
# 一期
ranker = BM25Ranker()

# 三期
ranker = EmbeddingRanker(model)
ranker.build(resources)
```

Searcher 代码完全不动。EmbeddingRanker 的内部向量存储（`_vectors: dict`）是自己的
实现细节，不暴露为独立接口。

### 5. 桶生命周期：不持久化

- 会话重启 → 桶清空。AI 通过对话记忆知道"之前在备桃花源记"，重新 search 即可
- discipline 告知："桶是会话级缓存，重启后为空"
- 不持久化的理由：避免"脏桶"（磁盘素材已删除但恢复的 locator 指向空）

### 6. 课程资源（moshi-course）不在本 channel 管理

- `search_resources` 不搜 `moshi-course` scheme
- `list_schemes` 标注 "moshi-course (5) — 课程资源请使用 moshi:load_course"
- 课程-素材关联由 moshi channel 在 course context 中声明

**理由**：课程的生命周期（加载/卸载/状态切变）与 moshi 五状态机深度耦合，
归属 moshi 管理更内聚。

### 7. 桶的语义：近期使用 ≠ 全量可用

discipline 中明确："桶中只保留近期搜索结果和生成素材的缓存。桶外可能存在相关资源，
但当前不在缓存中。找不到自己需要的资源时，尝试扩大搜索范围或更换关键词。"
防止 AI 认为桶 = 素材全集。

## Rejected Alternatives

### 方案 A：Host 内置 Channel

把 Resource Channel 放在 `ghoshell_moss/channels/`，与 `shell_channel` 同级。
**拒绝理由**：独立 App 更灵活（启停/热更新），且与其他 App 对称。一阶段如果跨进程
延迟不可接受，再考虑回退。

### 方案 B：只改 reflex 的 context_messages，不加 Channel

把 reflex 的全量资源列表改为存在性声明 + 远程 search 命令。
**拒绝理由**：reflex 是 UI channel，职责是画面渲染。把资源管理塞进去违反单一职责。
独立 Channel 把"资源查询"做成一等能力，所有 channel 都能用，不止 reflex。

### 方案 C：搜索区 + 钉住区双区模型

2026-07-23 重新审视后废弃。

**原设计**：桶分搜索区（LRU 10 条）+ 钉住区（手动 pin 10 条），AI 手动调 `pin(locator)` 钉住。
**废弃理由**：
- genkits 生成素材后 AI 需要手动 pin → 多一步操作，可能忘记
- 搜索区和钉住区语义重叠——"我用得着的素材"本质一样
- MOSS 已有 Topic 机制可实现 Channel 间自动通知，手动 pin 是多余的中间步骤

### 方案 D：跨 scheme 搜索合并所有 scheme

**拒绝理由**：不同 scheme 的 ResourceInfo 字段不同（图片有 width/height，视频有 duration？没有），
合并列表类型不统一。AI 分三次搜索能自己判断需要什么类型。

### 方案 E：桶持久化到磁盘

**拒绝理由**：脏桶问题（重启后 locator 指向已删除文件）。当前 Ghost 重启低频，
AI 重新 search 即可。

## Implementation Notes

### 文件结构

```
apps/tools/resource_channel/
├── APP.md                # executable: uv, script: main.py
├── main.py               # Channel 入口：context_messages + 命令注册 + 订阅 AssetGenerated
├── src/
│   ├── bucket.py         # 统一 LRU 桶实现
│   ├── searcher.py       # 跨 scheme 候选拉取 + 质量门禁 + 入桶
│   └── ranker.py         # Ranker 接口 + BM25Ranker（一期实现）
├── tests/
│   └── test_bucket.py
│   └── test_searcher.py
│   └── test_ranker.py
│   └── test_channel.py   # test_channel 真链路
└── CLAUDE.md
```

### Channel 接口

```
context_messages():
  → 资源桶（统一 LRU，包含搜索命中 + Topic 推送的生成素材）
  → 可用资源类型（scheme + 计数）

commands:
  search_resources(query, scheme="")             → 搜索结果入桶，以 Observe 返回触发 Re-Act
  flush_bucket()                                → 清空桶
  list_schemes()                                → 列出可用资源类型
```

### Topic 订阅

```
resource_channel 启动时订阅 AssetGenerated topic:
  → 收到事件 → bucket.add(locator, description=prompt, source=source_app)
```

### context 中只展示摘要

只注 locator + description + 来源 一行，不展开完整 ResourceInfo。尺寸估计：
- 桶 20 条 × ~140 字/条 = ~2800 字
- 可用资源行 ~120 字
- 总计 ~3000 字（~1000 tokens），可接受

### 搜索结果排序（一期：BM25 + jieba）

**流程**：
1. jieba 对 query 和每个候选 description 分词
2. 以全量候选集建 BM25 索引，计算 IDF
3. 对每个候选算 BM25 分数（连续值，非 0/1 二分）
4. 按分数降序排序，截断 top-N

**依赖**：`jieba`（中文分词）、`rank_bm25`（BM25 实现），均纯 Python，pyproject.toml 声明。

**与未来 embedding 的衔接**：EmbeddingRanker 替换 BM25Ranker 时，`_fetch_candidates` 和
`search_resources` 命令逻辑完全不动——Ranker 是实现细节，Searcher 只调 `ranker.rank()`。

### 8. 搜索结果数量：系统控制，不暴露给 AI

AI 不应该决定"返回几条"——这是一个实现细节。系统内部通过分数阈值自适应过滤：

```python
_MAX_HITS = 10           # 最多返回 10 条
_MIN_SCORE_RATIO = 0.15  # 分数低于最高分 15% 的结果视为不相关
_MIN_ABSOLUTE_SCORE = 0.5  # 绝对底线，过滤仅命中高频词的噪音
threshold = max(max_score * 0.15, 0.5)
hits = [r for r in ranked if r.score >= threshold][:_MAX_HITS]
```

**效果**：搜索结果天然区分"相关"和"不相关"——分数断崖处自然截断，不会出现勉强沾边
的结果。

### 9. 搜索结果作为 Observe 返回

`search_resources` 返回 `CommandUtil.observe(summary)` 而非纯字符串。

**理由**：搜索结果不是普通命令输出，而是 AI 发现的新世界信息。Observe 返回会触发
MOSS Mindflow 的 Re-Act 循环——AI 看到结果后重新观察、思考、行动，而非在命令输出
里读完文本就继续。与 genkits 的 `Signal("图片已生成")` 对称：都是"世界状态变了，
请重新观察"。

### 10. 启动种子（Discovery Seed）

启动时从 ResourceRegistry 中**随机采样 5 条**资源入桶，source 标记为 `"discovery"`。

**理由**：空桶让 AI 无从感知"有什么可用"。种子样本建立初始心智模型，降低搜索门槛。

**设计**：
- `random.sample` 跨所有可搜索 scheme，天然均匀分布
- source 标签 `"启动发现"`，区别于搜索/生成/Topic
- 种子失败不阻断启动（try/except + log warning）
- flush 后不补种——flush 就是"我要清空"
- 不持久化，重启重新随机

### 11. 二期 Ranker：EmbeddingRanker（bge-small-zh-v1.5）

**动机**：BM25 是词袋匹配，"月亮"搜不到"月球"，"捕鱼"搜不到"钓鱼"。嵌入模型
通过语义向量化解决同义词/近义词匹配问题。

**模型选择**：`BAAI/bge-small-zh-v1.5`
- ~100MB，CPU 可用，无需 GPU
- 中文原生模型，C-MTEB 榜单第一梯队
- 512 维向量，百级资源秒级推理

**架构**：不改 Searcher 和 Channel 接口，只换 Ranker 实现——这正是 Ranker 接口
设计的意图。

```python
class EmbeddingRanker(Ranker):
    def build(self, candidates):       # 启动时预编码全量 description
        embeddings = model.encode(texts, normalize_embeddings=True)
        self._vectors = {c.locator: vec for c, vec in zip(candidates, embeddings)}

    def rank(self, query, candidates):  # query 向量化 + cosine 相似度
        q_vec = model.encode(query, normalize_embeddings=True)
        scores = [dot(q_vec, self._vectors[c.locator]) for c in candidates]
        return sorted(ScoredResource(..., match_type="semantic"))
```

**阈值调整**：embedding 分数是 0~1 的 cosine 相似度，与 BM25 的无上限分数不同：
```python
_MIN_COSINE_SCORE = 0.3  # cosine < 0.3 基本不相关
_MAX_HITS = 10
```

**切换方式**：
```python
ranker = EmbeddingRanker()
ranker.build(candidates)                     # 启动时预编码一次
searcher = Searcher(registry, bucket, ranker) # 其余逻辑完全不动
```

**与一期 BM25 的关系**：
| | BM25Ranker | EmbeddingRanker |
|---|---|---|
| 匹配方式 | 词袋（token overlap） | 语义向量（cosine 相似度） |
| 分数范围 | 0 ~ N（无上限） | 0 ~ 1 |
| 同义词 | ✗ | ✓ |
| 依赖 | jieba + rank_bm25 | sentence-transformers + 模型下载 |
| 首次启动 | 即时 | 需下载模型 ~100MB |

**依赖**：`sentence-transformers`，pyproject.toml 声明。

### 12. 混合排序：BM25 + Embedding

**动机**：纯 BM25 精确但召回窄（"渔夫"搜不到"渔人"），纯 Embedding 召回宽但
有"高分地板"（无关素材 cosine ≥ 0.54，永不为 0）。两者互补——BM25 当锚防翻车，
Embedding 当帆发现锚看不见的东西。

#### 12a. 架构：并行打分 + 加权合并

BM25 和 Embedding **没有先后顺序**，对同一批候选并行打分，然后按 locator 对齐合并。
不是 cascade（"先 BM25 筛再 Embedding 精排"）——那样会误杀 BM25=0 但语义相关的结果。

```
search(query, scheme)
  │
  ├─ Step 1: 拉取候选（全量，无过滤）
  │
  ├─ Step 2: 并行打分（无先后）
  │   ┌──────────────┐  ┌────────────────┐
  │   │ BM25Ranker   │  │ EmbeddingRanker│
  │   │ rank(all)    │  │ rank(all)      │
  │   └──────┬───────┘  └───────┬────────┘
  │          └────────┬─────────┘
  │                   ▼
  ├─ Step 3: 合并（按 locator 对齐）
  │   bm25_cal = clamp(bm25_raw / BM25_SCALE, 0, 1)
  │   hybrid   = α × bm25_cal + (1-α) × emb_raw
  │
  ├─ Step 4: 单阈值过滤 + top-N 截断
  │   hybrid ≥ MIN_SCORE → 排序 → 取前 MAX_HITS
  │
  ├─ Step 5: 入桶
  └─ Step 6: 返回 SearchResult
```

#### 12b. 参数选择

基于 116 条测试用例 × 100 参数组合的网格扫描（`tests/test_hybrid_grid_search.py`），
核心指标：精确匹配成功率 / 语义召回 / 噪音过滤 / 区分度。

| 参数 | 值 | 推导 |
|------|---|------|
| **α** | **0.6** | BM25 占 60% 保精确率，Embedding 占 40% 保召回率。α=0.7 时"弹拨类乐器→琵琶"被过滤（BM25=0），α=0.6 时刚好过线 |
| **BM25_SCALE** | **12** | 当前 97 条语料中 BM25≥12 视为"置信匹配"（约 Top 3-5 条可达）。Scale=5 时 BM25 过饱和（B 组虚高 0.87），12 最干净 |
| **MIN_SCORE** | **0.30** | 纯 BM25=0 时 hybrid = 0.4×emb。emb 地板 0.54 → hybrid=0.216，MIN=0.30 要求 emb≥0.75 才能过线——只放高质量语义匹配进来 |
| **MAX_HITS** | **10** | 不变 |

**敏感度分析**（scale=10, min=0.28 下各 α 对比）：

| α | A-精确 | B-语义 | E-无匹配 | 评价 |
|---|--------|--------|----------|------|
| 0.3 | 0.88 | 0.72 | 0.53 | 嵌入过重，噪音失控 |
| 0.5 | 0.90 | 0.68 | 0.43 | 折中但仍偏松 |
| **0.6** | 0.91 | 0.66 | **0.27** | **精确和召回的最佳平衡** |
| 0.7 | 0.93 | 0.64 | 0.23 | 更干净但语义召回略降 |

#### 12c. 关键场景验算

| 场景 | BM25 | Emb | Hybrid(α=0.6) | 结果 |
|------|------|-----|--------------|------|
| "李白月下独酌"→月下独酌饮酒 | 17.4 | 0.84 | **0.93** | Top1 稳 |
| "诗人喝酒"→李白独酌 | 4.5 | 0.80 | **0.54** | 中上游可见 |
| "渔夫划船"→渔人扁舟 | 0 | 0.77 | **0.31** | 末尾但可见 |
| "弹拨乐器"→琵琶 | 0 | 0.76 | **0.30** | 临界过线 |
| "恐龙"→无匹配 | 0 | 0.70 | **0.28** | 过滤 ✓ |
| "吃火锅"→无匹配 | 0 | 0.67 | **0.27** | 过滤 ✓ |
| "下雪的冬天"→无匹配 | 0 | 0.68 | **0.27** | 过滤 ✓ |

#### 12d. 与 BM25-only 的切换

```python
# 一期
ranker = BM25Ranker()

# 二期混合
ranker = HybridRanker(
    bm25=BM25Ranker(),
    embed=EmbeddingRanker(),
    alpha=0.6,
    bm25_scale=12.0,
    min_score=0.30,
    max_hits=10,
)
```

Searcher 代码完全不动——Ranker 是实现细节。

EmbeddingRanker 未就绪时（模型未下载等），HybridRanker 自动降级为纯 BM25（α=1.0）。

**2026-07-24 工程落地**：EmbeddingRanker + HybridRanker 已从测试脚本移入 `src/ranker.py` 正式类，`main.py` 启动时预编码全量候选并注入 HybridRanker 到 search 命令。Searcher 阈值逻辑改为首项零分判空，兼容 hybrid (0-1) 与 BM25 (0-N)。依赖声明在 `pyproject.toml`。

### 13. 低分尾部长尾随机化

**动机**：当前阈值模型意味着 score < 0.30 的素材永远不会出现在搜索结果中。
在 97 条小素材库中不明显，但素材增长后，"中部素材"（如第 11-30 名）将被反复命中
而长尾素材永远冷冻。需要引入"低分区的受控随机性"，让冷门素材偶尔曝光。

**核心思路**：搜索结果分两段——
- **头部（确定性）**：Top-K 保持纯分数排序，不受随机性影响。K 建议 3-5。
- **尾部（随机性）**：剩余位置从"低分池"中概率采样。采样权重与 hybrid 分数成正比
  （softmax 温度采样），不是均匀随机——高分低分有概率差，但不是 0。

**场景**：
```
搜索"山水画" → BM25=0 emb=0.65 的某幅冷门山水图
  - 确定性排序：永远排在第 15-20 名，不会进 Top 10
  - 长尾随机化：偶尔被采样进第 8 名，AI 看到后可能使用它
  → 素材库的"曝光公平性"提升，不会因为初始分数低就永无天日
```

**设计原则**：
- 头部确定性不可动摇——"李白月下独酌"搜"李白"必须永远第一
- 尾部的随机是"加权随机"，不是均匀洗牌——高分仍比低分更可能被选中
- 随机种子不跨请求保持——同一搜索词每次结果尾部可不同
- 不影响桶的入桶逻辑——进桶的是确定性 Top-N，随机采样的额外结果不进桶
  （防止桶被低分素材污染）

**待定参数**：头部确定性数量 K、温度 τ、尾部采样数量。

**2026-07-24 实现**：HybridRanker.rank() 两段式输出。
- 参数：`head_k=5`, `tail_k=5`, `tau=1.0`
- 头部：top-5 中 score >= min_score(0.30) 的保持确定性排序
- 尾部：从剩余全量候选池 softmax(τ=1.0) 加权随机采样最多 5 条，`stochastic=True`
- Searcher 入桶时跳过 stochastic 结果，防止低分素材污染桶
- SearchResult.summary() 对随机采样结果标注 "[探索]"

---

---

### 14. 诊断与 Bug 修复记录（2026-07-28）

#### 14a. HuggingFace 网络超时 → EmbeddingRanker 离线加载

**现象**：resource_channel 启动后进程消失，debug.log 停在 "seeded bucket with 5
discovery resources"，没有 "HybridRanker ready" 日志。stderr 显示
`'timed out' thrown while requesting HEAD https://huggingface.co/...`。

**根因**：sentence-transformers 即使模型权重已缓存到本地，仍会对可选配置文件
（adapter_config.json、processor_config.json 等）发起 HEAD 请求。这些文件 BGE 模型
本不需要，但库仍会尝试获取。由于 HuggingFace 在部分网络环境不可达，HEAD 请求 TCP 超时
（~120s）而非快速返回 404，5 次重试 × 多个文件 = 每次启动卡 10+ 分钟，超过 Circus
超时被 kill。

**修复**：`ranker.py` — `EmbeddingRanker._load_model()` 改为缓存感知策略：
1. `_is_cached()` 检查 config.json / tokenizer.json / model.safetensors 是否存在
2. 缓存完整 → 设置 `local_files_only=True` + `HF_HUB_OFFLINE=1`，秒级离线加载
3. 缓存缺失 → 在线下载（首次安装场景）

#### 14b. 搜索结果全 [探索] → _fetch_candidates 遗漏 limit

**现象**：search_resources 全部结果都是 [探索]（stochastic=True），包含与查询完全无关
的内容。离线复现却能得到正确的高分命中。

**排查过程**：
1. 确认 EmbeddingRanker 成功加载（debug.log: "embed=active, 105 candidates"）
2. 离线用全部 75 个 pil-image 候选复现 → Hybrid 正确给出查理芒格图 0.91 分
3. 但在线结果 #1 是"农家宴席 0.12"——完全不同的候选
4. 对比纯 BM25 → 查理芒格 14.45 分，其他全部 0 分
5. 线索：如果查理芒格在候选集中，无论 BM25 还是 Embedding 都不可能漏掉

**根因**：`searcher.py:165` — `_fetch_candidates()` 调用
`self._registry.list_infos(scheme=s)` 时**未传 limit 参数**。
`InMemoryResourcesRegistry.list_infos()` 默认 `limit=50`。
pil-image JSONL 有 75 行，查理芒格图在第 75 行（末行），被截断。

对比：同一个文件中的 `list_schemes()` 和 `main()` 的 build 都正确传了 `limit=9999`。
只有搜索路径遗漏。

**完整因果链**：
```
_fetch_candidates 无 limit
  → list_infos 默认 limit=50
    → 只返回 JSONL 前 50 行
      → 查理芒格（第 75 行）永远不在候选集中
        → BM25 在所有 50 个候选中零命中
          → Embedding 语义分全 < 0.30
            → HybridRanker 头部为空
              → 全部 5 条来自尾部随机采样
                → 全部标记 [探索]
```

**修复**：`searcher.py:165` — `list_infos(scheme=s)` → `list_infos(scheme=s, limit=9999)`。

**教训**：`main()` 的 build 路径和搜索路径使用相同的 `list_infos` 接口但参数不一致，
导致"Embedding 就绪但候选集不全"的假象。未来应统一封装候选拉取逻辑，避免分散调用。

### 与现有系统的交互

- **注册**：`show_moshi` mode 的 `bringup_apps` 中添加 `tools/resource_channel`
- **genkits/image**：`generate()` 完成时 publish `AssetGenerated` topic
- **genkits/video**：`_watch_completion()` 的 COMPLETED 分支 publish `AssetGenerated` topic
- **reflex 改造**：移除 `context_messages()` 中的全量资源拉取，改为只展示当前
  layout state（资源信息由 Resource Channel 提供）
- **moshi 不变**：课程列表和课程素材仍在 moshi channel 的 context 中管理
