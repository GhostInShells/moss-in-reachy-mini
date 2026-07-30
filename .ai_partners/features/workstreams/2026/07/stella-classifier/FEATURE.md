---
created: 2026-07-29
depends: []
description: Stella embedding 检索作为 Qwen 之外的第二个 ReactionClassifier 后端， 通过 .env 切换，条目级匹配返回桶
  CODE。
milestone: null
priority: P1
status: completed
status_note: M1 全链路验收通过:A/B定评(qwen 77.0% vs stella 70.9%/p50 40ms)、扫阈0.55、实机11句全命中;配置已按后端拆分支撑横向拓展
title: Stella Embedding 反应分类器
updated: '2026-07-30'
---

# Stella Embedding 反应分类器

> Use `moss features set-status stella-classifier <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

当前生产只有 Qwen 3B（Ollama）一个分类器后端——需要 GPU、占用显存、p50 ~300ms。
技术评审（2026-07-29）确认 Stella embedding 检索在 held-out 34 条上打平 Qwen 3B（85.3%），
但延迟仅 18ms、CPU 400MB、不抢 GPU。加 Stella 作为可切换后端，让部署按硬件条件选：

- 有 GPU → Qwen（改 desc 即时生效，理解型分类）
- 纯 CPU / 低配设备 → Stella（18ms 不抢资源，匹配型分类）

两个后端共享 `ReactionClassifier` 接口，上游 `BucketReactionPolicy` 零改动。

## Background

详见技术评审文档：`MOSS in Reachy Mini：意图分类器选型技术评审.md`（2026-07-29，
本地文档未入库；核心结论已摘录如下，仓库内以本节为准）。

核心结论：
- **Route A (Qwen 3B)**：LLM 理解型，读桶 `desc` 推理输出 CODE。85.3%，~300ms，需 GPU
- **Route B (Stella)**：Embedding 匹配型，用户话与 egs 向量做余弦相似度。85.3%，18ms，CPU 400MB
- **34 条 held-out 不足以分高下**——差 1 条 = 3pp。更大的 CSV 数据集（~1000 条）才能获得可靠区分力
- 两条路线在评审时都实现过同一 `ReactionClassifier` 接口

**评审资产不在本仓库**：评审用的 170 条标注集、Stella 原型、带 `--backend` 的 eval
脚本在本地实验工作区完成后已删除。本 feature 按评审结论重写实现；数据从仓库现有
115 条标注（`filler_bucket_eval/dataset.py`，23 细桶 × 5）重新导出。

**范围（本 feature）**：在 M1 Mac 上跑通全链路（评审即在此环境实测 18ms）。
低配 CPU 设备（如树莓派级）的实测延迟、torch/sentence-transformers 在 aarch64
上的安装可行性，列为后续工作，不在本 feature 验收。

## Design Index

- `src/framework/mindflow/hearing_nucleus/policy/reaction/classifier.py` — `ReactionClassifier` ABC
- `src/framework/mindflow/hearing_nucleus/policy/reaction/qwen_ollama.py` — 现有 Qwen 实现（参考）
- `src/framework/mindflow/hearing_nucleus/policy/reaction/policy.py` — `BucketReactionPolicy`（不需改）
- `src/framework/mindflow/hearing_nucleus/policy/config.py` — `ReactionClassifierConfig`（调度层：enabled+backend）+ `QwenClassifierConfig` / `StellaClassifierConfig`（按后端拆分，2026-07-30）
- `src/framework/mindflow/hearing_nucleus/nucleus.py` — `HearingNucleusMeta.factory()`（需改分发逻辑）
- `.moss_ws/configs/hearing/reaction_classifier.yml` — 调度层配置（enabled + backend）
- `.moss_ws/configs/hearing/reaction_classifier_qwen.yml` / `reaction_classifier_stella.yml` — 各后端参数（一后端一 yml）
- `.moss_ws/.env` — 环境变量（需加 `REACTION_CLASSIFIER_BACKEND`）
- `.moss_ws/scripts/filler_bucket_eval/main.py` — 评测脚本（需加 `--backend`，数据源切 CSV）
- `.moss_ws/scripts/filler_bucket_eval/dataset.py` — 现有 115 条标注（导出 CSV 后 `EVAL_SET` 退役，映射表保留）
- `.moss_ws/configs/hearing/reaction_entries.csv` — 标注数据集（新建，Phase 4）

## Key Decisions

### 1. 匹配策略：条目级匹配 + 桶内 max-pooling

Stella 不做 7 桶的"理解型"分类——它没有理解能力，只能靠 egs 覆盖密度。
1000 条 CSV 做条目级最近邻匹配，按桶内 max-pooling 聚合后选最高分桶返回 CODE。

```
classify(text, buckets):
    user_vec = model.encode(text)           # (1792,)
    for bucket_code, entries in csv_entries:
        scores = cosine_sim(user_vec, entry_vecs)
        bucket_score = max(scores)           # 桶内 max-pooling
    best_code = argmax(bucket_scores)
    return best_code if max_score >= threshold else None
```

**Why not top-1 nearest neighbor directly?** 太脆弱——1000 条里一条标错的离得近就翻车。
Max-pooling 多一层保险，也是技术评审里 Route B 验证过的做法。

**Why not bucket-level matching (只用 82 egs)?** WOW 桶仅 8 条 egs，盲区太大。
条目级匹配用 1000 条覆盖表达空间，不再受单桶 egs 数量天花板限制。

### 2. 对外接口不变，buckets 参数作候选集过滤器

`StellaClassifier` 实现 `ReactionClassifier` ABC，签名不变：

```python
async def classify(self, text: str, buckets: dict) -> str | None
```

返回桶 CODE（如 `"POS"`），不是直接返回垫话文本。`BucketReactionPolicy` 拿到 CODE
后照常查桶、抽垫话、渲染 CTML。两个后端对上游完全透明。

`buckets` 的 desc/egs 在 Stella 后端中**不参与匹配计算**（仅用 CSV 条目），但其
键集合用作**候选集过滤器**：max-pooling 只在「CSV code ∩ buckets 键」上进行，
CSV 里过期/多余的桶自动被忽略，不参与竞争。这保证返回的 CODE 必然是 buckets
的键之一——上游 `buckets[code]` 查表永不 KeyError，也满足 ABC「桶改了分类目标
随之改」的契约（删桶即时生效；加桶需 CSV 补条目）。首次 classify 发现 CSV 有
不在 buckets 的 code 时打一条 warning。

需同步放宽 `classifier.py` ABC docstring：「据 desc/egs 构建判别 prompt」是
理解型后端的消费方式，匹配型后端只消费键集合。

### 3. 后端切换：.env 变量

沿用项目现有模式——YAML 写 `$VAR` 占位，`.env` 写实际值，`resolve()` 替换。

**.env 新增：**
```env
REACTION_CLASSIFIER_BACKEND=qwen   # qwen | stella
```

**reaction_classifier.yml（调度层）：**
```yaml
backend: $REACTION_CLASSIFIER_BACKEND
```

后端各自的参数按「一后端一 yml」拆分（2026-07-30 重构，见 Implementation Notes）：
`reaction_classifier_qwen.yml`（url/model/timeout/keep_alive）、
`reaction_classifier_stella.yml`（model_name/threshold/device/timeout）。

Stella 的模型名/阈值/设备放 YAML 而非 .env——这些是稳定配置，不像后端选择那样需要按部署切换。

### 4. 模型加载：warmup() 延迟加载

`__init__` 只记录配置，不加载模型。`warmup()` 中加载 Stella 到内存（~400MB）。
和 Qwen 的 warmup 契约一致；disabled 时不占内存。

### 5. CSV：单一标注数据源，匹配语料兼评测集

一份 CSV 是项目**唯一**的反应分类标注源——同时是 Stella 的匹配条目库和
qwen/stella 两个后端共用的评测集。`dataset.py` 的 `EVAL_SET` 导出后退役
（细桶→生产桶等映射表保留在 `dataset.py`）。

格式三列：`user_text,fine_code,bucket_code`（23 细桶 + 7 生产桶）：

```csv
我好累,TIRED,NEG
帮我开个灯,ACK,DO
```

保留细桶列的理由：现有 115 条本来就带细桶标注，导出时保留是零成本，
且保住「NEG 该不该拆」等评审遗留问题的验证能力，1d-23 eval 模式也能继续跑。
未来新增条目允许 fine_code 留空，只标生产桶，不增加标注心智负担。

**Held-out 隔离机制**（评审数据泄露教训的落地）：
- eval 加载 CSV 后在内存中做分层 80/20 split（固定 seed），qwen/stella
  都只在同一 held-out 20% 上评测——同一把尺子
- Stella 评测时通过构造参数 `entries=` 注入 80% 训练子集做匹配库
  （模仿 Qwen 现有 timeout/model 覆盖模式），held-out 句子绝不进匹配库
- 生产时 `entries=None` → warmup 加载全量 CSV
- 已知妥协：扫阈曲线在 80% 库上测，生产用全量库，阈值有轻微低估（库更大
  →分数只高不低），可接受

数据分两步：
1. **第一步（本 feature）**：从 `dataset.py` 现有 115 条标注导出 CSV，先跑通全链路。
   **注意：115 条 × 20% ≈ 23 条 held-out，比评审的 34 条还少——第一步的评测数字
   只是冒烟测试（链路通、量级不离谱），不构成 A/B 结论，别拿它下判断**
2. **第二步（已完成，2026-07-30）**：扩到 981 条——手工标核心表达 + LLM 对已有标注
   做同义改写，每条人工过一眼。7 桶均衡（137–143 条/桶）；其中 115 条新条目按
   本节约定 fine_code 留空、只标生产桶

### 6. 依赖：sentence-transformers

```bash
pip install sentence-transformers
```

Stella 可通过 `SentenceTransformer("infgrad/stella-base-zh-v3-1792d")` 加载，
同时兼容 BGE 等其他 embedding 模型，以后切模型不用换依赖。

### 7. 阈值：初始 0.5，eval 加扫阈模式

cosine similarity < threshold 时 `classify()` 返回 None → 上层 fallback 中性垫话。

阈值前提：**归一化向量的 cosine**（`encode(normalize_embeddings=True)`），
否则 0.5 无意义。初始值 0.5 偏保守。评测脚本加 `--sweep-threshold` 模式输出
精度-覆盖率曲线，上线前根据曲线选最终值。
（已定：2026-07-30 千条集扫阈定 0.55 并写入 yml，见 Implementation Notes「扫阈定值」）

配套可观测性：classify 低分回退（best_score < threshold）时打一条结构化
debug log（text 摘要 + best_code + best_score），线上才能验证扫阈选的值、
观测回退率。这是技术评审「低置信度日志」项的最小落地。

### 8. warmup 失败降级语义：与 Qwen 对齐

Stella 首次加载需从 HF 下载 ~400MB，离线/断网时 `warmup()` 会失败。降级语义
与 Qwen 一致（`qwen_ollama.py` 模式）：warmup 失败只 log warning（含 HF_ENDPOINT
提示），置内部 disabled 态，`classify()` 恒返回 None 走中性兜底——绝不让
HearingNucleus 起不来。同时实现 `enabled` 属性对齐 Qwen（尊重 config 的
`enabled` 开关）。

### 9. classify 走 run_in_executor + 硬超时

虽然 M1 上单句编码 ~18ms，`classify()` 仍与 Qwen 一致：`run_in_executor` +
复用 config `timeout` 硬超时。成本三行代码，换来「绝不阻塞感知事件循环」的
不变量——将来上低配 CPU 设备（编码可能几百 ms）不用回头改并发模型。

### 10. CSV 条目编码缓存

CSV 条目在 `warmup()` 时全量编码为向量矩阵。`classify()` 只编码用户单句（18ms），
不重复编码条目。CSV 文件变更需重启或调用 `warmup()` 重新加载。

## Implementation Plan

### Phase 1: 配置层

1. `config.py` — `ReactionClassifierConfig` 加字段：
   - `backend: str = "qwen"`
   - `stella_model_name: str = "infgrad/stella-base-zh-v3-1792d"`
   - `stella_threshold: float = 0.5`
   - `stella_device: str = "cpu"`
   - `resolve()` 中给 `backend` 加 `$VAR` 回退逻辑

2. `reaction_classifier.yml` — 加 `backend` + Stella 字段
3. `.moss_ws/.env` — 加 `REACTION_CLASSIFIER_BACKEND=qwen`
4. `.moss_ws/.env.example` — 同步

### Phase 2: StellaClassifier 实现

5. 新建 `src/framework/mindflow/hearing_nucleus/policy/reaction/stella.py`：
   - `StellaClassifier(ReactionClassifier)`
   - `__init__(configs, *, entries=None, threshold=None)`: 读 `ReactionClassifierConfig`，
     存配置，不加载模型；`entries=` 覆盖供 eval 注入 split 子集（模仿 Qwen 的
     timeout/model 覆盖模式），`threshold=` 覆盖供扫阈
   - `enabled` 属性：尊重 config `enabled`；warmup 失败后置 disabled
   - `warmup()`: 加载 `SentenceTransformer` + 编码条目为向量矩阵
     （`normalize_embeddings=True`）；失败只 warning + 置 disabled，不抛
   - `classify(text, buckets)`: `run_in_executor` + config `timeout` 硬超时；
     编码 text → cosine → 「CSV code ∩ buckets 键」上 max-pooling → 阈值判断 →
     返回 CODE 或 None；低分回退打结构化 debug log
   - CSV 路径经 workspace configs 目录解析（不用 `Path(__file__)` 拼）
6. `classifier.py` — ABC docstring 放宽：desc/egs 是理解型后端的消费方式，
   匹配型后端只消费 buckets 键集合作候选集

### Phase 3: 工厂分发

7. `nucleus.py` — `HearingNucleusMeta.factory()` 改为按 `conf.backend` 分发：
   ```python
   _backends = {
       "qwen": QwenReactionClassifier,
       "stella": StellaClassifier,
   }
   classifier_cls = _backends.get(conf.backend, QwenReactionClassifier)
   classifier = classifier_cls(configs)
   ```
   backend 值不认识时回退 qwen 并打一条 warning——静默回退会掩盖 .env 拼写错误

### Phase 4: CSV 数据集

8. 从 `dataset.py` 的 115 条标注（23 细桶 × 5）导出 CSV：
   `user_text,fine_code,bucket_code`，bucket_code 经 `C7_MAP` 归一
9. 放置位置：`.moss_ws/configs/hearing/reaction_entries.csv`（与 buckets YAML 同级）

### Phase 5: 评测脚本（统一数据协议）

10. `filler_bucket_eval/main.py`：
    - 数据源切换为 CSV（`EVAL_SET` 退役；`C7_MAP` 等映射表保留在 `dataset.py`）
    - 加载后按 bucket_code 分层 80/20 split（固定 seed），**qwen 和 stella
      都只在同一 held-out 20% 上评测**——同一把尺子，数字可比
    - 加 `--backend {qwen|stella}` 参数；stella 时以 `entries=` 注入 80% 子集
    - 加 `--sweep-threshold` 模式：遍历阈值 0.3–0.8 step 0.05，输出精度-覆盖率表
    - **实现时发现**：1d-23 / 2d 模式已死——其配置类（`ReactionBuckets2DConfig`/
      `ReactionBuckets23Config`）、`qwen_2d` 与 yml 资产在 e809fc2f（2026-07-23
      1D-7 定稿）已删除，旧 main.py 在当前代码上本就 import 失败。评测脚本收敛为
      仅 1d-7 生产桶模式；CSV 的 fine_code 列照原计划保留（细桶分辨力、NEG 拆桶
      验证力），将来复活细桶评测从 git 恢复资产即可

### Phase 6: 测试

11. `tests/hearing/policy/test_reaction_policy.py` — 加 `_StubStellaClassifier` 或复用现有 stub，验证 `BucketReactionPolicy` 行为不变

## Implementation Notes

- **配置按后端拆分（2026-07-30，落地后重构）**：`ReactionClassifierConfig` 原混装
  qwen/stella 字段（stella_ 前缀区分），拆为调度层（enabled+backend，yml 不变名）+
  `QwenClassifierConfig`（reaction_classifier_qwen.yml）+ `StellaClassifierConfig`
  （reaction_classifier_stella.yml，字段去 stella_ 前缀）。timeout 各持一份（两后端
  延迟差 7.5 倍，共享值本是妥协）。横向拓展路径：新后端 = 新配置类 + 新 yml +
  factory `_backends` 注册一行。env 变量名不变
- **冒烟结果（2026-07-30，115 条 CSV，seed=20260730，held-out 23 条——仅链路验证，
  不构成 A/B 结论）**：stella 16/23=69.6% p50 46ms；qwen 3b 21/23=91.3% p50 307ms。
  扫阈曲线拐点在 0.55（coverage 91.3% / precision 76.2%），阈值维持 0.5 待扩集后再定
- **生产链路验证通过（2026-07-30，TUI 实跑）**：你好→SOCIAL、今天好热→POS 等分类正确，
  计算 163~414ms、排队 0ms、warmup 14.5s（排队 0 / 模型加载 12.2s / 条目编码 2.3s）。
  过程中踩了三个生产环境专属的坑，均已修复（见下），standalone 测试全测不出来：
  1. **默认 executor 排队饿死**：ghost 进程的 asyncio 默认线程池被框架高频共用
     （wheel `topic/window.py` 每个 topic 回调、`zenoh_topics.py` 每次 publish 都往里丢），
     stella 的任务排队等待吃光硬超时预算——实测 warmup 62.7s、classify 全量超时，
     standalone 却 7s/50ms。修复：stella 自建 `ThreadPoolExecutor(max_workers=1)` 专线，
     附带 `torch.set_num_threads(1)` 防 intra-op 多线程与事件循环/音频线程互相踩踏。
     **教训：带硬超时的 latency-sensitive 路径绝不用 `run_in_executor(None, ...)`**
  2. **HF hub 联网检查卡死 warmup**：模型已缓存但被墙网络下，SentenceTransformer
     默认仍逐文件联网检查（多次重试 × ~10s），卡数分钟。修复：`local_files_only=True`
     缓存优先加载，失败才回退联网——不再依赖 `HF_HUB_OFFLINE` env 是否传到 ghost 进程
  3. **模块级 logger 生产不落盘**：workspace logging.yml 只给 `moss` logger 配 handler，
     `logging.getLogger(__name__)` 的日志在生产进程里全部丢失，首轮排障零可观测。
     修复：改用 `get_moss_logger()`，并加分段计时日志（classify 打「总/计算/排队」，
     warmup 打「排队/模型加载/条目编码」）——再变慢一眼定位是哪段
- **timeout 0.8s → 1.2s**（reaction_classifier.yml）：生产进程 CPU 忙时（TTS 播放中）
  单句计算可冲过 800ms 撞超时（实测 5 句丢 2 句）。垫话在 LLM 思考期说，晚几百 ms 无感
- **warmup 期间的 turn 走中性兜底（已知语义，非 bug）**：HearingNucleus `__aenter__`
  先置 running 再 await warmup，warmup 那 ~15s 内的用户语音 classify 返回 None
  （有 WARNING 日志），垫话走 fallback 池，warmup 完成后自动切桶内短语
- **HF 离线加载**：模型已缓存时,断网/被墙环境加载会卡在 HF hub 联网检查
  （0% CPU 假死）。设 `HF_HUB_OFFLINE=1` 强制走本地缓存（代码已缓存优先，env 作双保险）
- **依赖 opt-in**：`sentence-transformers` 放 pyproject `[project.optional-dependencies]`
  的 `stella` extra——qwen 后端与其余 hearing policy 不背这个重依赖
- **附带修复**：`policy.py` `_render_bucket` 引用不存在的 `self._emotion_chan`
  （70ec298d 改在线 cache 判定时漏改此行），改回模块常量 `_EMOTION_CHAN`；
  main 上 test_reaction_policy 的 3 个失败即此因
- **warmup 在 stella 专用线程里跑**：`SentenceTransformer` 加载和 CSV 编码提交到
  专用单线程 executor，不阻塞事件循环也不与默认线程池排队。生产实测 14.5s
  （模型加载 12.2s 是启动风暴期 CPU 竞争，standalone ~2-5s）。低配设备上此时长
  需重新评估（后续工作）；条目向量落盘缓存的取舍见下方专条
- **classify 与 Qwen 同构**：executor + config `timeout` 硬超时（Key Decision 9），
  不因 M1 上 18ms 快就同步跑在事件循环上；差异是 stella 用专用单线程池而非默认池（见上）
- **buckets 参数消费其键集合**：候选集过滤（Key Decision 2），desc/egs 不参与匹配
- **Stella 模型下载**：`SentenceTransformer` 首次加载时自动从 Hugging Face 下载
  `infgrad/stella-base-zh-v3-1792d`（~400MB）。国内网络设 `HF_ENDPOINT=https://hf-mirror.com`。
  项目已有 `huggingface_hub` 依赖（`ecapa_backend.py` 在用），只需额外 `pip install sentence-transformers`。
  下载/加载失败按 Key Decision 8 降级，不崩 nucleus
- **CSV 编码矩阵常驻内存**：~1000 条 × 1792 维 × 4 bytes ≈ 7MB，可忽略
- **评测 80/20 split 按 bucket_code 分层 + 固定 seed**：保证每个桶在 held-out 中都有
  代表，且 qwen/stella 跑的是同一份 held-out
- **技术评审中数据泄露的教训**：Stella 匹配库绝不包含 held-out 句子——eval 用
  `entries=` 只注入 80% 训练子集（Key Decision 5），靠机制保证而非人工自觉
- **标注集已扩到 981 条（2026-07-30，Key Decision 5 第二步）**：7 桶均衡
  137–143 条/桶，115 条新条目 fine_code 留空
- **981 条集 A/B 定评（2026-07-30，train 785 / held-out 196，seed=20260730，
  qwen 走服务器 ollama）**：qwen2.5:3b **77.0%**（151/196）p50 301ms / p90 342ms；
  stella **70.9%**（139/196）p50 40ms / p90 46ms。混淆模式互异：qwen 主错
  EVAL→NEG(x9)、DO→ASK(x7)；stella 主错 WOW→POS(x7)、NEG→POS(x6)——后者是
  垫话最伤的错向（坏消息答成积极）。结论：qwen 准 6pp，stella 快 7.5 倍且纯 CPU
- **扫阈定值 0.55（2026-07-30，同一 held-out）**：0.50 以下 coverage 100% 无过滤
  效果；0.55 为拐点（coverage 98% / precision 72.4%，accuracy 70.9% 无损）；再高
  precision 涨得慢、coverage 掉得快（0.65→81.1%，0.75→45.4%）。已写入
  reaction_classifier.yml `stella_threshold: 0.55`。注意 eval 匹配库仅 80% 训练集，
  生产全量库分数只高不低，实际覆盖率 ≥98%
- **恶性错向治理（2026-07-30，两手）**：stella 错分集中流向 POS（NEG→POS x6、
  WOW→POS x7），配上 POS 池高能量庆祝词（"好耶！"对"我失恋了"）是垫话唯一
  真打脸路径。(1) 文案保险：POS 池撤换"哇塞/好耶！/嘿！不错/哎哟不错"四条，
  换轻快不刺眼型——说对时略降爆发力，说错时不灾难；(2) 数据治本：CSV 补 30 条
  NEG/WOW 边界句（"完蛋了/糟了"类惊叹型倒霉事标 NEG、"居然/你猜"类标 WOW，
  fine_code 留空），扩至 1011 条。重跑（train 809 / held-out 202）：acc 70.8% 持平，
  NEG→POS 降至 x2、WOW→POS 降至 x3，错误流向反转为无害的 POS→WOW/NEG
  （好消息被回中性口癖，不出彩但不打脸）；扫阈复核 0.55 仍是拐点，阈值不动
- **实机验证（2026-07-30，981 条库 + 0.55）**：11 句全命中合理桶（含"好热呀"→POS
  vs"好热很难受"→NEG 的情绪分流），稳态 85~250ms、排队 0~1ms、零回退。
  warmup 34.3s（模型加载 24.9s 为启动风暴期 CPU 竞争、条目编码 9.4s 亚线性）。
  首句 1198ms 距 1.2s 硬超时仅 2ms——torch 单句懒初始化,已修:warmup 末尾加
  dummy 单句编码吃掉,分段日志增「首句预热」段
- **条目向量落盘缓存:暂不做(2026-07-30 实测后决策)**:981 条实机编码 9.4s
  (115 条 2.3s,亚线性),但 warmup 大头是模型加载 24.9s(启动风暴期 CPU 竞争),
  缓存只能省 ~9s 且引入「CSV 改了缓存没失效」一类新故障面。等模型加载侧
  优化(或低配设备实测编码恶化)再一并考虑
- **后续工作（不在本 feature）**：目标低配硬件（树莓派级 CPU）实测——单句编码
  延迟、torch/sentence-transformers aarch64 安装可行性、warmup 时长，不可行时
  退路是 ONNX 导出；统一 A/B 后端置信度接口、OOD 检测（评审后续项）