# Lynn Memory + Ground 兼容架构

## 目标

在不整体升级 Reachy Mini 所依赖 MOSShell wheel 的前提下，引入 MOSShell main
的核心记忆边界：

- Memento 保存发生过什么；
- Ground 表示当前应放在认知前景中的内容；
- Curator/MemoryIntent 决定哪些证据可以提升；
- 一个 `memory` Channel 为模型提供统一入口；
- Moshi 课程状态使用独立 Project Ground。

## 运行链路

```text
LynnGhost.articulate
  -> LynnMemory.remember
     -> Memento v2 Line.record(moment)
     -> detect_memory_intent
        -> 明确信号：semantic commit
           -> LynnGround.promote(Memento-Ref)
        -> 普通回合：达到阈值后 mechanical commit
     -> reflector 异步追加 note
        -> reflected candidate 进入 inbox

下一轮模型请求
  -> memory Channel context hook
     -> Ground chain + bounded frame
  -> LynnMemory.model_history
     -> 最近完整 Moment + 较早 commit 摘要

模型主动查证
  -> memory.recall(query)
     -> Ground 当前结论 + Memento 命中
  -> memory.evidence(commit)
     -> 冻结原文
```

## 数据布局

```text
.moss_ws/runtime/
  memento-v2/{owner}/...
  grounds/lynn/{owner}/
    GROUND.md
    identity/biography.md
    memory/preferences.md
    memory/relationships.md
    memory/commitments.md
    memory/corrections.md
    memory/inbox/pending.md
    memory/index.jsonl
    state/current.md

课程目录/
  COURSE.md
  GROUND.md
  .moshi-current.md
  chapters/...
```

`memory/index.jsonl` 是 Ground 条目的机器可读索引；分类 Markdown 是原子重绘的
可读投影。Memento 才是原始证据层。

## 不变量

1. Memento 先写，Ground 后写。
2. Ground 失败只记录观测错误，不回滚 Memento，不让完成回合失败。
3. 每个正式 Ground 条目必须带稳定 `Memento-Ref`。
4. 被打断或失败的帧不得提升成用户确认事实。
5. reflection 只能产生候选，默认进入 inbox，不能冒充用户原话。
6. owner 目录隔离；Lynn 个人 Ground 与 Moshi 课程 Ground 分域。
7. 旧 Storage Memory 不在 manifest 中装配，也不读取或迁移旧数据。
8. 七类文件是可替换投影，不是 Ground 协议或数据本体。

## 当前固定策略

| 策略 | 当前原因 | 长期替代 |
|---|---|---|
| 七类 Markdown | 稳定、可读、易回归 | 多轴索引 + 动态视图 |
| 全部分类默认 pin | 防止重点再次不可见 | 按任务检索和动态 pin |
| 每类 1800 字符 | 提示词安全边界 | 相关性与证据强度分配预算 |
| 中文触发词/正则 | 单次明确记忆立即生效 | 通用、证据约束的 curation |
| 来源 allowlist、4000 字符上限 | 控制兼容层风险 | 主线 Memory assembly |

这些固定点都必须保留中文 `TODO(bitter-lesson)`，避免后续维护者误认为它们是
经过验证的长期本体。

## 回合 MOSShell 主线

满足以下条件后删除 Reachy 兼容层：

1. Reachy 依赖的 MOSShell 版本公开兼容的 Memento v2、GroundSet 和 channel
   生命周期；
2. Ghost memory/ground assembly 能承接 Lynn owner 与会话生命周期；
3. Project Ground 能承接 Moshi 课程目录和当前焦点；
4. 回合测试确认 owner/line 名称、Moment id、commit id、entry id 和
   Memento-Ref 均保持可查；
5. `memory` Channel 的 recall/evidence 行为有正式替代。

届时可以删除：

- `framework.apps.memory.upstream_compat`；
- `LynnGroundProvider` 与 Reachy 专用 context hook；
- Reachy 专用 `MemoryIntent` 规则；
- Moshi 的临时 Project Ground 生命周期粘合代码；
- 已孤立的旧 Storage Memory。

不应删除或静默改写已有 Memento 证据、Ground 条目引用和课程作者编写的
`GROUND.md`。
