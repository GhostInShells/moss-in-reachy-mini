---
title: Environment Channel 架构重写
status: implemented
created: 2026-07-23
implemented: 2026-07-23
depends: [FEATURE.md]
description: >-
  environment channel 内部架构重写：fact 数据模型、注册表结构、Message 输出拆分、
  startup 生命周期接线。不改 channel 的外部契约（仍走 context_messages，零框架改动）。
---

# Environment Channel 架构重写

## Context

[FEATURE.md](../FEATURE.md) 定稿了 environment channel 的六维边界（时间/空间/物理/身体/场景/社交）
和扩增计划（节日+节气+IP定位）。但这些扩增项在当前硬编码结构上直接堆函数会越来越难维护——
每次加 fact 改了 3 处（函数 + 列表 + 文档），空间维的 async HTTP init 也装不进纯同步的
`_ENV_FACTS` 列表模式。

决定在扩增实施之前先把 channel 内部结构重写，以承载 P1/P2 扩增。

## Current State（重写前）

```python
_ENV_FACTS = [_fact_time_of_day, _fact_date_semantic, _fact_uptime]

def _collect_environment_messages() -> list[Message]:
    parts = []
    for fn in _ENV_FACTS:
        result = fn(now)
        if result:
            parts.append(result)
    return [Message.new(tag="environment").with_content("。".join(parts) + "。")]
```

四个问题：

1. **无 fact 元数据**——裸函数列表，没有 name/dimension/priority
2. **全量拼成一个 Message**——所有 fact 揉进 `tag="environment"` 一个块，无法单条裁剪
3. **同步 only**——`context_messages` 是 sync，空间维 HTTP init 装不进来
4. **无法按 mode 裁剪**——整 channel 级别开关，不能选择性去 uptime

## Design

### 1. Fact 数据模型

每个环境事实建模为 `EnvFact` dataclass：

```python
@dataclass
class EnvFact:
    key: str                  # "time_of_day", "location"
    dimension: str            # "time" | "space"
    description: str          # 人类可读
    fetch: Callable[[datetime], str | None]  # 每帧调用，返回 None 静默跳过
```

4 字段就够，不做多态。理由：所有 fact 最终收敛到同一个 `(now) -> str | None` 签名。
空间维的 async HTTP 不通过 `fetch`——见下面 lifecycle 设计。

### 2. Lifecycle：startup + context_messages 分工

- **`startup()`**: 空间维 async HTTP fetch（`myip.ipip.net`），完成后缓存。channel 框架保证
  `on_startup()` 在第一帧到达前 blocking 完成（verified via ghoshshell source,
  `_start_and_close_ctx` → `on_startup()` → 完成后 `_started.set()`）。
- **`context_messages()`**（sync）: 所有 fact 每帧纯读缓存/纯计算，不碰网络。

空间维 fact 的内部形态：

```python
class _LocationFact:
    def __init__(self):
        self._cache: str | None = None

    async def init(self) -> None:    # startup 调用，HTTP GET + 解析 + 缓存
        ...

    def fetch(self, now) -> str | None:  # 每帧调用，返回缓存
        return self._cache
```

`_LocationFact.fetch` 塞进 `EnvFact.fetch`，接口统一。

### 3. 注册表：扁平列表，按维度分组

```python
_TIME_FACTS: list[EnvFact] = [
    EnvFact(key="time_of_day", dimension="time", ...),
    EnvFact(key="date_semantic", dimension="time", ...),
    EnvFact(key="uptime", dimension="time", ...),
]

_SPACE_FACTS: list[EnvFact] = [
    EnvFact(key="location", dimension="space", ...),
]

def _all_facts() -> list[EnvFact]:
    return _TIME_FACTS + _SPACE_FACTS
```

不用嵌套 dict（`dict[dimension, list[EnvFact]]`）。理由：scope 表六维中只有时间/空间 in scope，
其余四维明确不进，未来加维度的概率极低。加维度时新起一个列表 + 改一行 `_all_facts()` 即可。

节日/节气暂不留占位注释——实现时直接加一行 `EnvFact(...)` 到 `_TIME_FACTS`。

### 4. Message 输出：按 tag 聚合为 3 条

每条 fact 声明一个输出 `tag`，`context_messages()` 按 tag 聚合——同 tag 的 fact 内容以
换行合进同一个块。tag 固定 3 个：`time` / `location` / `uptime`：

```
Message(tag="time",      content="现在是下午3点多\n今天是7月23日周三，工作日")
Message(tag="uptime",    content="已运行约2小时")
Message(tag="location",  content="你在陕西省西安市")
```

时间维 4 条 fact（时段/日期/节日/节气）都汇进 `time` 一个块。理由（2026-08-06 修订）：
per-fact 拆 `env/{key}` 让模型每帧要多消化一串同名小 tag，噪音大于精细度收益；固定 3 tag
既保证每类稳态事实可见，又压低上下文开销。fact fetch 返回 None 时跳过该条。

### 5. uptime 上限

`_fetch_uptime` 超过 24 小时返回 None。理由：uptime 价值在"刚启动不久"让模型感知状态，
长期运行后 `"已运行约500小时"` 对对话无意义，是噪声。

## Decisions

| # | 决定 | 判据 |
|---|------|------|
| 1 | 不引入多态，4 字段 dataclass 统一 | 所有 fact 收敛到 `(now) -> str \| None`，空间维的差异在 startup 不在 fetch |
| 2 | tag 收口为 `time` / `location` / `uptime` 三个 | 2026-08-06 改：per-fact 拆 `env/{key}` 使一帧最多 6 个 tag，上下文噪音大于精细度收益；时间维 4 条 fact 合并进 `time` |
| 3 | 空间维 async init 走 `startup()` | 框架保证第一帧前 blocking 完成，不需要 lazy init |
| 4 | 注册表扁平列表 | 两维度加维概率极低，不给不发生的扩展加结构 |
| 5 | 节日/节气不占位 | 注册表加一行就够，注释占位 = 不必要噪音 |
| 6 | uptime >24h 静默 | 失去对话价值的稳态事实应自动退出 |
| 7 | mode 级选择性不做 | 结构已支持（独立列表），将来传 `exclude_keys` 即可，本轮不实现 |

## Non-Goals

- 不改 channel 外部契约（仍走 `context_messages`，零框架改动）
- 不改 `MOSS/manifests/channels.py` 中的挂载方式
- 不引入第三方依赖（`EnvFact` 标准库 dataclass）
