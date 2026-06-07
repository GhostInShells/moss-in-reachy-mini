---
title: Decouple Live Mode Ghost
status: draft
priority: P2
created: 2026-06-05
updated: 2026-06-07
depends:
- moss-upgrade
- dual-ghost-live-show
milestone:
description: >-
  直播架构去重：合并 douyin_chat+bilibili_chat 为 live_stream mode，提取 app main.py 公共逻辑，保持 mode/app/ghost 正交不耦合
---

# Decouple Live Mode Ghost

## Motivation

当前 douyin 和 bilibili 直播有 4 个 mode + 4 个 app，mode/app/ghost 三者耦合导致大量代码重复：

- `douyin_chat/MODE.md` 和 `bilibili_chat/MODE.md` 的 instruction 完全一样（全文复制），仅 app 引用不同
- `douyin_chat/providers.py` 和 `bilibili_chat/providers.py` 完全一样（5 个 provider 全文复制）
- 4 个 app 的 `main.py` 结构 ~90% 相同
- `ghost_a/providers.py` = `ghost_b/providers.py`，`channels.py` 也相同

目标：**两个 live + 一个 mode**，mode 定义场景、ghost 定义人格、app 提供能力，三者正交。

## Key Decisions

### 1. Mode 粒度：每个场景一个 mode

不合并所有场景为一个大 mode。单人直播互动和双人恋爱秀是不同的场景，各自一个 mode。

**Why:** mode 的 instruction 是场景行为层，不同场景叠加不同的行为准则，合并会导致 instruction 混乱。

### 2. DanmuFilter 策略保留在 App 层

不把 ADVISOR/CHAT 模式选择放到 mode 配置中。保留 `live/douyin` 和 `live/douyin_loveshow` 两个独立 app 变体。

**Why:** filter 策略属于 app 能力层，不属于场景定义。App 变体提供不同的能力组合，mode 通过 `apps` 白名单决定可用哪些。

### 3. 不 bringup 任何 live app，ghost 按需启动

`live_stream` mode 的 `bringup_apps` 不包含任何 live app。Ghost 启动后先进入互动状态，由用户或 ghost 自身决定打开哪个平台的哪个直播间，通过 CTML `<apps:start fullname="live/douyin" />` 按需启动。

```
启动 → ghost 活过来 → 用户"开抖音" → ghost 调 apps:start live/douyin → 直播事件流入
```

为减少频繁调试时的操作摩擦，增加 `MOSS_LIVE_DEFAULT` env 配置：设置了则 ghost 启动后自动打开对应平台，不设则手动。

**Why:** 避免 mode 绑定平台，让直播间选择成为运行时决策而非启动配置。env 兜底解决开发调试场景的便利性。

### 4. 提取 live_app_helper 而非合并 app

不合并 4 个 app 为一个，而是提取公共 boilerplate 到 `framework.apps.live.live_app_helper`。

**Why:** 保持每个 app 的独立身份（channel 名、config 类、filter 策略），同时消除 main.py 的重复代码。

### 5. ghost_a / ghost_b 共享 manifest 文件

`ghost_a/providers.py` 和 `ghost_b/providers.py` 完全相同（3 个 provider），`channels.py` 也相同（`new_default_shell_main_channel()`）。提取到共享路径或直接让两边引用同一文件。

**Why:** 同一场景的两个端共享基础设施，减少维护面。

## Implementation Plan

### Phase 1: 合并单人直播 mode → `live_stream`

- 新建 `modes/live_stream/`：MODE.md（共享 instruction）、channels.py、providers.py + stub 文件
- `apps: [live/*, body/*]`
- `bringup_apps: [body/reachy_mini]` — 不 bringup 任何 live app，ghost 按需启动
- 增加 `MOSS_LIVE_DEFAULT` env 支持：ghost 启动后自动 `apps:start` 对应平台
- 删除 `modes/douyin_chat/` 和 `modes/bilibili_chat/`

### Phase 2: 提取 live_app_helper.py

- `src/framework/apps/live/live_app_helper.py`：封装 8 步共用流程
- `LiveAppConfig` dataclass：channel_name, config_class, live_factory, idle_config, danmu_filter 等
- 4 个 `main.py` 改造为 ~15 行的配置 + `run_live_app()` 调用

### Phase 3: ghost_a / ghost_b 去重

- 修复 `ghost_a/MODE.md`：`live/douyin` → `live/douyin_loveshow`（与 nuclei 对齐）
- 提取 `ghost_a/providers.py` 和 `ghost_b/providers.py` 的公共定义
- 提取 `ghost_a/channels.py` 和 `ghost_b/channels.py` 的公共定义

### Phase 4: loveshow config 去重（P2，低优先）

- `douyin_loveshow.yml` 和 `bilibili_loveshow.yml` 的 `danmu_filter` 配置段完全相同、prompt 高度相似
- 提取共享段到公共文件或模板

## Verification

1. `moss modes list` — `live_stream` 出现，`douyin_chat`/`bilibili_chat` 消失
2. `moss --mode live_stream manifests explain` — app 白名单和 providers 正确
3. 不设 `MOSS_LIVE_DEFAULT` 启动 → ghost 就绪但无 live 连接；设置后启动 → 自动打开对应平台
4. `moss apps show live/douyin` — 4 个 app 确认可用
5. `grep -r "douyin_chat\|bilibili_chat" .moss_ws/` — 无残留引用
6. 改造后每个 main.py ≤ 30 行
7. ghost_a / ghost_b 无重复 providers.py / channels.py
