---
title: Decouple Live Mode Ghost
status: completed
priority: P2
created: 2026-06-05
updated: 2026-06-09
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

### 3. live_switch app 作为直播间切换入口

不 bringup 任何 live app，改为 bringup 一个 `live/switch` app。该 app 提供一个 UI 页面：

- **输入字段**：`live_platform`（下拉选择 douyin / bilibili）、`live_id`（房间号 / live_id）
- **校验**：两个字段不能为空，提交前做基本校验
- **默认值**：填入我们自己的直播间号（douyin: 624070987053, bilibili: 22426305）
- **提交流程**：点击按钮 → 发送 input signal 给 ghost（包含 platform + room_id）→ ghost 调 `<apps:start fullname="live/<platform>" />` 启动对应 app，同时将 room_id 传递给 app

```
启动 → live_switch UI 自动拉起 → 用户选平台/填房间号 → 点按钮
      → signal → ghost → apps:start live/douyin → 直播事件流入
```

`live_stream` mode 的 `bringup_apps` 只包含 `[body/reachy_mini, live/switch]`。

**Why:** 避免 mode 绑定平台。直播间选择通过 UI 完成，不用命令行、不用对着 ghost 喊话。ghost 保持对 app 启动的控制权，room_id 可灵活指定。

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
- `bringup_apps: [body/reachy_mini, live/switch]` — 只 bringup 切换面板，不 bringup 具体 live app
- 删除 `modes/douyin_chat/` 和 `modes/bilibili_chat/`

### Phase 2: 新建 live_switch app

- `moss apps create live/switch` — 新建 app
- 实现 UI 页面：
  - `live_platform` 下拉框（douyin / bilibili）
  - `live_id` 输入框（默认值：douyin `624070987053`，bilibili `22426305`）
  - 不能为空校验
  - 提交按钮
- 按钮点击 → 构造 input signal 发送给 ghost：
  - signal 内容：`[live_switch] 用户请求打开 {platform} 直播间，live_id={live_id}`
  - ghost 收到后调 `<apps:start fullname="live/{platform}" />` 启动对应 app
- 注意：app 的 room_id/live_id 配置需支持动态传入（而非仅从 config YAML 读取），
  否则 ghost 启动 app 后 room_id 仍是旧配置。方案：app 启动时优先读 signal 传入的 room_id，
  回退到 config YAML

### Phase 3: 提取 live_app_helper.py

- `src/framework/apps/live/live_app_helper.py`：封装 8 步共用流程
- `LiveAppConfig` dataclass：channel_name, config_class, live_factory, idle_config, danmu_filter 等
- 4 个 `main.py` 改造为 ~15 行的配置 + `run_live_app()` 调用

### Phase 4: ghost_a / ghost_b 去重

- 修复 `ghost_a/MODE.md`：`live/douyin` → `live/douyin_loveshow`（与 nuclei 对齐）
- 提取 `ghost_a/providers.py` 和 `ghost_b/providers.py` 的公共定义
- 提取 `ghost_a/channels.py` 和 `ghost_b/channels.py` 的公共定义

### Phase 5: loveshow config 去重

- `douyin_loveshow.yml` 和 `bilibili_loveshow.yml` 的 `danmu_filter` 配置段完全相同、prompt 高度相似
- 提取共享段到公共文件或模板

## Verification

1. `moss modes list` — `live_stream` 出现，`douyin_chat`/`bilibili_chat` 消失
2. `moss --mode live_stream manifests explain` — app 白名单和 providers 正确
3. 启动后 ghost 通过两步 CTML 启动直播：`<apps.live_switch:start_live>` 写配置 → `<apps:start>` 启动 app
4. `moss apps show live/douyin` — 4 个 app 确认可用
5. `grep -r "douyin_chat\|bilibili_chat" .moss_ws/` — 无残留引用
6. 改造后每个 main.py ≤ 80 行（实际 41-78 行，bilibili 因多参数校验较长）
7. ghost_a / ghost_b 无重复 providers.py / channels.py
8. `moss-run-ghost echo --mode live_stream` — 模型输出 CTML，`apps.live_switch:start_live` 执行成功，interpreter settled: failed=0
9. `apps:start` 启动 live app（待 live API key 配置后实测）

## Implementation Notes

- **Phase 1–4 已完成（2026-06-08）**：
  - `douyin_chat` / `bilibili_chat` 合并为 `live_stream` mode
  - `live/switch` app：`start_live` 命令写入配置，模型通过 `apps:start` 在 host 进程启动 live app（`AppStore.is_running()` 在子进程返回 False，改为两步 CTML）
  - `live_app_helper.py` 抽取 4 个 live app 公共流程，各 main.py ~40 行
  - `ghost_b` 从 ghost_a import channels/providers
  - `live_stream` channels.py 从全局 main 继承，保留 apps channel / primitives / speech
- **现场测试通过（2026-06-08）**：`moss-run-ghost echo --mode live_stream` + API key 修复后模型正常输出，interpreter `compiled=6 done=12 failed=0`
- **Phase 5（loveshow config 去重）已完成（2026-06-09）**：`danmu_filter` 配置从两个 loveshow YAML 中移除，默认值由 `live_app_helper.py` 统一提供；`_load_danmu_config()` / `import yaml` 从两个 loveshow main.py 中移除
