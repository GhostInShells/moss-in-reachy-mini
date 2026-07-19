---
created: 2026-07-18
depends: []
description: 跨平台桌面窗口呈现层原生 channel：show/hide/focus/layout 语义化窗口控制, 抽象基类 + macOS 首个实现,进程生死留给
  AppHub。
milestone: null
priority: P2
status: in-progress
status_note: 实现+接线+真链路测试完成;games/ai_eye+gomoku+sensors/vision 迁入并接 register_window
  上报;待实机端到端测试
title: Desktop UI Channel
updated: '2026-07-19'
---

# Desktop UI Channel

> Use `moss features set-status desktop-ui-channel <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

让 ghost 能像人一样"摆弄桌面"：移动、缩放、置顶、平滑拖拽任意 OS 窗口，
把注意力舞台（把某个 app spotlight 到中央、双 app 并排）交给 AI 编排。

原型来自 `~/projects/ghosts/mac_ui/main.py`（Quartz 读窗口列表 + Accessibility API
写位置/尺寸 + smoothstep 平滑动画，已在豆包上验证）。本 feature 把它升级为
MOSS 原生 channel（非 app），跨平台抽象，macOS 先行。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

### 1. 形态：原生 channel，不是 MOSS app

照 `memory_chan` / `identity_chan` 模式，代码放 `src/framework/desktop/`，
在 `manifests/channels.py` 里 `main.import_channels(desktop_chan)`。
**否决 app 形态**：桌面控制是宿主机级基础能力，不需要独立进程与生命周期。

### 2. 呈现层语义：show/hide/focus/defocus/minimize/restore/layout/set_frame，没有 quit

desktop channel 只管 UI 呈现，进程生死归 AppHub（AppStoreChannel + circus）：

- MOSS app 是 circus 托管的，配 `respawn` 的 app 从 desktop 侧 kill 会被拉活，
  两条控制通路必然打架 → desktop 一律不做 terminate。
- `hide` 用 macOS 原生 hide（进程活着，UI 消失），quit 命令干脆不存在，
  "只管呈现"在命令表上字面成立，无需权限规则去圆。
- 极端场景（第三方 app 卡死要杀）走 terminal_channel `pkill`，不污染 desktop 语义。

完整命令表（全部纯呈现语义，不碰进程）：

| 命令 | 语义 |
|---|---|
| `show` | 带到前台（未运行则拉起，见决策 3） |
| `hide` | app 级隐身（UI 消失，进程活着，macOS NSRunningApplication.hide） |
| `focus` | 置顶激活 |
| `defocus` | 让出前台，窗口留在原处（激活上一个 app，macOS 无直接 blur API） |
| `minimize` / `restore` | 单窗口收进 Dock / 恢复（AX kAXMinimizedAttribute，≠ hide） |
| `layout` | 语义布局，移动+缩放（见决策 6） |
| `set_frame` | 像素级移动+缩放 |

### 3. 第三方 app 启动：show 隐式拉起，不是进程管理

`show(app)` 对已注册第三方 app：窗口存在 → 置顶；不存在 → 平台级"打开应用"
（macOS `open -a`，交给 Launch Services，进程爹是 launchd）→ wait_for_window → 置顶。
幂等、无托管责任，与 AppHub `start`（circus 托管/respawn/状态机）本质不同。
超时（~15s）返回错误文本给 ghost 自行决策，channel 不做重试。

### 4. 感知全开、控制收窄 —— 窗口宇宙三分法

桌面上所有窗口都被检测并逐条呈现给 ghost（完整态势感知：用户开了什么都看得见，
未注册窗口在清单里标注"未纳管"），但**可操作面 = 注册表里的原生 app +
Cache 上报的 MOSS app**。控制面声明式，ghost 能碰什么一目了然（不会把用户
正用的 IDE 挪走）；ghost 看到想控制但未注册的 app，可建议用户加注册表条目。

| 窗口类型 | 绑定依据 | 定位键 | 感知 | 控制 |
|---|---|---|---|---|
| MOSS GUI app | Cache 上报 pid（精确） | fullname | 逐条 | 全套操作，进程归 AppHub |
| 注册表原生 app | window_name 匹配 owner 名 | id | 逐条 | 全套操作 + show 隐式拉起 |
| 其他窗口 | 无 | 无 | 逐条（标注未纳管） | 不可操作 |

原生 app 注册表：`{id, window_name(本地化窗口名), bundle(启动名)}`（如 豆包/Doubao——
`open -a` 要 bundle 名，`kCGWindowOwnerName` 匹配要本地化名，运行时猜不到）。
名字匹配比 pid 粗糙但够用：原生 app 无多实例抢名问题；多窗口 app 取主窗口
（同 mac_ui 现行为）；匹配失败表现为 show 超时，错误文本返给 ghost，人改一行 YAML。
条目可带平台分节，不匹配当前平台的不出现在可用列表。
新增可控 app 的成本 = 一行 YAML，换明确授权边界，值。

### 5. MOSS GUI app 窗口绑定：Cache 主动上报，不从 circus 反查

`AppInfo`/`AppWatcher` 无 pid；circus 拿到的可能是 `uv run` 父进程 pid，
GUI 窗口挂在子进程上，反查不可靠 → **否决**。
方案：helper `framework.desktop.register_window(fullname)`，GUI app 建窗后调用，
把 `{fullname: {pid, window_title}}` 写 Matrix Cache；desktop channel 读 Cache，
在窗口清单里标注 fullname。desktop 与 AppHub 各自单向读对方事实，互不发命令。
ghost 编排即 CTML 跨 channel 并行：`apps.start('console/identity')` +
`desktop.layout('console/identity', 'right-half')`。

### 6. 语义布局优先，像素接口保留

LLM 对 `move_to(x=137, y=482)` 笨，对 `layout(app, "left-half")` 聪明。
布局枚举：left-half / right-half / top-left / top-right / bottom-left /
bottom-right / center / fullscreen / side-by-side(双 app)。
`set_frame(x,y,w,h)` 保留给精确场景。两者内部都走 smoothstep 平滑动画
（mac_ui 的 animate_window_frame，按真实流逝时间插值，直接搬）。

### 7. 屏幕/窗口状态走 context_messages 注入，不做查询命令

照 AppStoreChannel 注入 app 状态的做法，`get_context_messages()` 每轮 think
注入：屏幕分辨率（含多显示器）+ 全量窗口清单（MOSS app 窗口带 fullname 标注、
注册表 app 带 id、未纳管窗口标注不可操作）+ 可拉起的已注册第三方应用列表。
模型自然知道屏幕多大、豆包不在窗口里但可 show、哪些窗口只能看不能碰。

### 8. 跨平台：abc.ABC 抽象基类 + 平台实现

`DesktopUI(abc.ABC)`（用户偏好 ABC 不用 Protocol）。Provider 在 factory 里按
`sys.platform` 选实现。macOS 先行（Quartz + AX API，需辅助功能权限，启动时探测
并清晰报错）；Windows（os.startfile + pywin32）/ Linux（gio launch）后续平行实现，
channel 层零改动。

## Implementation Notes

- 目录(已落地):
  ```
  src/framework/desktop/
  ├── contract.py    # DesktopUI(abc.ABC) + new_desktop_ui factory + register_window helper
  ├── macos.py       # MacOSDesktopUI(吸收 mac_ui/main.py)
  ├── channel.py     # DesktopChannel + desktop_chan(PyChannel 空壳 + on_bootstrap,照 identity_chan)
  └── models.py      # WindowInfo / ScreenInfo / Layout 枚举 / RegisteredApp / DesktopAppsConfig
  ```
- 接线:挂 show_moshi mode(modes/show_moshi/channels.py import_channels +
  configs.py 注册 DesktopAppsConfig,conf_name=desktop_apps)。
- Cache 上报改用 KV 存 JSON dict + 分布式锁(非 hash map):Cache 契约没有
  枚举 hash 成员的方法,desktop 侧需要全量读。desktop 读时惰性剔除死 pid。
- macOS AX 写操作硬依赖「辅助功能」授权;用 AXIsProcessTrusted() 探测,
  bootstrap 时 log warning,context_messages 每轮报未授权文案(指路系统设置)。
- 窗口匹配用 `CGWindowListCopyWindowInfo` layer==0 过滤普通窗口(排除菜单栏/Dock)。
- mac_ui 原型验证过的坑:AX 调用本身慢,动画每帧按已流逝时间取进度而非固定步长,
  时长才准确。平台调用统一 asyncio.to_thread,不阻塞事件循环。
- 真链路测试(tests/desktop/,拉真计算器)揪出的新坑:
  - `NSWorkspace.runningApplications` 在无 NSRunLoop 的进程里是陈旧快照,
    launch 后查不到新进程 → running_pid 优先扫 CG 全量窗口列表,按 pid 取
    app 用 `NSRunningApplication.runningApplicationWithProcessIdentifier_`。
  - launch 后进程存在但 AX 窗口未建 → wait_for_window 先等进程再等 has_window。
  - CG 窗口列表对非当前 Space 的窗口报带 Space 偏移的坐标;AX 读写才是真坐标。
    on-screen 清单只反映用户当前 Space(感知语义上正确,断言时别依赖)。
- register_window 首批接入方:games/ai_eye、games/gomoku(自 MOSShell 迁入,
  main(matrix) 里上报;sensors/vision 一并迁入但 headless 无窗口不上报)。
  pygame 窗口 owner 名都是 "Python" 无碍——MOSS app 绑定判据是 pid,名字只是
  清单展示文本。注册表名字匹配不排除 moss pid(泛名注册条目才会撞,属配置
  错误,不为此加宽 running_pid 跨平台契约)。
- 待办:实机端到端测试(show_moshi 跑起来让 ghost 真编排桌面)。