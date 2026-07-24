---
title: Home Layout 渲染性能优化
status: in-progress
priority: P1
created: 2026-07-24
updated: 2026-07-24
depends: []
milestone:
description: >-
  Home layout 在 MacBook Air 上严重卡顿。根因是 QtWebEngine 的 Canvas 2D GPU 加速效率远低于原生 Chrome，
  叠加 Chromium 的 backdrop-filter 高开销和多层 will-change 合成层。优化分两路：QtWebEngine 配置 + JS/CSS 渲染降级。
---

# Home Layout 渲染性能优化

## Revival Guide

> 第一次接手这个 feature 先看这里。

**现象**：Home layout（orb canvas 动画 + 毛玻璃窗口 + 轨道图标）在 MacBook Air 上非常卡，开发者的 MacBook Pro 正常。Air 同事需要自己动手优化。

**根因不是渲染内容的绝对复杂度**——M 系列芯片在 Safari/Chrome 里跑这个毫无压力。根因是**渲染引擎不同**：页面跑在 PySide6 的 QWebEngineView（Chromium 内核）里，不是 Safari。两个关键差异：

1. **QtWebEngine 的 Canvas 2D GPU 加速路径效率远低于原生 Chrome**。代码里已有佐证：`orb.js:768-770` 记录了 QtWebEngine 6.11 的 GPU canvas 2D 光栅化 bug（SkSurface 初始化失败），迫使 ECharts 切到 SVG renderer。主 orb canvas 虽然能渲染（不是彻底坏掉），但 GPU 路径的效率成疑。
2. **Chromium 的 `backdrop-filter: blur()` 比 Safari 的 Metal 路径重得多**。Safari 有硬件优化的 blur，Chromium 需要 GPU framebuffer readback。当前 CSS 有 4 层同时 blur（26px + 12px + 14px + 8px），在 Chromium 上叠加后帧率对折。

**代码位置**：

| 关注点 | 路径 |
|--------|------|
| orb canvas 动画 | `.moss_ws/apps/ui/reflex/viewkit/layouts/home/orb.js` |
| 样式（backdrop-filter/will-change/动画） | `.moss_ws/apps/ui/reflex/viewkit/layouts/home/home.css` |
| HomeLayout 组件 | `.moss_ws/apps/ui/reflex/viewkit/layouts/home/layout.py` |
| MOSHI 壳窗口（QWebEngineView 创建处） | `.moss_ws/apps/ui/moshi/src/window.py` |
| MOSHI 入口 | `.moss_ws/apps/ui/moshi/main.py` |

**优化策略**：不改变视觉效果的设计意图，只在 QtWebEngine/Chromium 的已知弱项上做降级。两条线可以并行推进。

## Motivation

MacBook Air 同事运行 MOSHI 时 home layout 严重卡顿，影响日常使用。开发者 MBP 上无此问题，说明瓶颈不在绝对算力而在渲染路径。需要在没有 Air 实机的情况下，基于代码分析和 QtWebEngine 已知问题做针对性优化。

## Key Decisions

### 决策 1：先改 QtWebEngine 配置，再动 JS/CSS

**Why**：QtWebEngine 当前完全使用默认配置（`window.py` 只设了 `PlaybackRequiresUserGesture`）。加 Chromium GPU flags 改动最小（2 个文件、~5 行）、风险最低。如果改善明显，JS/CSS 降级可以更温和；如果没改善，说明瓶颈确实在渲染内容复杂度。

**Chromium flags（`main.py` 中 `QApplication` 创建前设）**：

```python
os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
    "--enable-gpu-rasterization "
    "--enable-accelerated-2d-canvas "
    "--enable-zero-copy "
    "--use-angle=metal"
)
```

- `--enable-gpu-rasterization`：GPU 光栅化
- `--enable-accelerated-2d-canvas`：强制 Canvas 2D GPU 加速（应对可能的软渲染回退）
- `--enable-zero-copy`：减少 GPU↔CPU 纹理拷贝
- `--use-angle=metal`：macOS 上强制 Metal 后端（而非 OpenGL）

**QWebEngineSettings（`window.py` 中 `StageContainer.__init__`）**：

```python
settings = self.webview.settings()
settings.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)
```

### 决策 2：Canvas DPR 从 2 降到 1

**Why**：orb canvas 是全屏模糊光效（光晕、渐变、粒子），没有锐利边缘或文字。DPR=1 物理像素降到 1/4，GPU/CPU 负载直接砍到 1/4，肉眼几乎无差别。这是 JS 侧收益最大的一刀。

**改法**：`orb.js:246` 的 `Math.min(window.devicePixelRatio || 1, 2)` → `Math.min(window.devicePixelRatio || 1, 1)`。

### 决策 3：降低 backdrop-filter blur 值，chip-disc 去 blur

**Why**：Chromium 的 backdrop-filter 大 blur 半径开销非线性增长。`.glass-win` 的 26px → 10px，`.focus-win` 的 12px → 6px。`.chip-disc`（62px 小圆盘）的 14px blur 在视觉上跟稍深的纯色半透明背景无差，直接去掉换 background 加深。

| 元素 | 现状 | 改为 | 理由 |
|---|---|---|---|
| `.glass-win` | `blur(26px) saturate(1.25)` | `blur(10px) saturate(1.2)` | 大 blur 非线性开销 |
| `.focus-win` | `blur(12px) saturate(1.2)` | `blur(6px) saturate(1.1)` | 焦点窗更透，6px 够用 |
| `.chip-disc` | `blur(14px)` | 去掉，`background` 加深 | 62px 小盘 blur 无视觉收益 |

### 决策 4：修复 layoutAux 的 layout thrashing

**Why**：`orb.js` 的 `layoutAux()` 每帧对每个辅点卡做 `kid.offsetWidth`（读，强制同步 layout）→ 计算 → `kid.style.transform`（写，使 layout 失效）→ 下一个 kid 又读。有几个辅点卡就 thrash 几次。辅点卡尺寸帧间几乎不变，可以缓存。

**改法**：循环前批量读取所有卡片尺寸，缓存到 resize 事件才刷新；循环内只写 transform。

### 决策 5：去掉不必要的 will-change

**Why**：每个 `will-change` 创建一个独立 GPU 合成层，消耗共享显存。Air 的显存是共享系统内存的。

| 元素 | 改动 | 理由 |
|---|---|---|
| `.aux-slot` | 去掉 `will-change: transform` | 辅点卡不持续动画，只在内容变化时重新定位一次 |
| `.orbit-chip` | 去掉 `will-change: filter` | filter 是后侧失焦 blur，极偶尔用，不值得常驻合成层 |

### 决策 6：canvas 几何步数降级（保守）

**Why**：环步数 96→48，球体形变步数 90→60。在 ~500px 半径下相邻段弧长 <2px，视觉无差，但每帧少算 ~100 个 sin/cos + 100+ 次 lineTo。如果前几项改善已经足够，这项可以不做。

### 决策 7：不做的事

- **不降帧率**：rAF 60fps 本身不是问题，问题是每帧工作量。降到 30fps 球体运动会肉眼抖。
- **不删 `globalCompositeOperation='lighter'`**：辉光质感核心，去掉后球体变死色块，视觉降级太大。
- **不动 Reflex 状态同步**：状态量小（几个 string + list），websocket 不会是瓶颈。
- **不改动画帧率相关逻辑**：watchdog、版本守卫、自愈启动都是已经有 bug 血泪教训的正确设计。

## Implementation Notes

### orb.js 版本纪律

`orb.js` 内的 IIFE 有版本号守卫（`VER` 常量）。任何修改必须递增 VER，否则旧循环继续运行、新代码永不接管。当前 VER=29。

### QtWebEngine 已知陷阱

1. **QStackedWidget 后台预热**：MOSHI 壳在 QStackedWidget 里预热 webview，页面以 `document.hidden=true` 加载，rAF 被挂起。这是 orb.js 里 watchdog + visibility change/pageshow/focus 多重踢脚的根本原因。加 Chromium flags 后要验证启动流程不受影响。
2. **GPU Canvas 2D 损坏**：QtWebEngine 6.11 的特定版本存在 SkSurface 初始化失败。当前 PySide6 依赖是 `>=6.7.0`，具体版本取决于 lock 文件。如果降级后 canvas 渲染异常（画面不更新），回滚 DPR 改动。

### 验证方法

因为没有 Air 实机，优化效果需要在 Air 上验证：

1. 开 QtWebEngine DevTools（如果 MOSHI 支持远程调试）看 Performance 面板的 frame 耗时
2. 或者肉眼对比优化前后的流畅度（orb 呼吸是否顺滑、窗口弹出动画是否掉帧）
3. 如果 QtWebEngine 配置改动后改善明显，JS/CSS 改动可以更温和（只做 DPR + backdrop-filter）
