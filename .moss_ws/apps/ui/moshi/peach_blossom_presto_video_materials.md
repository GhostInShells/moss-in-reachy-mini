# 桃花源记·急板 — 浮层视频素材清单（overlay videos）

> 为 `桃花源记急板` 课程（`.moss_ws/assets/moshi_courses/桃花源记急板/`）准备的**浮层视频**素材。
> 目标：屏幕不停歇、密度有起伏。浮层视频作为**半常驻动态锚点**——停留数拍，静态图在它周围切进切出。
> 设计要求（人类明确）：**动态强、有内容、不无聊**——每条强制有具体动作，不要"轻飘/慢摇"的催眠 loop。
>
> 版本 v1，2026-07-01。

---

## 一、通用技术规格（每条提示词不再重复）

| 项 | 规格 | 原因 |
|---|------|------|
| **格式** | WebM（VP9）**带 alpha 透明通道** | 浮层要浮在暗色舞台上。Chromium webview 原生支持 alpha webm。出不了 alpha 就退纯黑底 |
| **宽高比** | **默认 1:1 正方（作图 1080×1080）**；天然竖的可 **4:5 竖（1080×1350）** | 见下方尺寸推导 |
| **尺寸上限** | 别超过 **5:4 横**（约 1.25:1），否则被宽度卡住整张缩小变矮 | overlay-item CSS 限制 |
| **循环** | 8-15s **无缝循环**，首尾帧自然衔接 | 舞台常驻播放 |
| **音轨** | **无** | BGM 由独立音频通道控制 |
| **画风** | 暗底、主体**自发光**、宋人水墨/工笔基底、强明暗对比 | 与舞台暗空间光晕统一 |
| **动态** | **必须明显**——主体持续运动（划桨/湍流/抽枝/打旋/绽放），不是静止微动 | 人类要求，避免无聊 |

### 尺寸推导（为什么是 1:1 / 4:5）

浮层卡片 CSS：`max-width:35%; max-height:50%`，无 `object-fit`，按素材原始比例缩放塞进上限盒。

- 1080p 舞台上限盒 = 1920×0.35 × 1080×0.50 = **672 × 540 px（≈5:4）**。
- **1:1 正方**：单张渲染 540×540（居中醒目）；3 张 flex-wrap 铺成 2+1，填充好。放射/漩涡构图最稳。
- **4:5 竖**：用满 50% 高（540），宽约 432，一排能塞 3-4 张 → 屏幕更满。适合天然竖的主体。
- **9:16 极竖 ✗**：会渲染得又窄又小，别做。
- 作图按 2× 分辨率（1080 边）出，舞台会downscale，保证清晰。

---

## 二、缘溪行（serene）— 低密度、多留白，锚点为主

### OV1 · `ov_boat_rowing.webm` — 孤舟摇渡（半常驻锚点）｜**1:1，1080×1080**

**定位**：`append_overlay_videos locator="local-webm://workspace-assets/ov_boat_rowing.webm"`
**用途**：从"捕鱼为业"停留到"忽"，缘溪行的动态锚点，静图（渔人/山水地势）在它周围切换。
**动作核心**：渔人**持续摇橹**——橹叶入水、划开、提起，循环往复；每桨在暗水面荡开一圈圈向外扩散的涟漪，小舟随桨微微前冲。是"人在干活"，不是漂着。

| | Prompt |
|---|--------|
| **EN** | "Seamless looping video with alpha transparency, 12s, 1:1 square (1080×1080). A lone fisherman in a small wooden boat, actively sculling with a stern oar — the oar dips, sweeps through the water, and lifts in a continuous rhythmic cycle; each stroke sends concentric ripples spreading outward across the dark water, and the boat surges gently forward with every stroke. The figure is a small glowing silhouette, no facial detail. Song-dynasty ink-wash aesthetic, self-luminous subject on transparent background, warm gold rim-light on boat and oar, water as dark reflective surface with faint silver-blue glints. Strong, clearly visible motion — a person working, not drifting. No audio, loops seamlessly." |
| **ZH** | "带 alpha 透明的无缝循环视频，12秒，1:1 正方（1080×1080）。孤舟中一名渔人**持续摇橹**——橹叶入水、划开、提起，循环往复；每桨在暗水面荡开一圈圈向外扩散的涟漪，小舟随桨微微前冲。人物是发光小剪影，无面部细节。宋人水墨，主体自发光于透明底，舟与橹有暖金轮廓光，水面暗而反光、有极淡银蓝微光。动作明显——是人在干活，不是漂着。无音轨，无缝循环。" |

### OV2 · `ov_stream_rush.webm` — 溪流湍涌（可选，水的动态）｜**1:1 或 5:4，1080×1080**

**定位**：`append_overlay_videos locator="local-webm://workspace-assets/ov_stream_rush.webm"`
**用途**：缘溪行开场点缀，强调"溪是活的"。可选。
**动作核心**：湍急溪水**持续奔流**，绕暗礁激起漩涡水花，一片落瓣/枯叶被水流卷着**打旋冲向下游**——给水一个"跟着看"的焦点，不空洞。

| | Prompt |
|---|--------|
| **EN** | "Seamless looping video with alpha transparency, 10s, 1:1 square (1080×1080). A fast-flowing mountain stream rushing diagonally across frame, water swirling into eddies around dark submerged rocks, small whitecaps and splashes catching light. A single petal or dead leaf is caught in the current, spinning as it's carried swiftly downstream — a focal point for the eye. Dark ink-wash palette, water self-luminous with silver-blue and faint gold glints, transparent surroundings. Energetic, continuous, turbulent water motion — alive, not a calm pond. No audio, loops seamlessly." |
| **ZH** | "带 alpha 透明的无缝循环视频，10秒，1:1 正方（1080×1080）。湍急溪水斜向奔流，绕暗礁激起漩涡，小水花与浪尖反光。一片花瓣/枯叶被水流卷着**打旋冲向下游**，给眼睛一个焦点。暗水墨调，水自发光、银蓝与微金反光，四周透明。水流有力、持续、湍急——是活水不是静塘。无音轨，无缝循环。" |

---

## 三、桃花林（enchanted）— 高密度、堆到爆

### OV3 · `ov_branch_wind.webm` — 桃枝临风（半常驻锚点）｜**4:5 竖，1080×1350**

**定位**：`append_overlay_videos locator="local-webm://workspace-assets/ov_branch_wind.webm"`
**用途**：常驻整个桃林段，静图（全景/粉水/花枝特写）在它后面进出。竖构图适合枝条。
**动作核心**：一枝桃花被风**大幅抽动摇摆**——有力起伏，不是轻颤；花瓣**一片片被扯离枝头、旋着飞出画外**，接连不断。有"枝"有"离"。

| | Prompt |
|---|--------|
| **EN** | "Seamless looping video with alpha transparency, 12s, 4:5 portrait (1080×1350). A blossoming peach branch swaying vigorously in gusting wind — large, forceful sweeps, not a gentle tremble. As it whips, individual petals are torn loose from the branch and spiral off out of frame, one after another. Blossoms glow softly from within, pink-white luminescence on transparent background, Song-dynasty gongbi detail on the flowers, dark branch with warm rim-light. Clearly dynamic — strong wind, petals actively detaching and flying. No audio, loops seamlessly." |
| **ZH** | "带 alpha 透明的无缝循环视频，12秒，4:5 竖（1080×1350）。一枝盛开的桃花在阵风中**大幅抽动摇摆**——有力起伏，不是轻颤。摇摆间花瓣**一片片被扯离枝头、旋着飞出画外**，接连不断。花朵自内发光，粉白光晕于透明底，工笔花瓣细节，暗色枝干带暖轮廓光。动态明显——风很强，花瓣在主动脱落飞散。无音轨，无缝循环。" |

### OV4 · `ov_petals_swirl.webm` — 落英旋舞（爆发峰值）｜**1:1，1080×1080**

**定位**：`append_overlay_videos locator="local-webm://workspace-assets/ov_petals_swirl.webm"`
**用途**：接"落英缤纷"那一拍，把密度顶到最满。正方框住漩涡。
**动作核心**：一阵旋风把花瓣**卷成打旋的漩涡**——花瓣绝不直落，而是**成团螺旋打转、忽聚忽散、上下翻卷**，转动接光时闪现微光。目不暇接。

| | Prompt |
|---|--------|
| **EN** | "Seamless looping video with alpha transparency, 12s, 1:1 square (1080×1080). A swirling vortex of peach petals caught in a whirlwind — petals do NOT fall straight down; they spin in clustered spirals, gathering and scattering, tumbling up and down, catching light in glinting flashes as they rotate. Dense, dizzying, kaleidoscopic motion — the visual of 'petals in riotous profusion.' Pink-white self-luminous petals on transparent background, soft glow trails behind fast-moving petals. Energetic and mesmerizing, never static. No audio, loops seamlessly." |
| **ZH** | "带 alpha 透明的无缝循环视频，12秒，1:1 正方（1080×1080）。一阵旋风把桃花瓣卷成**打旋的漩涡**——花瓣绝不直落，而是**成团螺旋打转、忽聚忽散、上下翻卷**，转动接光时闪现微光。密集、眩目、万花筒般——正是'落英缤纷'的目不暇接。粉白自发光花瓣于透明底，快动花瓣拖一道柔光尾。有活力、催眠但绝不静止。无音轨，无缝循环。" |

### OV5 · `ov_bloom.webm` — 花苞绽放（可选，最抓眼）｜**1:1 或 4:5，1080×1080**

**定位**：`append_overlay_videos locator="local-webm://workspace-assets/ov_bloom.webm"`
**用途**：桃林段任意一拍插入的"wow"镜头——延时绽放。可选。
**动作核心**：几枚花苞**加速绽放**——花瓣层层舒展、翻开、盛放，然后循环。压缩的时间让变化极强，一眼抓人。

| | Prompt |
|---|--------|
| **EN** | "Seamless looping video with alpha transparency, 10s, 1:1 square (1080×1080). Time-lapse of several peach buds blooming in accelerated motion — petals unfurl layer by layer, opening and spreading into full blossom, then the loop resets. Compressed time makes the transformation dramatic and eye-catching. Self-luminous pink-white flowers on transparent background, Song-dynasty gongbi precision, warm inner glow intensifying as they open. Strong visible change throughout — the opposite of a static loop. No audio, seamless loop." |
| **ZH** | "带 alpha 透明的无缝循环视频，10秒，1:1 正方（1080×1080）。几枚桃花苞**加速绽放**的延时——花瓣层层舒展、翻开、盛放，然后循环重置。压缩的时间让变化极具戏剧性、一眼抓人。自发光粉白花朵于透明底，工笔精度，绽放时暖光渐强。全程有明显变化——与静止 loop 相反。无音轨，无缝循环。" |

---

## 四、优先级与接入

| 优先级 | 素材 | 卡在密度曲线的位置 |
|--------|------|------|
| ⭐ 必做 | `ov_boat_rowing`（1:1） | 缘溪行锚点 |
| ⭐ 必做 | `ov_branch_wind`（4:5） | 桃花林锚点 |
| ⭐ 必做 | `ov_petals_swirl`（1:1） | 落英缤纷峰值 |
| ○ 加分 | `ov_stream_rush`（1:1） | 缘溪行开场点缀 |
| ○ 加分 | `ov_bloom`（1:1/4:5） | 桃林段 wow 镜头 |

**接入方式**：素材放进 `.moss_ws/assets/videos/local-webm/`（文件名同上），沿用 `local-webm://workspace-assets/<name>.webm`。
出好后告知文件名，由模型把 `append_overlay_videos` 接进 `01-缘溪逢林.md`，并调每条锚点的停留拍数（浮层视频停留久、静图讲完就切）。

---

*若生成工具无法输出 alpha 透明 webm：改用纯黑底（主体自发光），叠在暗舞台上也可用，但与其他浮层卡片同屏时边缘会有黑框，优先争取 alpha。*
