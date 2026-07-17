---
created: 2026-07-17
depends: []
description: 生图等待期在 home 挂一张悬浮进度卡(app 自带页 iframe),成图仍回 home 图片窗。
milestone: null
priority: P2
status: completed
status_note: bad case 2 修复:大图 base64 进 websocket 增量致渲染延迟,images 改 ImageLocator URL
  模式,143 tests passed;遗留 resource server 慢出图未修
title: Genkits 生图任务进度嵌入 Home
updated: '2026-07-17'
---

# Genkits 生图任务进度嵌入 Home

> Use `moss features set-status genkits-image-home-embed <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

`apps/genkits/image` 的 `generate` 是非阻塞命令:Ghost 发起后立刻拿回控制权,但成图
Signal 要 20~60s 后才到。这段空隙里 home layout 上什么都没有,用户空等。

要在等待期给出「任务进行中」的可见反馈,且不打断 moshi 正在展示/讲述的主线内容。
成图之后,图片仍走 home 的 `append_images` 成为一等公民图片窗(进注意力模型),
进度卡只负责等待期。此模式为后续视频生成(分钟级等待,进度信息更厚)铺路。

## Key Decisions

### 进度展示 = app 自带网页页,home 用 iframe 内嵌,不在 home 造新内容类型
- App 自己起 HTTP 服务提供进度页,进度由页面内部(SSE/轮询)自更新,**零 Ghost 往返**。
- **否掉**:在 home 加 `GenCard` 一类新内容字段由 Ghost `update` 推进度。理由:每来一种
  新内容类型就要改 home、耦合方向反了;且占位→成图靠 Ghost 二次命令,中间隔调度延迟。
- 先例已存在:agenda/email 就是「app 自带页 iframe 进 home」范式(`kind="panel"` 的
  PaneSpec + iframe + orb.js 探活离线降级卡),genimg 是第三个 panel,复用整套设施。

### 进度卡是悬浮级(tier=float),不是舞台级/并列级
- 生图是对话副任务,进度卡要角落常驻、不抢焦点、不占舞台、全景态也浮着。
- **否掉** stage(独占大窗,会霸屏,视频场景分钟级更不可接受)和 tile(会抢焦点上台平铺)。
- float 的显隐走 `_float_panes` 收敛函数(见 Implementation Notes),不另起渲染分支。

### app URL 集中到配置文件 `home/app_endpoints.yaml`,对模型不可见
- 文件是纯 `id → url` 映射,agenda/email/genimg 三个端口都搬进去,以后加 app 加一行。
- PaneSpec 的 label/kind/ring/tier 等 UI 属性仍留在 panes.py 代码里;只有 `url` 启动时
  从 yaml 按 id 查填。查不到 → 空 url → 走离线降级卡兜底。
- URL/端口/配置文件对 Ghost 完全不注入。模型命令只用短名(= app id),短名 = app 的
  channel 名(genkits/image → genimg 约定),模型天然知道,无需维护词表。
- **否掉** 放进 `moss_in_reflex/config.yaml`:那是装配层配置(管 layout 加载),URL 映射
  是 home 私有资产,边界不同,混放会让 home 内部细节泄漏到 app 层。
- 端口两处维护(app 的 APP.md 标注 + app_endpoints.yaml),不一致时离线卡兜底不崩。

### float panel 显隐用新字段 `float_panels: list[str]`(按机制命名,不绑生图语义)
- 值 = 激活中的 float panel id。字段即命令面,自动得 `append_float_panels` / `remove_float_panels`。
- Ghost 链路:发起生图 `append_float_panels t="genimg"` 挂卡 → 完成/取消 `remove_float_panels t="genimg"` 收卡。
- **否掉** 复用 timer 的值驱动模式:timer 内容就是字段值(秒数/标签),panel 内容在 iframe 里,
  字段只存引用(id),两者触发源不同。timer 保持独立特判,不迁进 float_panels。

## Implementation Notes

悬浮层框架是**通用**的,已存在(不是 timer 私有):`_float_panes()` 收敛成 `list[AuxItem]`
→ `float_panes` rx.var → `focus_area` 遍历铺浮卡(占稳槽位 0)→ `has_aux` 计入呼吸空间。
当前 `_float_panes` 函数体写死只查 `self.timer`,这是唯一要扩的填充逻辑。

改动清单——home 侧(均在 `apps/ui/reflex/viewkit/layouts/home/`):

1. **app_endpoints.yaml**(新建)— `id: url` 映射:agenda/email/genimg。
2. **panes.py** — DEFAULT_PANES 里 panel 类 pane 的 `url` 改为启动时从 yaml 查填
   (`AppEndpoints` pydantic 模型,不裸 dict);新增 genimg PaneSpec
   (kind=panel, ring=1, tier=float)与 GLYPH_GENIMG 字形。
3. **layout.py** — HomeLayout 加 `float_panels: list[str] = []` 字段;
   `_float_panes` 保留 timer 特判分支,追加一段遍历 `float_panels`、按 id 查 PaneSpec
   生成 panel 浮卡 AuxItem(带 url);`_SCENE_DEPS` 补 "float_panels"。
4. **components.py** — `_aux_card` 的 `rx.match(item.kind)` **补 `panel` 分支**
   (iframe + 离线降级卡,复用 `_panel_body`/`_panel_offline_card` 那套)。这是唯一
   不能纯复用的点:agenda/email 的 panel 渲染在主路 `_stage_cell`,float panel 渲染在
   `_aux_card`,后者当前无 panel 分支,会掉进兜底 `rx.text("·")`。
5. **orb.js** — `tickPanel` 从单元素 querySelector 改为多实例(舞台 panel 与浮卡
   panel 可同场),按 url 分别节流探活;`home.css` 补 `.aux-panel` 定高。
6. **LAYOUT.md** — 补 float_panels 的语义说明(何时挂/收进度卡)。

改动清单——app 侧(初版清单漏项,补记):

7. **src/framework/apps/panel_server.py**(新建)— `PanelServer` 公共设施,封装
   「app 自带面板」范式全套样板:静态页(逐请求读)、/health(CORS 探活)、
   /events(SSE 快照轮询比对推送)、bind 失败降级不杀 channel。这是仓里第四份
   同款样板(reminder/email/console-identity 手抄三份在先),genimg 起直接复用;
   存量三个 app 的迁移不在本 feature 范围。
8. **apps/genkits/image/main.py** — 用 PanelServer 起进度页(127.0.0.1:20883),
   snapshot 从 `ImageGenerator.get_state()` 取任务态。
9. **apps/genkits/image/image_generator.py** — `GenerationResult` 加
   `created_at`/`finished_at` 时间戳(进度页显示耗时);状态写入收敛为
   `_begin`/`_finish` 两个 helper。
10. **apps/genkits/image/panel.html**(新建)— 去 chrome 深底进度页:任务列表
    (pending 呼吸点 + 耗时本地走字 / completed / failed),SSE 自更新。
11. **apps/genkits/image/APP.md** — 标注面板端口 20883 与 app_endpoints.yaml 对齐纪律。

对照参考:agenda/email 走 focus → `_stage_ids` → `_stage_cell` → `_panel_body`(iframe),
tier=tile;genimg 走 `_float_panes` → `_aux_card` panel 分支(iframe),tier=float。

## 实机 Bad Case 与 Prompt 修补(2026-07-17)

实机验证机制链路通(命令合法、面板服务存活、卡能挂),但用户说「打开文生图的页面」
时 ghost 先去搜 hailuoai,后虽挂上卡却自称「genimg 没有独立网页界面」。根因是披露缺口:

- LAYOUT.md 只写了「generate 等待期挂进度卡」一种时机,用户主动要看面板时模型无据可依;
- channel/APP.md 描述全英文,「文生图」这个中文词对不上任何已知实体。

修补(12):LAYOUT.md float_panels 条目放宽语义——明确 genimg = 文生图任务面板
(任务列表/进度/耗时),用户想看进度/历史时也可随时挂、看完即收;
genkits_image 的 channel description、context 能力描述、APP.md description
均补「文生图」中文词。边界决定:面板挂法只在 home LAYOUT.md 披露,app 侧不提
「home 可以挂我」,保持耦合单向(home 知道 app,app 不知道 home),与 agenda/email 一致。

## 实机 Bad Case 2:成图 append_images 后图片"渲染不出来"(2026-07-17)

现象:`<apps.ui_reflex:append_images locator="pil-image://..."/>` 命令成功、ghost 快照
可见,但浏览器端图片迟迟不出——实为**延迟极高**,不是报错。

根因:home 的 `images: list[Image.Image]` 存 PIL 对象,Reflex 序列化器把整张图
base64 进**每次** websocket 状态增量。旧素材是 16KB jpg 无感;genkits 产出的
2048×2048 PNG 单张 5~7MB,三张图 ≈17MB/增量,链路直接拖垮。

修法:图片路径对齐 video 的 locator 模式——state 只存资源 URL,浏览器自行向
resource server 拉取并缓存,像素数据彻底不进 websocket:

- `viewkit/events.py` 新增 `ImageLocator(str)` 标记类型;
- `event_generator.py` 新增 `generate_image_list_command`(locator 仍走 registry
  校验但不加载像素);旧 `Image.Image` 分支保留,约 12 个存量 layout 还在用;
- `home/layout.py` 字段改 `images: list[ImageLocator]`;
- `layout_snapshot.py` 摘要按 scheme 分标签(`pil-image://` → `<Image/>`,
  其余 → `<Video/>`),`_video_ref` 并入通用 `_locator_ref`。

模型命令接口不变。测试 143 passed(新增 ImageLocator 快照用例)。

遗留(未修,独立问题):resource server 出一张 5.2MB PNG 需 3.7s,疑似 PIL
重编码而非流式读文件——首次加载仍慢,后续可单开 feature 处理。