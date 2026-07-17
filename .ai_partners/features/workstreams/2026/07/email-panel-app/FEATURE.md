---
created: 2026-07-15
depends:
- reflex-home-layout
- reminder-panel-embed
description: 独立 email app(IMAP 收 + SMTP 发 + 收件箱面板页)+ HomeLayout email pane。 「App 自带面板」范式第二例:顺带把
  agenda 专属实现泛化为通用 kind="panel"。 发送走 AI 命令,新邮发低优 Signal,账号接入走扫码配置页。
milestone: null
priority: P2
status: in-progress
status_note: '实机全链路验证通过(扫码配邮箱→收件箱面板→open展示→send回复→filter_panel日期过滤→草稿update_texts原地编辑);另记 Known Issue: moss apps test standalone 崩 ResourceRegistry'
title: Email Panel App
updated: '2026-07-16'
---

# Email Panel App

> Use `moss features set-status email-panel-app <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

用户要在 HomeLayout 加邮件能力。邮件按开窗判据站得住:收件箱是「语音维持不住」
的持续状态(谁来了信、哪些没读),值得一扇窗;且邮件是世界状态(邮箱服务器产生,
不是 AI 编的),按 reflex-home-layout 盘点的方向走「App 自带面板」——数据和 UI
留在 owner 手里,reflex 只做 iframe 宿主,HomeLayout 继续向纯窗口管理器演化。

## Key Decisions

- **收件 = App 面板,发送 = AI 命令(2026-07-14 与用户对齐)**:面板只读展示
  收件箱;撰写/发送走 `email` channel 的 `send` 命令(最终形态无键鼠,
  撰写表单没有键盘可用;也贴用户去 chrome 偏好)。AI 查邮件走 channel 权威源
  (`list`/`read`),不读屏——与 agenda 同款的两条通路分离。
- **通用 IMAP/SMTP + 授权码,不做扫码"登录"(2026-07-15 调研拍板)**:
  用户目标邮箱 QQ/163/126/Gmail/飞书,全部支持 IMAP+授权码。邮箱大师式扫码
  登录是网易自家账号体系的私有能力,第三方复刻不了;OAuth 设备码流(屏幕出码
  手机扫)Google 明确不开放 Gmail scope,走不通。多账号支持
  (`accounts: list[EmailAccount]`),按 address 域名套 providers 预设。
- **扫码"配置"页替代扫码登录(2026-07-15 用户拍板,本期做)**:面板未配置时
  显示二维码,内容 = app 在 LAN 上的配置页 URL(`/setup?token=…`);手机扫码
  填地址+授权码,试连 IMAP 验证通过才写入 config。**约束已与用户确认:手机须
  与机器人同局域网**(二维码只是搬 URL,页面由 app 本机服务;商业 app 不受限
  是走了自家云端中转)。配置文件直填是兜底。token 为启动时随机串挡 LAN 盲访;
  凭据 LAN 明文 HTTP 提交 + yml 明文存储是家庭局域网场景的接受项。
- **泛化边界规则(2026-07-15,范式第二例落定)**:reminder FEATURE 留的
  「范式抽象等第二例出现再定」在此定:**只差数据就泛化,差行为才独立**。
  agenda/email 在 reflex 侧渲染零行为差异(iframe + 离线卡 + 探活),只差
  url/字形/尺寸(全是 PaneSpec 数据)→ agenda 专属实现泛化为通用
  `kind="panel"`(`_panel_body` / `tickPanel` / `.focus-panel`)。将来某面板
  需要交互、进 web seat 常驻层、或内容要对 AI 可见,才是独立实现的信号。
- **新邮件发低优 Signal(2026-07-15 用户拍板)**:IMAP 轮询发现新邮件 →
  `Priority.INFO`(0,基础值,不抢注意力)Signal + 面板 SSE 高亮。
  真实进度来自 runtime 侧(轮询),不是 AI 自报——继承 reflex-home-layout
  「持续状态卡」品类第一定律。
- **端口 20882**:20880 resource_server、20881 reminder 面板已占;
  host 绑 `0.0.0.0`(扫码配置页需 LAN 可达,reminder 只绑 127.0.0.1)。

## Implementation Notes

- **reflex 泛化零新机制**:agenda 专属实现全部改名(`_agenda_body`→`_panel_body`、
  `tickAgenda`→`tickPanel`、`.focus-agenda`→`.focus-panel`,orb.js VER 11→12)。
  焦点分发键从 focus 裸 id 改为查表:`focus_pane_kind` var(id → panes 注册表
  kind,查不到回退原值保 text/web 路径),`focus_panel_url` 同款查 url——
  PaneSpec 默认值即服务发现。字形按 pane.id 二级 match(agenda/email)。
- **Signal 消费链必须补齐感知核**:app 发的自定义 Signal 若无 Nucleus 登记,
  Mindflow 层**静默丢弃**(读 reminder_nucleus 时发现的坑)。落地 =
  `src/framework/mindflow/email_nucleus.py`(EmailSignal + EmailNucleus,
  min_priority=Priority.INFO)+ `manifests/nuclei.py` 登记 factory。
- **IMAP 轮询**:每账号独立 asyncio task,60s 间隔,`imaplib` 全部跑
  `asyncio.to_thread`(同 loop 还有面板 SSE 和 channel 命令)。UID 增量拉取,
  `BODY.PEEK[]` 不置已读,FLAGS 判 `\Seen` 得 unread。首拉取最近 50 封
  **不发 Signal**(initial 标志);`runtime/email_state.json` 持久化每账号
  last_uid,重启不把旧邮件当新邮件重报。
- **163/126 "Unsafe Login" 对策**:网易 IMAP 要求登录后先发 ID 命令,否则
  SELECT 报错。`imaplib` 不认识 ID,需 `Commands.setdefault("ID", ...)` 后
  `_simple_command` 硬发(`_send_imap_id`,对所有账号发,其他家无害)。
- **邮件 id 格式 `{uid}@{address}`**:跨账号唯一;`read` 命令按首个 `@`
  partition 拆回 uid 与账号。
- **panel.html**:骨架照抄 reminder(SSE 全量快照 resync + esc() 防注入——
  邮件主题/发件人/摘要是外部输入)。新邮件条目 fresh 脉冲用 seenIds 集合追踪,
  首帧 null 不脉冲;账号域名 chip 仅多账号时显示;时间今天显 HH:MM 否则
  M-D HH:MM。二维码 segno SVG data-URI,暗色(dark="#e8eaff", light=None)。
- **扫码配置页 `/setup`**:GET 出表单(极简暗色,自包含 HTML),POST 先
  `resolve_hosts` 套预设、再 to_thread 试连 IMAP 验证凭据,通过才写
  accounts config(去重追加)并当场起轮询 task——失败不污染配置。
- **账号持久化**:扫码提交验证通过即 `config_store.save` 落盘
  `configs/email_accounts.yml`(app 根下,`matrix.cell_workspace.configs()`
  约定路径,不手拼);重启 `get_or_create` 读回自动恢复
  轮询,不用重扫。同地址重复提交 = 按 address 去重后覆盖(可用来换授权码)。
- **测试**:email 纯函数单测 30 passed(providers/parse/snapshot/SSE 帧);
  reflex 83 passed(panel kind 断言 + email pane 注册 + ring 分布)。
  channel 闭包与 IMAP 轮询留给 `moss apps test utility/email` 实机验证。

### 实机验证后追加 (2026-07-16)

- **重启暖机**:`_poll_account` 入口检测 `last_uid>0 && inbox为空` 时，
  自动 `_fetch_new(acct, 0, 7)` 拉近 7 天邮件填回缓存，不发 Signal。
  解决 `last_uid` 持久化了但 inbox 丢失导致二次打开为空的问题。
- **默认近 7 天 + 按天过滤**:`_fetch_new` 新增 `since_days` 参数，
  IMAP 搜索用 `(SINCE "date")` 只拉近 N 天；首拉/暖机默认 7 天，
  增量轮询不设限。`list` 命令加 `since`/`before` 参数按本地日期过滤。
  `_local_date()` 纯函数做 ISO UTC→本地日期转换。
- **面板日期过滤 `filter_panel`**:设置 `panel_since`/`panel_before` 后
  `_snapshot()` 按本地日期过滤 SSE 推送的 inbox，面板实时更新。
  清空参数恢复全量。
- **`open` 命令**:按 id 或序号(n=1 即第一封)打开邮件，内部拉全文→
  拼 markdown→通过 `EmailSignal`(Priority.NOTICE)将 CTML 注入 echo
  感知通道，自动 `update_texts index=0` + `set_focus text:0` 展示到主视角。
  解决 echo"只念不推窗口"的问题。
- **`send` CDATA 正文**:`send` 的 body 参数改用 `chunks__` 流式接收，
  支持 CDATA 传多行正文（中文标点不再炸 CTML 解析器）。同时显式加
  `Date` header(`formatdate(localtime=True)`)。
- **`parse_message` 日期兜底**:`parsedate_to_datetime` 失败后
  先尝试 `datetime.fromisoformat`(ISO 8601)，最后才 `datetime.now()`。
  解决部分邮件 Date header 解析失败导致时间显示为当前时间的问题。
- **`update_texts` 命令**:`event_generator.py` 中 `list[str]` 类型
  新增 `update_{name}` 命令，CDATA 传参保留换行。echo 可
  `<apps.ui_reflex:update_texts index="0">新内容</apps.ui_reflex:update_texts>`
  原地更新文本窗，终结 home 布局"改草稿必弹新窗"的问题。
- **`context_messages` 行为规则**:每轮注入 open 用 n、send 用 CDATA、
  回复用 sender_addr、草稿 update_texts、日期先 filter_panel 等规则，
  减少 echo 误操作。

## Known Issues

- **`moss apps test` standalone 起不来(2026-07-15,环境级,非本 feature 引入)**:
  `Matrix.discover()` bootstrap 阶段抛
  `KeyError: no binding found for contract ResourceRegistry`,app 代码执行前
  即崩。已验收的 utility/reminder 同命令同样崩,两 app uv.lock 依赖版本一致
  (ghoshell-container 0.3.1)→ 框架/环境层面变化(疑似 ResourceRegistry
  bootstrapper 新增,standalone 无 host 时缺绑定)。ghost/host 正式拉起路径
  是否受影响待实机确认;若也崩则是框架侧要修的。
- **`detect_lan_ip()` 多网卡误取虚拟网卡 IP(2026-07-16)**:
  Clash Verge TUN 模式创建 `198.18.0.0/16` 虚拟网卡，UDP connect 8.8.8.8
  走该网卡 → 扫码配置 URL 指向不可达的虚拟 IP。绕过:手动查 `ifconfig` 取
  物理 LAN IP。根治:过滤 CGNAT/虚拟网段，优先 `192.168.0.0/16`。
- **echo 不会 100% 执行 CTML(2026-07-16,框架级)**:
  `open` 通过 Signal hint 注入 CTML 方案成功率约 70-80%，echo 偶尔口头念
  内容而不输出 CTML。email channel 无法跨进程直接调 reflex UI 命令，
  本质是 LLM agent 的不可靠性。

## Related

- Depends on: reminder-panel-embed(PaneSpec.url + iframe 面板 + 探活离线卡 +
  aiohttp 三件套模板)、reflex-home-layout(pane/焦点机制)
- Related: reminder-app(Signal 播报模式)、email-inbox-persist(重启暖机)、
  reflex-layout-md(`update_texts` 命令泛化)