---
created: 2026-07-14
depends: []
description: layout 的 AI 元信息与实现代码分家：每个 layout 一个文件夹 （layout.py + LAYOUT.md），MD 正文接替类
  docstring 成为 channel state description；frontmatter 承载元数据，渐进式披露三级(常驻目录/进入时正文/源码永不)。
milestone: null
priority: P2
status: completed
status_note: 07-16 三层披露去重(方案A):<states>填 summary 成唯一名录+当前指针,instruction 去名录,current-layout 去冗余头;test_layout_manifest 9 passed
  tests passed,随 reflex 主提交入库
title: Reflex LAYOUT.md
updated: '2026-07-16'
---

# Reflex LAYOUT.md

> Use `moss features set-status reflex-layout-md <status> -m "note"` to update state.
> 状态：实现完成（2026-07-14），待实机验证与提交。

## Motivation

AI 对每个 layout 的理解目前 100% 依赖类 docstring（源码整文件注入早已注释停用）。
docstring 双重身份（开发者文档 + 模型 prompt）导致：prompt 迭代要改 1483 行的
home.py（绝大部分是 CSS/JS 动效），触发 hot-reload / 重索引；prompt 内容是
行为关键的（见 reflex-home-layout 的 CTML 全路径 bad case），却没有独立的
diff 审查面。同时 config.yaml 用完整 Python 类路径注册 layout，
show_moshi 那份甚至靠注释行当注册表，不优雅。

## 探索还原指引（给下一个分身）

按此路径可在几分钟内还原本 feature 的全部上下文：

1. **AI 到底看到什么** —— 暴露链只有三个入口，全在 `.moss_ws/apps/ui/reflex/`：
   - `viewkit/runtime/event_generator.py:84`：`build()` 用
     `inspect.getdoc(layout_state_class)` 取类 docstring →
     `new_channel_state(description=layout_doc)`，这是唯一的语义描述入口；
   - 同文件 `build()`：按 `__annotations__` 扫字段类型自动生成命令
     （`stream_/append_/remove_/...`），每条命令 doc 是模板短句，**与代码永远同步**；
   - `moss_in_reflex/moss_in_reflex.py:309` `context_messages()`：
     layout 名 + LayoutSnapshot 快照 + 资源列表；:319 被注释掉的
     `inspect.getsource` 就是历史上的「源码全量注入」。
2. **layout 切换与多 state 机制**：每个 layout 是一个 ChannelState
   （`new_channel_state(name, description=docstring)`，states channel），
   `switch_layout()`（moss_in_reflex.py:372）走 `runtime.switch_state`；
   channel 级常驻钩子是 `chan.build.instruction`（:391）。
   非当前 layout 对模型几乎不可见——只有切错名字时报错列名字。
3. **config 现状**：`moss_in_reflex/config.yaml` + `config.{MOSS_MODE_NAME}.yaml`
   （`_load_config()`，moss_in_reflex.py:63），`layouts:` 列完整类路径；
   show_moshi 那份用注释行当注册表。
4. **姊妹 feature**：reflex-home-layout（多实例内容窗），其「docstring 即 prompt」
   决策是本 feature 的直接前因。
5. layout 文件规模：`wc -l viewkit/layouts/*.py` —— home 1483 行，最小的不到 150 行，
   17 个 layout；类名不统一（HomeLayout / CourtroomState / PeachBlossomState）。

## Key Decisions

- **LAYOUT.md 正文 = channel state description（2026-07-14 思路对齐）**：
  每个（需要的）layout 建文件夹 `viewkit/layouts/<name>/`，内含 `layout.py` +
  `LAYOUT.md`。MD 正文原样接替 docstring 注入模型上下文；类 docstring 缩回
  开发者向一句话。`build()` 加载顺序：模块旁存在 LAYOUT.md 则优先，否则回退
  docstring —— 17 个 layout 渐进迁移，小 layout 可永远停留在单文件 + docstring。
- **MD 只写语义，不枚举命令清单**：命令面由 event_generator 按注解自动生成、
  自动同步；MD 若抄一遍命令清单必然过期。MD 承载：注意力模型、使用时机、
  CTML 示例、禁忌。配一致性单测：MD 中出现的每个 `<apps.ui_reflex:cmd .../>`
  命令名必须存在于 `build()` 生成的命令集合（与 test_home_layout.py
  映射表一致性测试同风格，离线纯快）。
- **docstring 时代的教训固化进 MD 模板**：MD 顶部注明「此文件原样注入模型上下文；
  命令示例必须写完整 channel 路径 CTML；只给正确用法不写错误示例」。
- **渐进式披露：三层（2026-07-14 第二轮对齐）**：
  - 层级 0（常驻）：layout 目录，每个 layout 一行 `name (status): summary`，
    不管当前在哪个 layout 都可见 —— 模型因此知道有什么可切、各自干嘛、
    experimental 的别优先选。注入点用现成的 channel 级 instruction
    （`chan.build.instruction`，moss_in_reflex.py:391 与 `_frontend_url` 同路），
    instruction 跨 state 常驻，天然全景位。
  - 层级 1（进入时）：LAYOUT.md 正文 = state description，只在切进该
    layout 时展开完整使用说明。
  - 层级 2（永不）：layout.py 源码。
  背景事实：改造前非当前 layout 对模型几乎不可见，只有 switch_layout
  切错名字时才在报错里吐名字列表（moss_in_reflex.py:375）——层级 0
  是补缺失，不只是优化。与 App 体系心智一致（list_apps 清单 →
  启动后 channel 自述展开）。
- **frontmatter = 身份与装配元数据，一份数据、两个消费者、两种投影**：
  字段 `name`（短名，= 文件夹名）、`class`（layout.py 内入口类，
  **只给 loader 看，不进模型上下文** —— Python 类路径是实现细节，
  模型切 layout 用短名，给它类路径无决策价值还可能诱导模仿）、
  `summary`（一行简述，进层级 0 目录）、`status`（stable/experimental，
  进层级 0 目录）。loader 投影：name+class 做装配；模型投影：
  name+summary+status 渲染目录行。
- ~~**config 短名化后目录即真相**~~（**已否决**，2026-07-14 实现时用户拍板
  「还是用路径呗」）：config 保持完整类路径;层级 0 目录仍等于已装配集合
  （从 `LAYOUTS` 渲染），switch_layout 报错兜底问题同样被消掉。
- ~~**config 从类路径瘦身为短名选择**~~（**已否决**，同上）：短名注册表
  `resolve_layouts()`/`scan_layouts()` 实现后回滚。加载与披露解耦：
  LAYOUT.md 只管给模型看的元信息。

- **Open questions 拍板（2026-07-14 第四轮）**：
  - 可见性归属选 a：app 内 `config.{mode}.yaml` 中心化配置（实现时进一步
    拍板保持完整类路径,不做短名）。b（frontmatter 自声明 modes）审计难否决；
    c（上移 MODE.md）留作二期。
  - MD 读取时机：`build()` 启动时一次性读，与 docstring 行为等价，
    先简后繁；prompt 热更等有真实需求再做。
  - 层级 0 目录 summary：先中文（现有 docstring 全中文、实机 deepseek）。

## Open Questions

（第四轮已全部拍板，见 Key Decisions 末条。）

## TODO

- [x] **home.py 拆分（目录化的试点，2026-07-14 第三轮对齐）**：
  1483 行中 JS 动画 ~580 行（:561-1142）+ CSS ~340 行（:1143-1483），
  资产占 920 行，Python 逻辑仅 ~560 行。拆为：

  ```
  viewkit/layouts/home/
  ├── __init__.py       # 重导出 HomeLayout，兼容旧类路径
  ├── LAYOUT.md         # AI 元信息
  ├── layout.py         # HomeLayout + OrbMoodMixin + hooks（~220 行）
  ├── panes.py          # PaneSpec/ChipView/AuxItem/DEFAULT_PANES/映射表/SVG 字形
  ├── components.py     # _topbar/_orbit/_glass_window/各 body/_aux_card（~220 行）
  ├── orb.js            # 心核动画，纯 JS 文件
  └── home.css          # 样式，纯 CSS 文件
  ```

  JS/CSS 拆成真文件：编辑器高亮/lint 可用、diff 干净、摆脱 Python
  字符串转义；import 时 `Path(__file__).parent / "orb.js"` 读入喂
  `_HelmetSync`，运行时行为零变化。JS 版本化单例纪律
  （改 JS 必须递增 `__mossHomeOrbVer`）随文件搬迁，写进 orb.js 头注释。
- [x] LAYOUT.md 加载：event_generator `build()` 优先 MD、回退 docstring
- [x] 层级 0 目录：instruction 注入 `name (status): summary` 清单
- [x] ~~config 短名化 + LAYOUT.md 扫描注册表~~（**实现后被用户否决回滚**，见 Notes）
- [x] 一致性单测：frontmatter class 可 import、name=文件夹名、
  MD 正文 CTML 命令名 ∈ 生成命令集
- [x] 删除 moss_in_reflex.py:319 源码注入残骸

## Implementation Notes

- 文件夹化后 `__init__.py` 重导出，config 里旧类路径不需要跟着改。
- 顺手删掉 moss_in_reflex.py:319 注释掉的源码注入残骸，MD 正式接替其角色。
- **落地形态（2026-07-14 实现完成）**：
  - 新模块 `viewkit/runtime/manifest.py`：`parse_layout_md()`（yaml frontmatter +
    正文,HTML 注释剥除不进上下文）、`manifest_for()`、`layout_description()`
    （层级1）、`catalog_line()`（层级0 行）。
  - `event_generator.build()` 改一行：`layout_doc = layout_description(layout_state_class)`。
  - `moss_in_reflex.py`：新增 `_instruction()`（`_frontend_url()` + 层级0 目录），
    `chan.build.instruction(_instruction)`；`context_messages()` 删掉源码注入
    残骸后 current-layout 消息简化为一行。
  - 测试 `tests/test_layout_manifest.py`（8 个,离线纯快）;全量 `tests/` 32 passed。
- **config 短名化被否决（2026-07-14）**：`resolve_layouts()`/`scan_layouts()`
  实现后用户拍板「还是用路径呗」——config 保持完整 Python 类路径,已回滚。
  加载(config 类路径)与披露(LAYOUT.md)就此解耦:LAYOUT.md 只负责给模型看的
  元信息,不承担装配配置;frontmatter `class` 字段的作用降为归属互验。
- **层级1 注入点实测修正（2026-07-14 实机验证）**：channel state `description`
  在框架侧只经 `prompts.py` `states_message()` 渲染为单行（`\n` 压成 `;`），
  MD 正文放 description 到不了模型眼前。实际生效路径是 `context_messages()`：
  current-layout 消息里按 `_LAYOUT.name` 查 `layout_description(l)` 拼进正文。
  description 仍保留 MD 正文（states 单行摘要用），但层级1 的完整披露靠
  context_messages。
  （**2026-07-16 修正**：state description 已从"MD 正文"改为"纯 summary"，
  见下方"三层披露去重"条——`<states>` 单行现渲染 summary 而非正文压行。）
- **归属互验防误认领**：单文件 layout（media.py 等）的 module 目录是
  `layouts/` 本身,若那里出现别人的 LAYOUT.md 不能被它认领——
  `manifest_for()` 要求 frontmatter `class` == 类名,不匹配即回退 docstring。
- **own_commands() 返回命令名字符串列表**（不是 PyCommand 对象），
  一致性测试直接 `set(state.own_commands())`。
- 并行会话曾在 event_generator.py 加过 `_validate_append_*` hook 又回滚,
  本 feature 改动不含它。
- **layouts/CLAUDE.md 开发规范（2026-07-14 收尾追加）**：目录+LAYOUT.md
  定为唯一规范,单文件 layout 全部视为历史待迁移;顺手迁移纪律——
  改到哪个 layout 先目录化补 LAYOUT.md 再做手头改动,不允许在旧形态堆代码。
  含最小契约骨架、字段类型→命令面对照表、MD 写作纪律、资产拆文件、
  LayoutMixin 联动协议。
- **LayoutMixin 重构（2026-07-14 第五轮,用户质疑 hook 协议「太脏」引发）**：
  - 病根诊断:旧 `_on_content_event` 鸭子 hook 的 dict 申报契约——快照是
    写时增量追踪(update_field),hook 偷改的字段快照看不见,只能逼 hook
    申报 `{字段:新值}`,忘了就静默漂移且无机制可查。
  - 方案演化:A(快照改投影)→B(reducer 收编为可覆写方法)→ 用户点破
    「17 个 layout 本来就都继承 NameMixin」——把 apply_event 加进现成
    mixin 零仪式全员生效,B 的最大反对理由(动 17 个文件挂新基类)消失。
  - 落地:`NameMixin` 改名 **`LayoutMixin`**(留旧名别名兜底),三个协议位:
    `name()`(抽象)、`apply_event(event)`(通用 reducer,原
    moss_in_reflex._apply_event_to_state 100 行收编,layout 覆写做联动)、
    `on_poll()`(周期钩子转正,原 `_on_poll` 鸭子协议,默认 no-op)。
  - `LayoutSnapshot` 删 update_field 增量路径,改 `refresh_from(substate)`
    全量投影——**一致性由构造保证,不靠纪律**;联动随便改 self 无需申报。
  - moss_listener 事件路径缩为两行:`substate.apply_event(event)` +
    `refresh_from(substate)`,两处 getattr 鸭子调用点全删。
  - home 联动改写:`apply_event` 覆写(super 后调 `_sync_focus`),
    冒头/钳制/timer/folder 首扫逻辑原样保留。
  - 运行时坑位验证:Reflex 会把 mixin 方法包成 EventHandler 类属性,
    但 moss_listener 拿到的是 substate **实例**,实例级调用正常走方法
    解析,冒烟通过。
  - 否决记录:方案 C(联动走派生事件入队)——派生事件与队列既有事件抢序、
    可能连锁、future/ack 语义复杂化;联动本该与触发事件同事务原子完成。
  - 测试:新增 `tests/test_layout_mixin.py`(7 个,直接测通用 reducer);
    test_home_layout 的 hook 测试改测 `_sync_focus`/`on_poll`;全量 73 passed。
- **三层披露去重(2026-07-16,用户实机看 prompt 发现三块重合)**:
  - 病灶:上下文里 `<instruction>`(层级0 目录)、框架强制输出的 `<states>`
    块、`<current-layout>`(层级1)三处内容高度重合——`<instruction>` 列
    `name (status): summary` 名录,`<states>` 又裸列一遍 layout 名 +
    `Current state: home`,`<current-layout>` 开头再来一句
    `当前layout为name: home`。当前 layout 是 home 时几乎全是复读。
    根因:框架 `<states>` 块(`ctml/v1_0/prompts.py`,遍历
    `meta.states` 渲染 `- {name}: {desc}` + `Current state`)删不掉、
    是契约,但原设计把 state description 当层级1 正文塞(见上条实测修正
    的历史),后又一度置空,`<states>` 沦为空壳噪声还和 instruction 名录撞车。
  - 方案 A(语义分工,让三块各占一件事,不互抄):
    - `<states>` 成为**唯一的带简介 layout 名录 + 当前指针**——state
      description 填**纯 summary**(不是层级1 正文、也不带 name/status
      前缀,因 `<states>` 每行已单列 name)。新增
      `manifest.layout_summary()` 供此路;`build()` 加 `description`
      参数,`moss_in_reflex.py` 调用点 `build(..., description=layout_summary(l))`。
    - `<instruction>` 去掉 layout 名录,只留前端 URL + "用 switch_layout
      切换,可选见 `<states>`"(名录权威唯一归 `<states>`);import 由
      `catalog_line` 换 `layout_summary`,`catalog_line` 函数保留(测试仍在)。
    - `<current-layout>` 去掉 `当前layout为name: {name}` 冗余头(当前是
      谁看 `<states>` 的 `Current state` 即可),只留 LAYOUT.md 正文。
  - 结果:名录+当前指针 → `<states>` 独占;当前详解 → `<current-layout>`
    独占;instruction 只讲 URL 与怎么切,零重复。空 desc 时的 `- home:`
    现渲染为 `- home: 心核+轨道+毛玻璃多实例主舞台,通用内容展示首选`。
  - 测试:`test_layout_manifest.py` 新增 `test_layout_summary_is_bare_summary`
    (断言纯 summary、被 `catalog_line` 包含、不带 `home (` 前缀),9 passed。

## Related

- Depends on: (none)
- Related features: reflex-home-layout（docstring 即 prompt 的前因 bad case）