# Ground × Editor 集成认知（2026-07-16 探讨沉淀）

> 背景：MOSShell（`/Users/wangshiqi/projects/ghosts/MOSShell`）演化出了 Desktop/Ground
> 认知场体系；本 workstream 的 editor channel 与它在 pin 隐喻上收敛。本文沉淀两边
> 对照后的结论，供后续接入决策引用。

## Ground 是什么（对方上下文速览）

Ghost 文件系统认知桌面的核心抽象，一句话承诺："在 context 表面上钉住一组
(地址, 变更观察)，每帧重绘"。

- 契约：`src/ghoshell_moss/contracts/desktop.py`（550 行）
- 实现：`src/ghoshell_moss/core/desktop/`（8 文件 ~1260 行）
- 三层：`Grounds`（owner 级桌子，CTML 接触面）→ `Ground`（一个场，绑定目录 root，
  持 pin 集，渲染 instruction/context，load/sediment 生命周期）→ `Pin`（钉地址不钉
  快照：`path` / `path:80-140` / `**/*.py`，带 seen_mtime + seen_hash 对账）
- 关键决策：K17 表面不自动同步（changed-on-disk 标记 + 显式 `update` 承认）、
  K20 超预算只报账不自动淘汰（"桌子是模型的"）、执行域全部迁出——
  **Ground 只感知世界变化，不产生世界变化**
- 持久化：L0 文件 DESKTOP.md（frontmatter = GroundConvention / body = 自由治理正文 /
  `## desktop:pins` 段 moss 独占，sediment 只重写该段）

## 结论一：editor 不做 ChannelModule

倾向被否，理由：

1. **语义错位**。ChannelModule（`core/blueprint/states_channel.py`）定位是"永久能力
   模块，所有 module 同时激活、累积叠加，与 with_state 排他切换正交"。而 editor 的
   可用性是**状态相关的**（moshi 只在备课态要它）。channel 形态下"哪个 state 要就在
   哪个 state 里 `import_channels`"，排他切换天然管住生命周期。
2. ChannelModule 是 Protocol（结构子类型），与本项目"接口用 ABC 显式继承"的偏好相悖。
3. Module 化收益（命令融进宿主命名空间、蹭宿主 on_startup/on_close）不够付
   "失去可组合性"的代价——late-bind resolver（`set_root`）已解决生命周期需求。
4. Ground 自己的 K14 落点也是 **channel 粒度**（父 channel 持全部动词 + per-ground
   command-less virtual channel），不是 module 粒度。两边独立得出同构结论。

## 结论二：ground 与 editor 是同一 pin 集的读写两面

两边独立演化出同一个 pin 隐喻，但语义分工恰好互补：

- ground 的 pin = **认知注意力**（钉地址 + 变更对账），且契约明确写路径已迁出；
- editor 的 pin = **编辑授权**（可写边界）。

长期图景：同一个 pin 集的两面（"可编辑集 ⊆ 被钉集"），不是两套 pin。由此推出的
纪律：**editor 不再长感知功能**——`source_view` 清单注入是既有的 mini-ground，保留
但不加码（changed-on-disk 标记、内容注入等归认知面）。

可先行的搬运项（不等 desktop 落地）：

1. **K17 对账语义**：`read_file` 时记 seen_hash，`edit_file` 前对账，磁盘变了就报
   "文件已在磁盘上变更，请重新 read_file"——把 0 命中错误从"你抄错了"和"世界变了"
   两种根因里区分开。这是最实惠的一条。
2. **地址语法对齐**：新增能力按 ground 的 `path` / `path:80-140` / glob 语法走
   （pin_dir + exclude 本质是手写的弱化 glob），降低将来合并成本。

## 结论三：MOSShell 的 desktop 代码可以直接搬（代码层面）

依赖闭合性核查过：

- contracts 层只依赖 pydantic + typing_extensions + stdlib；core 层只依赖
  contracts/desktop + 互相 + stdlib + yaml。**零框架耦合**：无 IoC、无 Message、
  无 Channel、无 CTML runtime，无函数内 lazy import。
- `workspace_root` 只是 `DefaultGrounds.__init__` 的普通 Path 参数（缺省 cwd）。
- 本地 venv 的 ghoshell-moss 0.1.0b0 没有这两个模块（两个代码库已分叉），
  搬运无命名空间冲突。pydantic 2.13.4 + yaml 本地可用，Python 3.12 语法兼容。
- 搬运成本纯机械：拷 `contracts/desktop.py` + `core/desktop/` 两处，内部 import
  sed 成我们的包路径。那边 contracts+core 层单测（验收平面 1，无框架依赖）一起搬。

**但拿到的只是认知核心 + Python API**（`DefaultGrounds` 构造 → open → pin →
frame → update → `__aexit__` sediment，全套可 await，消费者是人/CLI）。
**K14 的 CTML channel 装配两边都没有代码**——模型接触面的那层壳要我们自己写
（估一两百行，`editor.py` 是现成范本：text_edit 之于 editor.py ≈ desktop core
之于待写的 desktop channel）。

壳里藏的真决策（那边 K14 注释悬而未决，我们写壳时拍板）：

- frame 是每帧 context_messages 常驻还是按需命令；
- 多 ground 是父 channel 统管还是每场一个 virtual channel；
- owner（Grounds）生命周期挂 mode 的哪个钩子。

装配层由我们写的红利：**editor 作为写面伴生可以在装配层直接实现**——同一个父
channel 里 desktop 动词管认知面、editor 动词管写面，pin 集引用同一个 Ground。
比等 MOSShell K14 落地再对齐更顺。

## 参考

- MOSShell 设计脉络：FEATURE.md `ghost-filesystem-desktop` + `.discuss/2026-07-{11,12,13}` 系列
- 本仓 editor 现状：`src/framework/channels/editor.py`（pin 模型）+
  `src/framework/channels/text_edit.py`（编辑机制）
