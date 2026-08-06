---
created: 2026-08-06
depends: []
description: AppStoreChannel 默认把每个 app 的 proxy 放 get_virtual_children()，整个 app 子树每帧
  全量渲染进 MOSS_DYNAMIC（接口+实时状态，~38K 字符/帧）。本 workstream 把 proxy 移到 get_children()（sustain，首次
  refresh 冻结）并清除整棵子树的 meta.virtual，使 app 接口 进 MOSS_STATIC 只缓存一次；live 状态仍走 MOSS_DYNAMIC。根因是
  duplex 层 proxy.py:552 硬编码 meta.virtual=True，纯 tree 结构改动无法翻转渲染，必须叠加 own_metas 清 virtual。
milestone: null
priority: P2
status: in-progress
status_note: 'T5 混合演进完成: get_virtual_children() 返回首帧之后新安装的 app(默认 ZenohProxyChannel,
  走 dynamic), 首批 static 冻结不变; 9 契约测试全绿。首帧定义=首个三条件全真的真实 refresh; 静态集=启动时已安装 app 全集(list_apps
  扫安装目录, 与是否 running 无关), 虚拟集=首帧后新安装。待真实 run dogfood 目视分栏 + init_app 热插拔路径。'
title: Static App Store — app 子通道整棵子树从 virtual 挪到 sustain
updated: '2026-08-06'
---

# Static App Store

> Use `moss features set-status static-app-store <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

`AppStoreChannel`（`ghoshell_moss/channels/app_store_channel.py`）默认把每个已发现 app 的
proxy 放在 `get_virtual_children()`（virtual 子通道）。virtual 子通道每帧全量渲染进
MOSS_DYNAMIC —— 既含完整接口（description/instruction/sustain commands），又含实时运行
状态（states/context/dynamic commands），且永不进 MOSS_STATIC 缓存。app 数量上来后
MOSS_DYNAMIC 被撑到 ~38K 字符/帧，每帧重渲染、占满上下文。

目标：**app 接口稳定进 MOSS_STATIC 只缓存一次，live 状态仍每帧走 MOSS_DYNAMIC。**
拍板范围：**整个 app 子树 static**（不只一层 proxy，含子 channel 的子 channel）。

**最终形态是混合（T5 演进）**：首批 app（首个真实 refresh 时安装目录里已发现的全部 app）
进 sustain/static；此后**新安装**的 app 仍走 virtual/dynamic，保留热插拔。static 化没有
完全放弃 app store 的动态设计意图，只是把「静态缓存」限定在启动时已安装的预置 app 上
（当前项目场景：预置 app 集 + 运行期很少新装）。若未来要在运行期频繁装/卸 app，动态分支
天然兜住；只需注意静态集不随 stop 卸载（见「代价」）。

## Design Index

- 实现：`src/framework/channels/static_app_store.py`（含 3 个类）
- 挂载：`.moss_ws/src/MOSS/manifests/channels.py`（`StaticAppStoreChannel(name='apps')`）
- 测试：`tests/framework_channels/test_static_app_store.py`（9 用例）
- 上游相关：`ghoshell_moss/core/duplex/proxy.py`（根因，不可改）、
  `ghoshell_moss/core/runtime/tree.py`（sustain 注册时机/门控）、
  `ghoshell_moss/core/ctml/v1_0/prompts.py`（static/dynamic 分水岭）

## Key Decisions

### K1. 首批 app 进 get_children()（sustain/static）冻结；后安装的 app 走 get_virtual_children()（dynamic）

sustain 子通道只在 tree 首次真实 refresh 注册（`refresh_count == 1`，tree.py），之后冻结。
所以 `StaticAppStoreChannelState.get_children()` 首次调用必须为**所有已发现 app 全量预建
proxy**，随后返回同一份缓存（`_static_children_built` 标记），保证后续 refresh 按 channel id
稳定复用。

`get_virtual_children()` **不再恒空**：每帧重新枚举 `list_apps()`，只返回**不在静态集里的
新 app** proxy（默认 `matrix.channel_proxy()` → ZenohProxyChannel，virtual 保持 True →
dynamic）。tree 对 virtual children 每帧重新处理（tree.py:281-289），不受 sustain 冻结约束，
因此新安装的 app 下一帧即进上下文 —— 热插拔保留。

**「首帧」的准确定义**：首个 `_refresh` 真正执行的那次（tree.py:182 `is_running() &&
is_connected() && is_available()` 三条件全真时才 `refresh_count += 1` 并进
`_refresh_structure`；之前全部提前 return，**不消耗 refresh_count**）。首帧时刻
`get_children()` 全量预建 `list_apps()` 返回值 —— 而 `list_apps()` 扫的是**安装目录**
（host/app_store.py `found_apps`，只附 state，不看是否 running）。所以：

- 静态集 = **启动时已安装的 app 全集**（与是否已 start 无关，预置但后启动的 app 也是 static）
- 虚拟集 = **首帧之后新安装**的 app（新目录落进 apps 目录 / init_app 才出现）

### K2. 整个 app 子树 static —— 清 meta.virtual 是充分条件（K1 的补完）

K1 单独不够：只把 proxy 挪到 sustain children，interface/description **仍在 dynamic**。
根因：duplex 层 `DuplexChannelContext._handle_update_channel_meta`
（proxy.py:551-552）把**所有**远端 proxy 的 meta 一律标 `virtual=True`，注释直言
"the proxy's channels are all virtual and proxy" —— 这与 tree 层把 proxy 挂在哪无关，
会覆盖任何结构改动。而 static/dynamic 渲染的分水岭就是 `meta.virtual`
（prompts.py `make_static_block` 对 virtual 返回 []）。

**拍板：`StaticDuplexChannelRuntime(DuplexChannelRuntime)` 覆盖 `own_metas()`，把整棵
app 子树的每个 meta 路径 `virtual=False`。** `own_metas()` 是 meta tree 的读路径
（`get_own_metas`，tree.py），返回 `self._ctx.provider_meta_map.copy()` —— 覆盖它等于在
源头清掉 duplex 硬编码的 virtual，比逐条 patch meta 干净。

### K3. 拒绝 monkey-patch 与实例级 duck-patch，用干净 OO 子类

- **先否决**：在 `.moss_ws/src/MOSS/_patches.py` 给 `DuplexChannelRuntime.own_metas`
  打全局补丁（`_static_meta` 标记 + 判断清除 virtual）。太脏，污染所有 duplex channel。
- **再否决**：实例级 `proxy.materialize = wrapper` / `runtime.own_metas = closure`
  鸭子打孔。同样脏，且不可追踪。
- **拍板**：三层干净子类，全部落在 `static_app_store.py` 模块内：
  - `StaticDuplexChannelRuntime(DuplexChannelRuntime)` —— 清 virtual（K2）
  - `StaticAppProxyChannel(ZenohProxyChannel)` —— materialize 产出 Static runtime
  - `StaticAppStoreChannelState(AppStoreChannelState)` —— sustain children（K1）
  - `StaticAppStoreChannel(AppStoreChannel)` —— materialize 建 State

### K4. 复刻 DuplexChannelProxy.materialize（~8 行），因为 duplex 无 runtime 类钩子

duplex 层没有「自定义 runtime 类」的注入点，`DuplexChannelProxy.materialize` 内直接
`runtime = DuplexChannelRuntime(channel=self, provider_chan_path="", ctx=self._ctx)`。
因此 `StaticAppProxyChannel.materialize` 原样复刻 base 逻辑，仅把 runtime 换成
`StaticDuplexChannelRuntime`。复刻而非子类化 base 再覆写：base 没有可覆写的钩子，覆写
整个方法最直接。

## Implementation Notes

### 根因链（接手的下个 incarnation 直接吃）

1. **proxy.py:552 硬编码 `meta.virtual=True` 是唯一根因**。之前所有的结构侧尝试
   （挪 sustain children）都失效，因为 duplex 层无条件把远端 proxy meta 标 virtual，
   且渲染只看 `meta.virtual` 与命令 `cmd_meta.dynamic`。**只要 meta 还 virtual，接口就
   进 dynamic，与挂在哪个 children 无关。**
2. **static/dynamic 是两轴**：node 级 `meta.virtual` + 命令级 `cmd_meta.dynamic`
   （`available=` 回调或 `dynamic=True` 的命令才标 True）。这也解释了「为什么有些进了
   static 有些进了 dynamic」—— 同一 app 的静态接口进 static，带回调的 live 命令
   （states/context 等）仍按 dynamic 进 MOSS_DYNAMIC。

### 约束（来自 tree.py 与 prompts.py）

3. **sustain 只在 refresh_count == 1 注册** → 首次 `get_children()` 必须全量预建并冻结，
   之后每次 refresh 返回同一份缓存。
4. **首次真实 refresh 必然发生在 matrix running 之后**（tree.py `is_available()` 门控 =
   `matrix.is_running()`，未 running 时 tree 直接跳过刷新）。因此预建 proxy 时不会命中
   `matrix._check_running()` 的「未运行」检查 —— 用 `StaticAppProxyChannel` 直接构造
   （`address + session_scope + name + description`）而不是走 `matrix.channel_proxy()` 是安全的。
5. **代价（T5 后收窄）**：sustain 冻结只影响**首批静态 app** —— 其接口不随 stop 从
   MOSS_STATIC 卸载（冻结即固定），且不参与热插拔。后安装的 app 走 virtual/dynamic，
   热插拔不受影响（每帧重新枚举，代价是新装 app 以 dynamic 进上下文）。
6. **`.moss_ws/src/MOSS/_patches.py` 未动** —— 本 workstream 不新增任何全局补丁。
7. **虚拟分支的 proxy 用默认 `matrix.channel_proxy()`（ZenohProxyChannel）**，不要用
   `StaticAppProxyChannel` —— 后安装的 app 需要 virtual 保持 True 才进 dynamic；静态子类
   会清掉它（虽然 tree 对 virtual children 也会强标 True，但语义上不该混）。
8. **`get_virtual_children()` 开头调 `self.get_children()`** 确保静态集先建立 —— tree 首帧
   先调 `sub_channels()` 再调 `virtual_sub_channels()`，但测试/其它路径可能反序，防御一下。

### 实现形态（代码骨架）

```python
class StaticDuplexChannelRuntime(DuplexChannelRuntime):
    def own_metas(self):
        metas = super().own_metas()
        return {path: meta.model_copy(update={'virtual': False})
                for path, meta in metas.items()}

class StaticAppProxyChannel(ZenohProxyChannel):
    def materialize(self, container):          # 复刻 DuplexChannelProxy.materialize
        ...  # 建 DuplexChannelContext + StaticDuplexChannelRuntime，不再用 base runtime

class StaticAppStoreChannelState(AppStoreChannelState):
    def get_children(self):                     # 首次全量预建 + 冻结
        with self._app_channels_lock:
            if not self._static_children_built:
                self._build_all_app_channels(); self._static_children_built = True
            return self._static_children
    def get_virtual_children(self):             # 只暴露"首帧之后新安装"的 app
        self.get_children()                     # 防御: 保证静态集先建立
        result = {}
        for app in self._app_store.list_apps():
            proxy_name = self.make_app_proxy_name(app.fullname)
            if proxy_name in self._static_children:
                continue                        # 首批已静态化, 不进 virtual
            if app.fullname in self._app_channels:
                result[proxy_name] = self._app_channels[app.fullname]
                continue
            result[proxy_name] = self._matrix.channel_proxy(
                address=app.address, name=proxy_name, description=app.description,
            )
        return result
```

### 测试

`tests/framework_channels/test_static_app_store.py`（9 用例）钉死契约：
- 首次 `get_children()` 全量预建所有 app（dict 以 proxy_name 为键，含
  `tools_websearch` 这类下划线名）；后续调用返回同一缓存对象（冻结）
- 首批 app 不泄漏进 `get_virtual_children()`
- **新安装的 app 进 `get_virtual_children()`、不进静态集**，且 proxy 是默认
  ZenohProxyChannel（非 StaticAppProxyChannel）→ 走 dynamic
- 新安装 app 的 virtual proxy 跨 refresh 缓存、id 稳定
- proxy 携带 app identity（`_address`/`_session_scope`/name/description）
- `_app_channels` 以 fullname 为键 → channel id 跨 refresh 稳定
- `StaticDuplexChannelRuntime.own_metas()` 在 `""` 与子路径上都清 virtual（用
  `__new__` + fake ctx 绕过构造依赖）

验证：`tests/framework_channels/` + `tests/ghosts/` 139 passed（1 个预存在的
`test_lynn_memento.py::test_default_backend_is_cognitive` 失败与本 workstream 无关，
源于 lynn.py 进行中的改动）；`static_app_store` 9 用例全绿。

## Task Breakdown

| # | 任务 | 依赖 | 验证 |
|---|---|---|---|
| T1 ✓ | `src/framework/channels/static_app_store.py` 三个子类（K1-K4） | — | 模块可导入；`StaticAppProxyChannel.materialize` 产出 Static runtime |
| T2 ✓ | `manifests/channels.py` 换 `StaticAppStoreChannel(name='apps')`（唯一 import） | T1 | manifests 模块 import 干净 |
| T3 ✓ | 契约测试（冻结/预建/virtual 空/identity/id 稳定/own_metas 清 virtual） | T1 | `pytest tests/framework_channels/test_static_app_store.py` 全绿 |
| T4 ✓ | 回归 + 集成验证 | T2,T3 | 139 passed（1 预存失败无关）；`sub_channels()` 为 StaticAppProxyChannel、`virtual_sub_channels()` 空 |
| T5 ✓ | **混合演进**：`get_virtual_children()` 返回「首帧之后新安装」的 app（默认 ZenohProxyChannel，走 dynamic），首批 static 冻结不变；补 3 个混合契约测试（late app 进 virtual / static 不泄漏 / virtual proxy id 稳定） | T1,T3 | `static_app_store` 9 用例全绿；新安装 app 模拟后 `get_virtual_children()` 出现、`get_children()` 不变 |

### 已知未决 / 待 dogfood

- **风险：运行期 start/stop 静态 app 会击穿一次上下文缓存（已记录，暂接受）。**
  机制：静态 app 的接口块在 MOSS_STATIC 里随运行状态变化 —— running 时是完整接口，
  stopped 时退化为 "not available" 空 stub（tree.py:160-162 对不可用节点返回
  `new_empty("not available")`，而静态缓存用 `channel_metas(available_only=False)` 含
  不可用节点）。`refresh_metas` 会把 `_moss_static_cache` 置 None（ctml_shell.py:455-456），
  start/stop 事件后第一轮重渲染 → 该轮上下文缓存前缀作废、命中率下降。
  **但这是临时的**：只有生命周期事件后**第一轮**不命中，下一轮重缓存后恢复命中。
  且当前项目场景 app 开机启动后常驻、运行期很少 start/stop → 实际影响有限。若将来
  app 频繁启停/崩溃重启成为常态，这就是回退默认 `AppStoreChannel`（接口回 dynamic，
  彻底无静态前缀 churn）的信号。后安装的 app 走 virtual/dynamic，其启停不影响静态前缀。
- 真实 run 时用 `moss --ai`（或客户端）目视 MOSS_STATIC 是否含首批 app 接口、MOSS_DYNAMIC
  是否只剩 live 状态 + 后安装 app —— 当前只做了程序化验证，未跑真实解释轮。
- 真实环境验证「首帧后 init_app 一个新 app，下一帧出现在 MOSS_DYNAMIC」（热插拔路径）。
- 若上游 `ghoshell_moss` 给 duplex 提供自定义 runtime 类钩子，`materialize` 复刻可缩为
  一行配置（K4 优雅化）。