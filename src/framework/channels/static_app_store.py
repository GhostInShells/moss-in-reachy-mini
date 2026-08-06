"""StaticAppStoreChannel —— 首批 app 子通道进 sustain/static，后启动的 app 仍走 virtual/dynamic。

默认 AppStoreChannel 把每个 app 的 proxy 放在 get_virtual_children()（virtual 子通道），
每帧全量渲染进 MOSS_DYNAMIC（含完整接口 + 实时状态）。本模块做混合：

- **首批**（首个真实 refresh 时 `list_apps()` 已发现的 app）→ proxy 进 get_children()
  （sustain 子通道，首次 refresh 注册后冻结）→ 接口进 MOSS_STATIC 只缓存一次。
- **后启动的 app**（首帧之后 list_apps() 新出现的 app）→ 仍走 get_virtual_children()
  （virtual 子通道，tree 每帧重新枚举）→ 进 MOSS_DYNAMIC，保留热插拔。

duplex 层会把所有远端 proxy 的 meta 一律标 virtual=True
(ghoshell_moss/core/duplex/proxy.py _handle_update_channel_meta:
"the proxy's channels are all virtual and proxy")—— 与 tree 层把 proxy 挂在
sustain children 无关，会导致 description/interface 全部进 MOSS_DYNAMIC。因此首批
proxy 用 StaticAppProxyChannel/StaticDuplexChannelRuntime 子类清除整棵 app 子树的
virtual，让接口进 MOSS_STATIC；live 状态(states/context/dynamic commands)仍走
MOSS_DYNAMIC。后启动的 proxy 用默认 ZenohProxyChannel，virtual 保持 True（这正是
dynamic 所需的）。

约束（来自 tree.py/_refresh_structure 与 ctml/v1_0/prompts.py）：
- sustain children 只在 refresh_count == 1 时注册，因此首次 get_children() 必须为所有
  已发现 app 全量预建 proxy 并冻结。
- 首次真实 refresh 必然发生在 matrix running 之后（is_available 依赖 matrix.is_running，
  未 running 时 tree 直接跳过刷新），所以预建与 virtual 枚举都不会命中未运行检查。

代价：首批 app 的接口在 sustain 冻结后不随 stop 卸载（MOSS_STATIC 固定）；首批之外
新出现的 app 会以 dynamic 进上下文（热插拔的代价）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ghoshell_container import IoCContainer, Container
from ghoshell_moss.bridges.zenoh_bridge import ZenohProxyChannel
from ghoshell_moss.channels.app_store_channel import AppStoreChannel, AppStoreChannelState
from ghoshell_moss.core.blueprint.app import AppStore
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.states_channel import new_stateful_channel_from_main
from ghoshell_moss.core.concepts.channel import Channel, ChannelName
from ghoshell_moss.core.duplex.proxy import DuplexChannelContext, DuplexChannelRuntime

if TYPE_CHECKING:
    from ghoshell_moss.core.concepts.channel import ChannelFullPath, ChannelMeta

__all__ = ['StaticAppStoreChannel', 'StaticAppStoreChannelState']


class StaticDuplexChannelRuntime(DuplexChannelRuntime):
    """清除 proxy meta 的 virtual → 整棵 app 子树进 MOSS_STATIC。"""

    def own_metas(self) -> dict[ChannelFullPath, ChannelMeta]:
        metas = super().own_metas()
        return {
            path: meta.model_copy(update={'virtual': False})
            for path, meta in metas.items()
        }


class StaticAppProxyChannel(ZenohProxyChannel):
    """app proxy —— materialize 时产出 StaticDuplexChannelRuntime。

    复刻 DuplexChannelProxy.materialize，仅把 runtime 换成 Static 版
    (duplex 层没有提供"自定义 runtime 类"的钩子)。
    """

    def materialize(self, container: IoCContainer) -> DuplexChannelRuntime:
        if self._runtime is not None and self._runtime.is_running():
            raise RuntimeError(f"Channel {self} has already been started.")
        if container is None:
            container = Container(name="DuplexChannelProxyContainer/" + self._name)
        self._ctx = DuplexChannelContext(
            name=self._name,
            container=container,
            connection=self._create_connection(container),
        )
        runtime = StaticDuplexChannelRuntime(
            channel=self,
            provider_chan_path="",
            ctx=self._ctx,
        )
        self._runtime = runtime
        return runtime


class StaticAppStoreChannelState(AppStoreChannelState):
    """首批 app → sustain/static，后安装的 app → virtual/dynamic。

    sustain 只在首次真实 refresh（matrix running 后第一个 refresh_count==1）注册，所以
    首次 get_children() 时全量预建 list_apps()（= 安装目录全部已发现 app，与是否启动
    无关）的 proxy 并冻结。之后每次 refresh 返回同一份静态缓存；新安装的 app 由
    get_virtual_children() 以默认 ZenohProxyChannel 暴露，走 dynamic，保留热插拔。
    """

    def __init__(
            self,
            *,
            app_store: AppStore,
            matrix: Matrix,
            name: str,
            description: str = "",
    ):
        super().__init__(app_store=app_store, matrix=matrix, name=name, description=description)
        self._static_children: dict[ChannelName, Channel] = {}
        self._static_children_built = False

    def get_children(self) -> dict[ChannelName, Channel]:
        with self._app_channels_lock:
            if not self._static_children_built:
                self._build_all_app_channels()
                self._static_children_built = True
            return self._static_children

    def get_virtual_children(self) -> dict[ChannelName, Channel]:
        # 先确保静态集已建立（首帧 sub_channels/virtual_sub_channels 调用顺序不定时也正确）。
        # 只返回"首帧之后新出现"的 app proxy —— 走 virtual/dynamic，保留热插拔。
        self.get_children()
        result: dict[ChannelName, Channel] = {}
        for app in self._app_store.list_apps():
            proxy_name = self.make_app_proxy_name(app.fullname)
            if proxy_name in self._static_children:
                continue
            if app.fullname in self._app_channels:
                result[proxy_name] = self._app_channels[app.fullname]
                continue
            channel_proxy = self._matrix.channel_proxy(
                address=app.address,
                name=proxy_name,
                description=app.description,
            )
            with self._app_channels_lock:
                self._app_channels[app.fullname] = channel_proxy
            result[proxy_name] = channel_proxy
        return result

    def _build_all_app_channels(self) -> None:
        channels: dict[str, Channel] = {}
        result: dict[ChannelName, Channel] = {}
        for app in self._app_store.list_apps():
            proxy_name = self.make_app_proxy_name(app.fullname)
            if app.fullname in self._app_channels:
                exists = self._app_channels[app.fullname]
                channels[app.fullname] = exists
                result[proxy_name] = exists
                continue
            channel_proxy = StaticAppProxyChannel(
                address=app.address,
                session_scope=self._matrix.session.session_scope,
                name=proxy_name,
                description=app.description,
            )
            channels[app.fullname] = channel_proxy
            result[proxy_name] = channel_proxy
        self._app_channels = channels
        self._static_children = result


class StaticAppStoreChannel(AppStoreChannel):
    """与 AppStoreChannel 行为一致，但 app 子通道为静态（sustain）接口。"""

    def materialize(self, container: IoCContainer):
        app_store = container.force_fetch(AppStore)
        matrix = container.force_fetch(Matrix)
        state = StaticAppStoreChannelState(
            app_store=app_store,
            matrix=matrix,
            name=self._name,
            description=self._description,
        )
        return new_stateful_channel_from_main(state, id=self._id).bootstrap(container)
