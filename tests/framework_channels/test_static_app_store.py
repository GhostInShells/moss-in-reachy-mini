"""StaticAppStoreChannelState 测试 —— 首批 app 进 sustain/static，后安装的 app 进 virtual/dynamic。

钉死契约:
1. get_children() 首次调用为所有已发现 app（list_apps() = 安装目录全集，与是否启动无关）
   全量预建 proxy，返回 dict 以 proxy_name 为键。
2. 后续调用返回同一缓存对象（sustain 冻结，不再重建）。
3. 首批 app 不泄漏进 get_virtual_children()；仅"首帧之后新安装"的 app 以默认
   ZenohProxyChannel 出现在 get_virtual_children()（走 dynamic，保留热插拔）。
4. 每个首批 proxy 是 StaticAppProxyChannel，且 materialize 产出 StaticDuplexChannelRuntime
   —— 由 StaticDuplexChannelRuntime.own_metas 清除整棵 app 子树的 meta.virtual。
"""

import types

from framework.channels.static_app_store import (
    StaticAppProxyChannel,
    StaticAppStoreChannelState,
    StaticDuplexChannelRuntime,
)
from ghoshell_moss.core.blueprint.app import AppInfo
from ghoshell_moss.core.concepts.channel import ChannelMeta


class _FakeProxy:
    """matrix.channel_proxy 的替身 —— 模拟后安装 app 的 virtual proxy。"""

    _counter = 0

    def __init__(self, name: str, description: str = ""):
        self._name = name
        self._description = description
        _FakeProxy._counter += 1
        self._uid = f"virtual-proxy-{_FakeProxy._counter}"

    def id(self) -> str:
        return self._uid

    def name(self) -> str:
        return self._name

    def description(self) -> str:
        return self._description


class _FakeMatrix:
    def __init__(self, session_scope: str = "test-scope"):
        self.session = types.SimpleNamespace(session_scope=session_scope)

    def is_running(self) -> bool:
        return True

    def channel_proxy(self, address: str, name: str, description: str = ""):
        return _FakeProxy(name=name, description=description)


class _FakeAppStore:
    def __init__(self, apps: list[AppInfo]):
        self._apps = apps

    def list_apps(self, refresh: bool = False):
        return self._apps

    async def get_apps_context(self, refresh: bool = False):
        return "apps context"

    async def start_app(self, fullname: str, argument: str = "") -> str:
        return "ok"

    async def stop_app(self, fullname: str) -> str:
        return "ok"

    def is_running(self) -> bool:
        return True


def _app(fullname: str, description: str = "") -> AppInfo:
    group, name = fullname.split("/", 1)
    return AppInfo(name=name, group=group, description=description, work_directory="")


def _state(apps: list[AppInfo], session_scope: str = "test-scope") -> StaticAppStoreChannelState:
    return StaticAppStoreChannelState(
        app_store=_FakeAppStore(apps),
        matrix=_FakeMatrix(session_scope),
        name="apps",
    )


def test_get_children_prebuilds_all_apps():
    apps = [_app("tools/websearch", "web"), _app("games/gomoku", "gomoku")]
    state = _state(apps)

    children = state.get_children()
    assert set(children) == {"tools_websearch", "games_gomoku"}
    assert all(isinstance(p, StaticAppProxyChannel) for p in children.values())


def test_get_children_frozen_after_first_build():
    apps = [_app("tools/websearch", "web")]
    state = _state(apps)

    first = state.get_children()
    second = state.get_children()
    assert second is first


def test_get_virtual_children_empty_with_no_late_apps():
    state = _state([_app("tools/websearch", "web")])
    assert state.get_children() != {}
    assert state.get_virtual_children() == {}


def test_late_app_goes_virtual_not_static():
    apps = [_app("tools/websearch", "web")]
    state = _state(apps)
    assert set(state.get_children()) == {"tools_websearch"}

    # 模拟首帧之后新安装一个 app.
    state._app_store._apps.append(_app("games/chess", "chess"))

    # 静态集冻结不变; 新 app 出现在 virtual.
    assert set(state.get_children()) == {"tools_websearch"}
    virtual = state.get_virtual_children()
    assert set(virtual) == {"games_chess"}
    assert not isinstance(virtual["games_chess"], StaticAppProxyChannel)


def test_static_apps_never_leak_to_virtual():
    apps = [_app("tools/websearch", "web")]
    state = _state(apps)
    state.get_children()

    state._app_store._apps.append(_app("games/chess", "chess"))
    virtual = state.get_virtual_children()

    assert "tools_websearch" not in virtual
    assert set(virtual) == {"games_chess"}


def test_late_app_virtual_proxy_cached_id_stable():
    apps = [_app("tools/websearch", "web")]
    state = _state(apps)
    state.get_children()
    state._app_store._apps.append(_app("games/chess", "chess"))

    first = state.get_virtual_children()
    second = state.get_virtual_children()
    assert second["games_chess"] is first["games_chess"]
    assert second["games_chess"].id() == first["games_chess"].id()


def test_proxy_carries_app_identity_and_session_scope():
    apps = [_app("tools/websearch", "web")]
    state = _state(apps, session_scope="scope-a")
    children = state.get_children()

    proxy = children["tools_websearch"]
    assert proxy._address == apps[0].address
    assert proxy._session_scope == "scope-a"
    assert proxy.name() == "tools_websearch"
    assert proxy.description() == "web"


def test_app_channels_keyed_by_fullname_for_id_stability():
    """内部 _app_channels 以 fullname 为键, 保证 channel id 跨 refresh 稳定."""
    apps = [_app("tools/websearch", "web")]
    state = _state(apps)
    children = state.get_children()

    proxy = children["tools_websearch"]
    assert proxy.id() == state._app_channels["tools/websearch"].id()


def test_static_duplex_runtime_clears_virtual_on_all_paths():
    class _FakeCtx:
        connection_err = ""
        provider_meta_map = {
            "": ChannelMeta(name="websearch", channel_id="x", description="web", virtual=True, proxy=True),
            "vision": ChannelMeta(name="vision", channel_id="y", description="v", virtual=True, proxy=True),
        }

    runtime = StaticDuplexChannelRuntime.__new__(StaticDuplexChannelRuntime)
    runtime._ctx = _FakeCtx()

    metas = runtime.own_metas()
    assert {"", "vision"} == set(metas)
    assert all(not meta.virtual for meta in metas.values())
