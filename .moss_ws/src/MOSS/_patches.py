"""ghoshell_moss 短期补丁。

HostAppStore.__aenter__ 用 asyncio.gather 并发 bringup 所有 app，
但 circus arbiter 是单命令模型，并发 add(start=True) 会触发
"arbiter is already running watcher_start command" 错误。

此补丁给 HostAppStore.start_app 加 asyncio.Lock，将 circus 通信串行化。
上游修法应是 bringup 走顺序循环或 arbiter 支持命令队列。
"""

import asyncio

from ghoshell_moss.host.app_store import HostAppStore

_original_init = HostAppStore.__init__
_original_start_app = HostAppStore.start_app


def _patched_init(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    self._start_app_lock = asyncio.Lock()


async def _patched_start_app(self, app_fullname, argument=""):
    async with self._start_app_lock:
        return await _original_start_app(self, app_fullname, argument)


HostAppStore.__init__ = _patched_init
HostAppStore.start_app = _patched_start_app

