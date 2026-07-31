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


# ── Scope 关闭时子 channel task 被误杀 ─────────────────────────────
#
# ChannelScopeImpl._clear_all_sub_tasks 在 scope 关闭时无差别取消所有
# 未完成 sub-task, 不区分 channel. 但 until='flow' 只等待同 channel 的
# task 完成, 导致子 channel 上仍在运行的命令(如 apps:start 在 apps channel,
# say 在 speech channel)被 scope 关闭时误杀.
#
# 修复: until='flow' 时只取消同 channel 的 task, 子 channel task 交由
# 各自的 runtime 管理.

from ghoshell_moss.core.runtime._base_channel_runtime import ChannelScopeImpl

_original_clear_all_sub_tasks = ChannelScopeImpl._clear_all_sub_tasks


def _patched_clear_all_sub_tasks(self, _ft):
    if self._tick_until_done_task is not None:
        self._tick_until_done_task.cancel()
    sub_task_group = self._sub_task_group.copy()
    self._sub_task_group.clear()
    for task in sub_task_group:
        if not task.done():
            if self._until == 'flow' and task.chan != self._channel:
                continue
            task.cancel()


ChannelScopeImpl._clear_all_sub_tasks = _patched_clear_all_sub_tasks

