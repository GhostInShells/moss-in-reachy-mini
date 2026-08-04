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


# ── Poisoned scope 清理: get_active_scope / commit_scope ──────────
#
# CTML 解析出错时 _set_interpreter_error 取消 __scope_enter__ task,
# 触发 _on_enter_and_exit_task_done_check 关闭 scope —— scope 的 _future
# 已 resolve, 但 scope 仍留在 _uncommitted_scopes, 毒化后续所有解释轮次:
# 新 scope 变成已死 scope 的子节点, 新 task 被已 resolve 的 _future 经
# _on_scope_close_clear_sub_task 瞬间取消.
#
# 修复: get_active_scope 取栈顶前先循环弹出已关闭的 scope;
# commit_scope 弹出时跳过已关闭的 scope. 对应 MOSShell
# fix/poisoned-scope-cleanup (bf9ec587).

from ghoshell_moss.core.runtime._base_channel_runtime import AbsChannelRuntime

_original_get_active_scope = AbsChannelRuntime.get_active_scope
_original_commit_scope = AbsChannelRuntime.commit_scope


def _patched_get_active_scope(self, scope_id, pop):
    if scope_id is None:
        with self._channel_scope_change_lock:
            while len(self._uncommitted_scopes) > 0:
                scope_id = self._uncommitted_scopes[-1]
                scope = self._channel_scopes.get(scope_id)
                if scope is not None and scope.is_closed():
                    self._uncommitted_scopes.pop()
                    self._channel_scopes.pop(scope_id, None)
                    scope_id = None
                else:
                    break
            if len(self._uncommitted_scopes) > 0:
                scope_id = self._uncommitted_scopes[-1]
            else:
                scope_id = None
    if scope_id is None:
        return None
    if pop:
        # 同步轻逻辑.
        with self._channel_scope_change_lock:
            if scope_id in self._channel_scopes:
                scope = self._channel_scopes.pop(scope_id)
                return scope
        return None
    else:
        return self._channel_scopes.get(scope_id, None)


def _patched_commit_scope(self, task):
    with self._channel_scope_change_lock:
        while len(self._uncommitted_scopes) > 0:
            scope_id = self._uncommitted_scopes.pop()
            scope = self._channel_scopes.get(scope_id)
            if scope is not None and scope.is_closed():
                self._channel_scopes.pop(scope_id, None)
                self._logger.info(
                    "%s skip closed scope %s during commit",
                    self.log_prefix, scope_id,
                )
                continue
            break
        else:
            scope_id = None
            scope = None
    if scope_id is None or scope is None:
        task.cancel("Scope Closed")
        self._logger.info(
            "%s failed to commit scope %s with task %s, cid=%s",
            self.log_prefix, scope_id, task.caller_name(), task.cid,
        )
        return
    scope.commit(task)
    task.scope_id = scope.scope_id
    self._logger.info(
        "%s commit scope %s with task %s, cid=%s",
        self.log_prefix, scope_id, task.caller_name(), task.cid,
    )


AbsChannelRuntime.get_active_scope = _patched_get_active_scope
AbsChannelRuntime.commit_scope = _patched_commit_scope

