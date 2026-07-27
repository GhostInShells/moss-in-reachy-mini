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


async def _patched_start_app(self, app_fullname):
    async with self._start_app_lock:
        return await _original_start_app(self, app_fullname)


HostAppStore.__init__ = _patched_init
HostAppStore.start_app = _patched_start_app


# ── CTML 解析失败时提前终止流式消费 ──────────────────────────────────
#
# 根因：_stream_execute 在 interpreter.feed(delta) 返回 False（解析失败）时
# 仍继续消费所有剩余 LLM delta，同时 _run_articulator 也持续推送完整 LLM 输出，
# 导致解析失败后需等待 LLM 全部 token 输出完毕才进入下一轮。
#
# 修复:
# 1. feed 返回 False 时立即 break（不消费剩余 delta）
# 2. InterpretError 捕获时 abort action，通知 articulator 停止 LLM 流

from typing import Any

from ghoshell_moss.host.ghost_runtime import GhostRuntimeImpl
from ghoshell_moss.core.concepts.errors import InterpretError
from ghoshell_moss.core.blueprint.mindflow import Action as _Action

_original_stream_execute = GhostRuntimeImpl._stream_execute


async def _patched_stream_execute(
    self: Any,
    action: _Action,
) -> tuple[list[Any], bool]:
    shell = self._moss_runtime.shell
    if not shell.is_running():
        self.moss.logger.error(
            "%s ghost runtime received action but shell is not running",
            self._log_prefix,
        )
        self.moss.session.output('error', 'received action but shell is not running')
        return [], False

    interpreter = await shell.interpreter(kind='append', clear_after_exit=False)
    interpretation = interpreter.interpretation()

    logger = self.moss.logger
    session = self._moss_runtime.session

    def _on_task_done(task: Any) -> None:
        result = task.task_result()
        caller = task.caller_name()
        if result.output:
            session.output('command-output', *result.output, log=f"{caller} output")
        msgs = result.as_messages()
        if msgs:
            session.output('command-result', *msgs, log=f"{caller} done")
        else:
            session.output('command-result', log=f"{caller} done")

    interpreter.on_task_done(_on_task_done)

    async def _check_abort_and_clear(phase: str) -> bool:
        if not action.is_aborted():
            return False
        logger.info(
            "%s attention aborted during %s, clearing shell",
            self._log_prefix, phase,
        )
        await shell.clear()
        return True

    async with interpreter:
        try:
            # ── 阶段 1: feed — 流式送入 ──
            first_delta = True
            async for delta in action.received_logos():
                if first_delta:
                    logger.debug("action loop received first logos delta")
                    first_delta = False
                # 修复点 1: feed 返回 False 表示 CTML 解析失败,
                # 立即停止消费 delta, 不等待剩余 LLM token.
                if not interpreter.feed(delta):
                    break

            if await _check_abort_and_clear("feed"):
                return interpretation.as_messages(), interpretation.observe

            # ── 阶段 2: compile ──
            interpreter.commit()
            logger.debug("logos stream committed, waiting compile")
            await interpreter.wait_compiled()

            if await _check_abort_and_clear("compile"):
                return interpretation.as_messages(), interpretation.observe

            # ── 阶段 3: execute ──
            await interpreter.wait_stopped()

            if await _check_abort_and_clear("execute"):
                return interpretation.as_messages(), interpretation.observe

        except InterpretError:
            err = interpretation.exception or "interpret error"
            session.output('error', log=str(err))
            logger.warning(
                "interpret error during stream execute: %s",
                interpretation.exception,
            )
            # 修复点 2: 解析失败时 abort action,
            # 通过共享的 AttentionContext 通知 articulator 停止 LLM 流.
            if not action.is_aborted():
                action.abort(str(err))

    messages = interpretation.as_messages()
    session.output('system', *interpretation.status_messages())
    logger.info(
        "interpreter settled: compiled=%d done=%d failed=%d cancelled=%d observe=%s",
        len(interpretation.compiled_tasks),
        len(interpretation.success_tasks),
        len(interpretation.failed_tasks),
        len(interpretation.cancelled_tasks),
        interpretation.observe,
    )
    return messages, interpretation.observe


GhostRuntimeImpl._stream_execute = _patched_stream_execute
