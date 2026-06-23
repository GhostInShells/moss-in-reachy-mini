import asyncio
from ghoshell_moss.core import ChannelCtx, MOSShell
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.core.concepts.command import (
    BaseCommandTask,
    CommandMeta,
    CommandStackResult,
    CommandTaskResult,
    CommandTask,
)


async def gather(ctml__=None, *, timeout: float | None = None):
    """
    并行执行 body 内的 CTML 命令，等待全部完成后所有子 channel 统一进入 idle。

    用法:
    <gather timeout=60>
    <bash.exec cmd="npm run build"/>
    <http.get url="https://api.example.com/status"/>
    </gather>

    body 内的命令由 CTML 解释器正常派发到各自 channel 并行执行。
    gather 在每个涉及的子 channel 尾部推入一个 blocking hold task，
    阻塞子 channel 不进入 idle。所有 body 命令完成后，统一释放所有 hold，
    各 channel 同时进入 idle。

    :param timeout: 最大等待秒数。超时后清空所有涉及子 channel 的未完成任务。
    """
    runtime = ChannelCtx.runtime()
    if runtime is None or ctml__ is None:
        return
    tree = runtime.tree
    shell = ChannelCtx.get_contract(MOSShell)

    # 1. 将 body tokens 解析为 CommandTask（解析后才会被 dispatch 到各 channel）
    tasks: list[CommandTask] = []
    async for task in shell.parse_tokens_to_command_tasks(ctml__):
        # 强制设为 blocking，确保子 channel 的 _executing_blocking_task 被设置，
        # 在 hold 到达前不会提前 idle
        task.meta.blocking = True
        tasks.append(task)

    if not tasks:
        return

    # 2. 提取涉及的子 channel 根名
    involved: set[str] = set()
    for task in tasks:
        if task.chan:
            involved.add(task.chan.split(".")[0])

    current = runtime.name
    involved.discard(current)
    involved.discard("")

    # 3. 有跨 channel body 命令时，使用 hold 机制防止子 channel 提前 idle
    if involved:
        remaining = len(involved)
        lock = asyncio.Lock()
        all_ready = asyncio.Event()
        release = asyncio.Event()

        async def hold():
            nonlocal remaining
            async with lock:
                remaining -= 1
                if remaining <= 0:
                    all_ready.set()
            await release.wait()

        async def generate():
            # 分离跨 channel 和同 channel 任务。跨 channel 先 yield，
            # 然后立刻推 hold 到子 channel，再 yield 同 channel 任务。
            # 否则同 channel body 任务会阻塞 _run_result_stack 的迭代，
            # 导致子 channel 在 hold 到达前就 idle。
            own_tasks = []
            for task in tasks:
                paths = Channel.split_channel_path_to_names(task.chan) if task.chan else []
                if len(paths) > 0:
                    yield task
                else:
                    own_tasks.append(task)
            # 推 hold 到子 channel（在可能阻塞的同 channel 任务之前）
            for chan_name in involved:
                child = runtime.get_child_channel(chan_name)
                if child is None:
                    continue
                child_rt = tree.get_channel_runtime(child)
                if child_rt is None or not child_rt.is_running():
                    continue
                meta = CommandMeta(name="__gather_hold__", blocking=True, visible=False)
                hold_task = BaseCommandTask(
                    chan="", meta=meta, func=hold, tokens="", args=[], kwargs={},
                )
                child_rt.push_task(hold_task)
            # 最后 yield 同 channel 任务
            for task in own_tasks:
                yield task

        async def on_result(got: list[CommandTask]):
            # 等待 body 命令完成（带超时）
            try:
                if timeout is not None and timeout > 0:
                    await asyncio.wait_for(
                        asyncio.gather(*[t.wait(throw=False) for t in got]), timeout
                    )
                else:
                    await asyncio.gather(*[t.wait(throw=False) for t in got])
            except asyncio.TimeoutError:
                for task in got:
                    if not task.done():
                        task.cancel("gather timeout")
                release.set()
                for chan_name in involved:
                    child = runtime.get_child_channel(chan_name)
                    if child is not None:
                        child_rt = tree.get_channel_runtime(child)
                        if child_rt is not None and child_rt.is_running():
                            await child_rt.clear_own()
                return CommandTaskResult()
            # body 命令全部完成，等待 holds ready 后统一释放
            await all_ready.wait()
            release.set()
            return CommandTaskResult()

        return CommandStackResult(generate(), on_result)

    # 4. 没有跨 channel body 命令时，直接 dispatch
    async def on_result(got: list[CommandTask]):
        await asyncio.gather(*[t.wait(throw=False) for t in got])
        return CommandTaskResult()

    return CommandStackResult(tasks, on_result)
