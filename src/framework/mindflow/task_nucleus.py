"""TaskSignal + TaskNucleus — App 把一件需要 Ghost 处理的事交给大脑的通用通道.

场景是 "App 交任务", 不是某一种效果. 任何 App (gomoku 是第一个使用者) 都能发
task 信号, Ghost 的 Mindflow 侧由 TaskNucleus 消费, 翻译成带 thinking_effort 的
Impulse 进 attention 仲裁.

参照 reminder_nucleus (简洁形态) + wheel input_signal_nucleus (FIFO 聚合).
"""

from ghoshell_container import IoCContainer
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.core.blueprint.mindflow import (
    Impulse,
    Nucleus,
    NucleusMeta,
    Priority,
    Signal,
    SignalMeta,
    ThinkingEffort,
)
from ghoshell_moss.core.mindflow.input_signal_nucleus import InputSignalNucleus


class TaskSignal(SignalMeta):
    """App 交过来的一件任务. 经 to_signal() 序列化进 signal.metadata.

    thinking_effort 是思考强度建议 (默认空 = 不指定, 由 Articulator 决定档位),
    会被 TaskNucleus 转发进 Impulse. 需要深度思考的 App 显式设 'high'/'max'.
    """

    task_id: str = ""
    title: str = ""
    content: str = ""
    source: str = ""
    thinking_effort: ThinkingEffort = ""

    @classmethod
    def signal_name(cls) -> str:
        return "task"

    @classmethod
    def priority(cls) -> Priority:
        return Priority.NOTICE


class TaskNucleus(InputSignalNucleus):
    """
    任务感知核 — 复用 InputSignalNucleus 的 FIFO 聚合 (多条 task 不丢),
    把监听目标从 input 改为 task, 并覆写 _rebuild_impulse 转发
    thinking_effort / task_id, 其余字段 (priority/strength/messages/hint) 透传.

    没有它, App 发出的 TaskSignal 在 Mindflow 层无核消费会被静默丢弃.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # InputSignalNucleus 在 __init__ 中硬编码 target 为 input, 这里改回 task
        self._target_signal = TaskSignal.signal_name()

    def _rebuild_impulse(self) -> Impulse | None:
        valid = [s for s in self._signals if not s.is_stale()]
        if not valid:
            return None

        max_priority = max(s.priority for s in valid)
        max_strength = max(s.strength for s in valid)

        all_msgs = []
        for s in valid:
            all_msgs.extend(s.messages)

        latest = valid[-1]
        latest_task = TaskSignal.from_signal(latest) or TaskSignal()

        self._created_impulse_index += 1
        return Impulse(
            source=self._name,
            source_idx=self._created_impulse_index,
            # App 侧关联 id 优先, 空则回落信号自身的 id
            id=latest_task.task_id or latest.id,
            priority=max_priority,
            strength=max_strength,
            messages=all_msgs,
            description=latest.description or self._describe_task(latest_task),
            hint=latest.hint or self._default_prompt,
            # FIFO 里多条 task 强度不一致时取最新一条 — 最新提交的任务才是当前焦点,
            # 与 base 用 latest 取 id/description/hint 的语义一致
            thinking_effort=latest_task.thinking_effort,
            complete=all(s.complete for s in valid),
            stale_timeout=latest.stale_timeout,
        )

    @staticmethod
    def _describe_task(task: TaskSignal) -> str:
        if task.source and task.title:
            return f"{task.source}: {task.title}"
        return task.title or task.source


class TaskNucleusMeta(NucleusMeta):
    """生产 TaskNucleus 的工厂 — 在 manifests/nuclei.py 中登记发现。"""

    def name(self) -> str:
        return "task_nucleus"

    def description(self) -> str:
        return "Task perception nucleus — consumes task signals from any App"

    def signals(self) -> list[type[SignalMeta]]:
        return [TaskSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return TaskNucleus(
            name="task_nucleus",
            description="task perception nucleus — FIFO aggregation of task requests",
            min_priority=Priority.INFO,
            logger=container.get(LoggerItf),
        )
