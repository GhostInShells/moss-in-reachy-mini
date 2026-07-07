from ghoshell_container import IoCContainer
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.core.blueprint.mindflow import Nucleus, NucleusMeta, Priority, SignalMeta
from ghoshell_moss.core.mindflow.input_signal_nucleus import InputSignalNucleus


class ReminderSignal(SignalMeta):
    """Time-driven reminder signal. priority is set per-reminder by Ghost."""

    title: str = ""
    content: str = ""
    scheduled_at: str = ""
    repeat: str = ""
    reminder_id: str = ""
    created_at: str = ""

    @classmethod
    def signal_name(cls) -> str:
        return "reminder"


class ReminderNucleus(InputSignalNucleus):
    """
    提醒感知核 — 复用 InputSignalNucleus 的 FIFO 聚合（多条提醒不丢），
    仅把监听目标从 input 改为 reminder。

    没有它，reminder App 发出的 ReminderSignal 在 Mindflow 层无核消费，
    会被静默丢弃，Ghost 永远收不到提醒。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # InputSignalNucleus 在 __init__ 中硬编码 target 为 input，这里改回 reminder
        self._target_signal = ReminderSignal.signal_name()


class ReminderNucleusMeta(NucleusMeta):
    """生产 ReminderNucleus 的工厂 — 在 manifests/nuclei.py 中登记发现。"""

    def name(self) -> str:
        return "reminder_nucleus"

    def description(self) -> str:
        return "Reminder perception nucleus — consumes reminder signals from utility/reminder app"

    def signals(self) -> list[type[SignalMeta]]:
        return [ReminderSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return ReminderNucleus(
            name="reminder_nucleus",
            description="reminder perception nucleus — FIFO aggregation of due reminders",
            min_priority=Priority.INFO,
            logger=container.get(LoggerItf),
        )
