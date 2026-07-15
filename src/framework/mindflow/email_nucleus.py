from ghoshell_container import IoCContainer
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.core.blueprint.mindflow import Nucleus, NucleusMeta, Priority, SignalMeta
from ghoshell_moss.core.mindflow.input_signal_nucleus import InputSignalNucleus


class EmailSignal(SignalMeta):
    """New-mail signal from utility/email app. Low priority by design (INFO)."""

    subject: str = ""
    sender: str = ""
    account: str = ""
    mail_id: str = ""
    received_at: str = ""

    @classmethod
    def signal_name(cls) -> str:
        return "email"


class EmailNucleus(InputSignalNucleus):
    """
    邮件感知核 — 复用 InputSignalNucleus 的 FIFO 聚合（多封新邮不丢），
    仅把监听目标从 input 改为 email。

    没有它，email App 发出的 EmailSignal 在 Mindflow 层无核消费，
    会被静默丢弃，Ghost 永远收不到新邮件通知。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # InputSignalNucleus 在 __init__ 中硬编码 target 为 input，这里改回 email
        self._target_signal = EmailSignal.signal_name()


class EmailNucleusMeta(NucleusMeta):
    """生产 EmailNucleus 的工厂 — 在 manifests/nuclei.py 中登记发现。"""

    def name(self) -> str:
        return "email_nucleus"

    def description(self) -> str:
        return "Email perception nucleus — consumes new-mail signals from utility/email app"

    def signals(self) -> list[type[SignalMeta]]:
        return [EmailSignal]

    def factory(self, container: IoCContainer) -> Nucleus:
        return EmailNucleus(
            name="email_nucleus",
            description="email perception nucleus — FIFO aggregation of new mail",
            min_priority=Priority.INFO,
            logger=container.get(LoggerItf),
        )
