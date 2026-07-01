"""HoldNucleus —— 通用「注意力占位 / 静音」核。

用途:让某个 app 在一段时间内主动占住 ghost 的 attention 锁,把同级/低级的
感知输入(典型是 ASR)挡在外面,直到显式解除。第一个使用者是声纹录入——
录音期间朗读提示句不该被大脑当成用户指令去响应。

机制(和 ASR 首包/尾包同构,是 default mode 的抢占式占用):
- incomplete 首包(complete=False)→ 产出一个 default mode 的 incomplete impulse,
  抢占并占住 attention;attention 停在「等待完整包」态,不产出行为,期间同级/低级
  输入(如 WARNING 的 ASR)在 challenge 里被压制。
- complete 尾包(同 id,complete=True)→ 先 purge 掉 buffer 里的 incomplete 首包
  (抄 AudioNucleus 的做法),使聚合出的 impulse 变成 complete,从而解除占用。
  若尾包带 messages,大脑会就这条消息想一下(用来告知「录入完成」);不带 messages
  则只是安静解锁。

与 SilentNucleus 的区别:SilentNucleus 是 ``mode=silent``,抢占成功也**不接管**
attention,专给不想打断思考的数据流用——正好相反,占不住锁,挡不住 ASR。
"""

from typing import Iterable

from ghoshell_container import IoCContainer

from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.core.blueprint.mindflow import (
    Nucleus,
    NucleusMeta,
    Signal,
    SignalMeta,
    SignalName,
    Priority,
)
from ghoshell_moss.core.mindflow.buffer_nucleus import BufferNucleus

__all__ = ["HoldSignalMeta", "HoldNucleus", "HoldNucleusMeta"]


class HoldSignalMeta(SignalMeta):
    """Signal meta for ``hold`` —— 注意力占位信号。

    约定:同一次占用用同一个 ``Signal.id``,首包 ``complete=False`` 占住,
    尾包 ``complete=True`` 解除。优先级默认 ERROR,确保能压住 WARNING 的 ASR;
    真正的安全级事件(CRITICAL/FATAL)仍能穿透。
    """

    @classmethod
    def signal_name(cls) -> SignalName:
        return "hold"

    @classmethod
    def priority(cls) -> Priority:
        return Priority.ERROR


class HoldNucleus(BufferNucleus):
    """占位核 —— default mode 的抢占式 buffer,收到完整包时 purge 未完成首包以解锁。

    完全复用 BufferNucleus 的 buffer / 优先级提取 / strength_decay 语义,只加一件事:
    收到 ``complete=True`` 的 signal 时,先把 buffer 里的 incomplete 包清掉,让
    ``_rebuild_impulse`` 的 ``complete=all(...)`` 得以为 True,产出完整 impulse 解除占用。
    """

    async def _process_signal(self, signal: Signal) -> None:
        if signal.complete:
            # 解锁包到达:清掉未完成的占位首包,使聚合结果变为 complete。
            # 与 AudioNucleus SPEECH_FINAL 的做法一致。_process_signal 在 super 内持锁,
            # 这里的读改在同一 event loop 串行执行,不引入额外竞态。
            self._signals = [s for s in self._signals if s.complete]
        await super()._process_signal(signal)


class HoldNucleusMeta(NucleusMeta):
    """工厂 —— 让 ``moss manifests nuclei`` 发现 HoldNucleus。"""

    NAME = "hold_nucleus"

    def name(self) -> str:
        return self.NAME

    def description(self) -> str:
        return "attention hold nucleus — occupy attention on incomplete, release on complete"

    def signals(self) -> Iterable[type[SignalMeta]]:
        yield HoldSignalMeta

    def factory(self, container: IoCContainer) -> Nucleus:
        return HoldNucleus(
            name=self.NAME,
            description=self.description(),
            target_signal=HoldSignalMeta.signal_name(),
            # 占位期间不产出行为,靠 decay 兜底避免卡死;单段录音 < 60s 足够。
            strength_decay_seconds=60,
            suppress_seconds=0.5,
            buffer_size=8,
            min_priority=Priority.INFO,
            logger=container.get(LoggerItf),
        )
