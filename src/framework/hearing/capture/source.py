"""AudioSource(ABC) — capture 层唯一源契约(议题5 定稿,design/capture-vpio.md)。

推模式:source 拿到声音后直接经 RoleAudioTransport 发布上总线(MOSS 原生
推流能力,照用);gate 维持 transport 包装形态(发布前查开关),source 零感知。
曾考虑的拉模式(source 只实现 read,外层取了再发)被否——为解耦而解耦,
每个源要垫一层队列缓冲。

自报格式:各源发原生采样率,格式进 chunk meta 三键(rate/channels/dtype,
议题2 定稿,pack_chunk_v2),消费端只信包。VPIO 源的格式由系统决定,
启动后才可知,故 format 在未启动时返回 None。
"""
from __future__ import annotations

import abc

from framework.audio import RoleAudioTransport
from framework.hearing.contracts.audio import PcmFormat

__all__ = ["AudioSource"]


class AudioSource(abc.ABC):
    """一路物理拾音源:start 后持续经 transport 发布自描述 PCM,直到 stop。"""

    @abc.abstractmethod
    async def start(self, transport: RoleAudioTransport) -> None:
        """打开设备并开始经 transport 发布。重复调用应幂等。"""

    @abc.abstractmethod
    async def stop(self) -> None:
        """停止发布并释放设备。重复调用应幂等。"""

    @abc.abstractmethod
    def format(self) -> PcmFormat | None:
        """本源发布的 PCM 格式;未启动、格式尚不可知时返回 None。"""

    @abc.abstractmethod
    def device_explain(self) -> str:
        """人读的设备/参数描述,用于启动日志与排障。"""
