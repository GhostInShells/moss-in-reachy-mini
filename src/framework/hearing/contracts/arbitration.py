"""仲裁防腐层契约(议题4 定稿,design/arbitration-nucleus.md 结论①)。

领域模型 = **发言权(floor)**:ghost 和用户共享一条声道,同一时刻只该有
一个人说话,本端口持续回答"此刻谁可以说话"的局面变化。

设计方法裁决:从"对话局面变化"正推,**不从现有四处 wheel 内部依赖写法倒推**
(那只是给现有手法起体面名字)。签名中禁止出现 strength/impulse/absorb 等
任何 wheel 内部概念词。

本端口是整个方案的支点:所有依赖 wheel 内部实现的写法(强度200压保护窗/
FATAL 绕死锁/冒 id 走 absorb 通道)必须全部集中在唯一实现
nuclei/arbitration_adapter.py 一个文件;wheel 出打断原语后整文件替换,
上层零改动。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from framework.hearing.contracts.utterance import UtteranceTopic

__all__ = [
    "ArbitrationPort",
]


class ArbitrationPort(ABC):
    """发言权模型五方法——用户话轮生命周期 × 两个不走话轮的特殊通道。"""

    # —— 用户话轮生命周期 ——

    @abstractmethod
    async def user_turn_opened(self, utterance_id: str) -> None:
        """用户开口,发言权被索取,ghost 应让位。

        只声明局面变化;让位方式(立停/降音量/可恢复暂停)是心智域策略,
        不进本接口。
        """

    @abstractmethod
    async def user_turn_closed(
        self,
        utterance: UtteranceTopic,
        opening_logos: str,
        context: Sequence[UtteranceTopic] = (),
    ) -> None:
        """话轮结束,发言权移交 ghost。

        :param opening_logos: ghost 话轮的开头(t0 垫话先出口,LLM 正文续上)。
            名字说领域事实,不说实现技巧。
        :param context: 随轮合并的旁听内容(ambient side-buffer)。
        """

    @abstractmethod
    async def user_turn_abandoned(self, utterance_id: str, reason: str) -> None:
        """假开口(咳嗽/误判/中途放弃),发言权归还。

        正推独有产物:被掐断的播报理论上可恢复。今日 wheel 做不到,
        adapter 首版空操作——接口占位,将来能做时上层零改动。
        """

    # —— 两个不走话轮的特殊通道 ——

    @abstractmethod
    async def meta_command(self, cmd: str) -> None:
        """元指令:"停下"不是对话内容,是对"对话本身"的控制,最高优先。

        将来"小声点""等我一下"都是 meta_command,不加方法。
        """

    @abstractmethod
    async def interject(self, logos: str) -> None:
        """应和(原名 backchannel):用户话轮期间出声但不夺权。"""
