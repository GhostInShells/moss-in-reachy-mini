"""策略层契约(议题7 定稿,design/reaction-policy.md §6)。

policy 层是★打磨区★:垫话、表情、应和词、停止词、ASR 热词——反复调的人格内容。
本契约定义耳核(HearingNucleus)问 policy 层的**稳定接口**:桶几维、用不用桶、
换生成式,核零感知。policy 内部实现随便换,只要这里的签名不变。

三块对应耳核的三个问题(§6.0):
1. partial 里有没有停止词 → StopWordMatcher.match
2. 用户说久了要不要应和、用哪个词 → InterjectPolicy.decide
3. 用户说完了,第一声反应说什么、什么表情 → ReactionPolicy.render

外加一块送达 ASR 后端的识别提示:HotwordProvider.hotwords。

全部纯策略+纯数据:不碰音频、不碰仲裁、不碰进程管理。数据在 yml,
经 ConfigStore 读取并缓存(改完需 invalidate 或重启才生效)。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

__all__ = [
    "ReactionPolicy",
    "InterjectDecision",
    "InterjectPolicy",
    "StopWordMatcher",
    "HotwordProvider",
]


class ReactionPolicy(ABC):
    """第一反应分类 + 垫话渲染(§6.1)。

    用户说完话,LLM 正式回答还要 1-2 秒,这段沉默要**立刻**出一声反应
    ("嗯,让我想想""哇!")。本策略只决定第一声反应的语气,不路由功能、
    不影响正式回答。

    对核的唯一接口是 ``render``。分类几维、用不用小模型是 policy 内政。
    """

    @abstractmethod
    async def render(self, text: str, *, speaker: str = "") -> str:
        """把用户这句话渲染成一条开场白 CTML(opening_logos)。

        :param text: 用户话轮的整轮文本(ASR 转写)。
        :param speaker: 说话人名(声纹归因得到,可空);实现可据此前置 pin。
        :return: 形如 ``'<reachy_mini:emotion emoji="🧐"/>我看看哈，'`` ——
            emotion CTML 在前(触发表情动作),垫话文本在后(被 TTS 发声)。
            无机体 mode 下只返回纯文本。

        硬约束(design §6.1,每条有事故背书):
        - 垫话池只许放无内容语气词,禁具体结论(防"打脸");
        - 垫话禁含停止词子串(防 TTS 回声自触发打断);
        - 分类器只选桶,永不生成文本(方案A 对生成式的根本安全优势);
        - 表情动作时长 ≤4s(否则压过正式回复)。
        分类失败/超时必须回退中性模板,绝不拖慢链路(0.6s 硬超时军令)。
        """


class InterjectDecision(NamedTuple):
    """应和裁决。

    :param interject: 是否现在出一声应和。
    :param logos: interject=True 时的应和 CTML(超短、中性、不夺权);否则空串。
    """

    interject: bool
    logos: str = ""


class InterjectPolicy(ABC):
    """句中应和决策(§6.3,原名 backchannel)。

    用户话轮**期间**出声但不夺权("嗯""对""我在听")。是否应和由 policy 层
    结合说话时长与 ghost 自身状态决定——耳朵只报物理观测(说了多久),
    应不应和是策略。
    """

    @abstractmethod
    def decide(self, *, speaking_seconds: float, ghost_state: str) -> InterjectDecision:
        """现在要不要应和、用哪个词。

        :param speaking_seconds: 用户本轮已连续说话时长(耳核从 partial 流推导;
            partial 停发=沉默,天然保证"安静里不应和")。
        :param ghost_state: ghost 自身交互状态(如 listening/thinking/speaking);
            非聆听态不应和。

        硬约束(design §6.3):
        - 词池任一条禁含停止词子串(应和词天生是"嗯/等等"这类,"等等"正是
          潜在停止词——三块中最易踩的坑);
        - 应和词必须超短、中性、不夺权(长句=抢话);
        - "沉默不应和"的性质由 speaking_seconds 推导天然保证,不得绕开。
        """

    @abstractmethod
    def reset(self) -> None:
        """话轮结束/作废时清节奏状态,下一轮从零起窗。

        耳核在 UtteranceTopic(或 UtteranceSignal)进入 final/aborted
        时调用此方法。实现必须重置话轮内累积的所有节奏状态,
        使下次 decide() 对新话轮从零开始。"非聆听态不触发也不推进"
        的隐含自清理在此场景不成立——两轮之间可能无人调 decide。
        """


class StopWordMatcher(ABC):
    """停止词匹配(§6.2)——硬停口令,对话控制,最高优先。

    耳核在 partial 流上问它"这句里有没有喊停"。命中即调 port.meta_command。
    词表进 stop_words.yml,改停止词不重启音频进程(这正是它进 policy 层的理由)。
    """

    @abstractmethod
    def match(self, text: str) -> bool:
        """text(partial 或 final)里是否命中停止词。

        首版子串匹配(归一化去标点空白后 in 判断),长期未定稿——
        以真机误停率/停不下来率/延迟为最终裁决(design §6.2)。
        """


class HotwordProvider(ABC):
    """ASR 识别提示热词来源(§6.2)——降专名/术语误字。

    与停止词场景不同不共名(停止词=对话控制,热词=识别提示),但停止词会
    **单向并入**热词提示(让 ASR 把"停下"转写对,治同音误字的治本手段)。
    人名不进 yml(有 PersonRegistry 独立来源),由消费方运行时合并。
    """

    @abstractmethod
    def hotwords(self) -> list[str]:
        """当前热词表(asr_hotwords.yml + 单向并入的停止词)。送达 ASR 后端。"""
