"""策略层★打磨区★的配置模型(design/reaction-policy.md §4/§6)。

打磨区四张表(桶/应和词/停止词/ASR 热词)一律建成 ConfigType,经 MOSS 的
ConfigStore 读取——存储路径由 ``conf_name()`` 相对 configs 目录给出,store 内部
解析,policy 侧不碰绝对路径、不认识 .moss_ws 布局。

落地:configs/hearing/*.yml,随仓库版本化,打磨者改盘即改行为。
缓存语义随 ConfigStore(首读入缓存,invalidate 才重读)。
"""
from __future__ import annotations

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType

__all__ = [
    "ReactionBucketsConfig",
    "InterjectWordsConfig",
    "StopWordsConfig",
    "AsrHotwordsConfig",
]

# configs 下的听觉打磨区子目录。改这里即整体挪窝,conf_name 随之走。
_HEARING = "hearing"


class ReactionBucketsConfig(ConfigType):
    """第一反应分类桶 + 兜底垫话池(§6.1)。"""

    buckets: dict = Field(
        default_factory=dict,
        description="桶 CODE → {desc, egs, emojis, phrases};小模型只选桶,查此表取预制垫话+表情。",
    )
    fallback_fillers: list[str] = Field(
        default_factory=list,
        description="分类失败/超时/关闭时的中性兜底模板(不分桶,随机抽)。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/reaction_buckets"


class InterjectWordsConfig(ConfigType):
    """句中应和词池 + 情感档 + 节奏窗(§6.3)。"""

    words: list[str] = Field(
        default_factory=list,
        description="超短应和词;硬约束:禁含停止词子串(防 TTS 回声自触发打断)。",
    )
    emotions: list[str] = Field(
        default_factory=lambda: ["neutral"],
        description="套在应和词上的软情感档,只取专注倾听者的软档。",
    )
    first_window: list[float] = Field(
        default_factory=lambda: [3.0, 5.0],
        description="本句有声后首次应和的随机触发窗(秒)[下限, 上限]。",
    )
    repeat_window: list[float] = Field(
        default_factory=lambda: [6.0, 10.0],
        description="之后周期重触发窗(秒)[下限, 上限]。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/interject_words"


class StopWordsConfig(ConfigType):
    """硬停口令词表(§6.2)。单一来源;运行时单向并入 ASR 热词提示。"""

    words: list[str] = Field(
        default_factory=list,
        description="命中即硬停 ghost;归一化子串匹配。加词需想回声误触发面。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/stop_words"


class AsrHotwordsConfig(ConfigType):
    """ASR 识别提示热词(§6.2)。降专名/术语误识别;人名不进本表。"""

    words: list[str] = Field(
        default_factory=list,
        description="送 ASR 后端的识别提示;停止词表会在运行时单向并入。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return f"{_HEARING}/asr_hotwords"
