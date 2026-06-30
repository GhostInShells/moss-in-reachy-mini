"""声纹模块的数据契约。

与 ReachyMini 硬件、ghoshell 框架均无关，纯数据。下游(Listener signal)
拿到的就是 ``SpeakerAttribution``：一段 utterance 是谁说的。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

UNKNOWN_SPEAKER_ID = "unknown"


@dataclass
class UtteranceAudio:
    """VAD 切出的一段语音。

    关键约束(见 FEATURE.md)：假设同一时刻只有一个人说话，所以一段
    utterance 就是单人音频，声纹 embedding 直接可用。

    :param pcm: 单声道 float32 波形，取值 [-1, 1]。
    :param sample_rate: 采样率 Hz。ECAPA 需要 16k，backend 会按需重采样。
    """

    pcm: NDArray[np.float32]
    sample_rate: int = 16000

    @property
    def duration(self) -> float:
        """音频时长(秒)。"""
        if self.sample_rate <= 0:
            return 0.0
        return len(self.pcm) / self.sample_rate


@dataclass
class SpeakerAttribution:
    """一段 utterance 的说话人归属结果。

    speaker_id 三种形态：
    - ``"cluster:<session>:<n>"`` —— session 内匿名聚类(未登记的人)。
    - ``"person:<id>"``           —— 命中已登记声纹。
    - ``"unknown"``               —— 语音过短/噪声太大，无法归属。

    :param speaker_id: 见上。
    :param speaker_name: 已登记者的显示名；匿名/unknown 为空串。
    :param score: 决定该归属的余弦相似度(聚类相似度或识别分数)。
    :param is_known: 是否命中已登记声纹(speaker_name 才有意义)。
    :param is_unknown: 是否因质量不足而无法归属。
    """

    speaker_id: str
    speaker_name: str = ""
    score: float = 0.0
    is_known: bool = False
    is_unknown: bool = False

    @classmethod
    def unknown(cls) -> "SpeakerAttribution":
        """质量不足时的归属(语音过短/噪声)。"""
        return cls(speaker_id=UNKNOWN_SPEAKER_ID, is_unknown=True)
