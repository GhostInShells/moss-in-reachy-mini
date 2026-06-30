"""声纹 embedding 抽象 + 静音门。

本文件**不依赖 speechbrain/torch**——只放协议、空实现、纯 numpy 的静音/能量
裁剪。真正的 ECAPA 实现隔离在 ``ecapa_backend.py``，这样 ``import
framework.speaker`` 不会拉起 torch，核心逻辑也能脱离重依赖单测。

静音门是 Phase 0 的硬结论：真实 VAD 窗带首尾静音会把 embedding 拖向噪声，
同人/异人余弦不可分(gap −0.156 → 裁剪后 +0.002)。必须先裁剪、再设最短
时长门，过短则归为 ``unknown``。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from framework.speaker.contracts import UtteranceAudio

# 静音裁剪 / 最短时长门参数(Phase 0 校准)。
FRAME_MS = 20
SILENCE_REL = 0.10  # 相对帧最大 RMS 的阈值比例
SILENCE_FLOOR = 1e-3  # RMS 绝对下限，避免纯静音放大噪声
MIN_VOICED_SEC = 0.4  # 有声段短于此 → 无法可靠提取声纹


def trim_to_voiced(
    pcm: NDArray[np.float32],
    sample_rate: int,
    frame_ms: int = FRAME_MS,
    rel: float = SILENCE_REL,
    floor: float = SILENCE_FLOOR,
) -> tuple[NDArray[np.float32], float]:
    """基于能量裁掉首尾静音，返回 (有声段, 有声秒数)。

    把信号切成 ``frame_ms`` 的帧算 RMS，保留 [首个超阈帧, 末个超阈帧] 的跨度。
    纯静音返回空数组。
    """
    if sample_rate <= 0 or pcm.size == 0:
        return pcm[:0], 0.0
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len <= 0:
        return pcm, len(pcm) / sample_rate
    n_frames = len(pcm) // frame_len
    if n_frames == 0:
        return pcm, len(pcm) / sample_rate
    frames = pcm[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float32)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    thr = max(floor, rel * float(rms.max()))
    voiced = np.nonzero(rms > thr)[0]
    if voiced.size == 0:
        return pcm[:0], 0.0
    start = int(voiced[0]) * frame_len
    end = (int(voiced[-1]) + 1) * frame_len
    span = pcm[start:end]
    return span, len(span) / sample_rate


class SpeakerEmbeddingBackend(ABC):
    """声纹 embedding 提取器。

    实现负责重采样、静音门、归一化。``embed`` 返回 **L2 归一化** 的 embedding；
    语音过短/无效返回 ``None``(上层据此归为 unknown)。
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        """embedding 维度(ECAPA-TDNN = 192)。"""
        ...

    @abstractmethod
    def embed(self, utterance: UtteranceAudio) -> Optional[NDArray[np.float32]]:
        """提取 L2 归一化 embedding；质量不足返回 None。"""
        ...


class NullEmbeddingBackend(SpeakerEmbeddingBackend):
    """空实现：永远返回 None。声纹关闭时使用，一切归为 unknown。"""

    def __init__(self, dim: int = 192) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, utterance: UtteranceAudio) -> Optional[NDArray[np.float32]]:
        return None
