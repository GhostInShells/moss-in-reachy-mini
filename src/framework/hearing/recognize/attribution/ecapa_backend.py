
"""ECAPA-TDNN 声纹 backend(SpeechBrain 实现)。

**重依赖隔离点**：只有本文件 import speechbrain/torch/torchaudio。其余声纹模块
均不依赖它们，所以核心逻辑可脱离 GPU/大模型单测，``import framework.hearing.recognize.attribution``
也不会拉起 torch。

模型(``speechbrain/spkrec-ecapa-voxceleb``)只在首次构造时加载一次(Phase 0
实测 CPU 上 +235MB、~30ms/句)，切忌每段 utterance 重新加载。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torchaudio
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from speechbrain.inference.speaker import EncoderClassifier

from framework.hearing.contracts.speaker import UtteranceAudio
from framework.hearing.recognize.attribution.embedding import (
    MIN_VOICED_SEC,
    SpeakerEmbeddingBackend,
    trim_to_voiced,
)

ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
TARGET_SR = 16000
ECAPA_DIM = 192


class EcapaEmbeddingBackend(SpeakerEmbeddingBackend):
    """SpeechBrain ECAPA-TDNN，输出 192 维 L2 归一化 embedding。

    :param model_dir: 模型权重缓存目录。None 时用 SpeechBrain 默认缓存。
        路由请由调用方经 Workspace/Storage 抽象给出，勿在此硬编码裸路径。
    :param device: ``cpu`` / ``cuda`` / ``mps``。
    :param min_voiced_sec: 静音裁剪后有声段短于此则返回 None(归为 unknown)。
    """

    def __init__(
        self,
        *,
        model_dir: Optional[str] = None,
        device: str = "cpu",
        min_voiced_sec: float = MIN_VOICED_SEC,
    ) -> None:
        self._device = device
        self._min_voiced_sec = min_voiced_sec
        run_opts = {"device": device}
        if model_dir is not None:
            # 本地优先:权重已在 model_dir 则离线加载(跳过镜像联网 HEAD 检查);
            # 缺失才联网下载一次到本地。从本地目录 source 加载,不依赖 HF 默认缓存。
            try:
                source = snapshot_download(
                    ECAPA_SOURCE, local_dir=model_dir, local_files_only=True
                )
            except Exception:
                source = snapshot_download(ECAPA_SOURCE, local_dir=model_dir)
            savedir = source
        else:
            source = ECAPA_SOURCE
            savedir = None
        self._classifier = EncoderClassifier.from_hparams(
            source=source,
            savedir=savedir,
            run_opts=run_opts,
        )

    @property
    def dim(self) -> int:
        return ECAPA_DIM

    def embed(self, utterance: UtteranceAudio) -> Optional[NDArray[np.float32]]:
        pcm = np.asarray(utterance.pcm, dtype=np.float32)
        if pcm.size == 0:
            return None

        wav = torch.from_numpy(pcm)
        if utterance.sample_rate != TARGET_SR:
            wav = torchaudio.functional.resample(
                wav, utterance.sample_rate, TARGET_SR
            )

        voiced, voiced_sec = trim_to_voiced(wav.numpy(), TARGET_SR)
        if voiced_sec < self._min_voiced_sec:
            return None

        with torch.no_grad():
            emb = self._classifier.encode_batch(
                torch.from_numpy(voiced).unsqueeze(0)
            )  # [1, 1, 192]
        vec = emb.squeeze().detach().cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            return None
        return vec / norm
