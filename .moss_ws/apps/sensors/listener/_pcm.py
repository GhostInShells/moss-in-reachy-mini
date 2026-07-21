"""PCM 处理工具: 重采样 + 自描述解包。

v2 自描述 PCM 包(wheel pack_chunk + rate/channels/dtype 三键)随 audio_capture
流发布。读端只信包——采样率从包自身取，不查配置、不硬编码。
"""
from __future__ import annotations

import json
import math
import struct

import numpy as np
from scipy import signal

__all__ = ["_resample", "_unpack_pcm"]


def _resample(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    """重采样到 16kHz int16 PCM(ASR 统一采样率)。"""
    target_sr = 16000
    if orig_sr == target_sr:
        return samples
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return signal.resample_poly(samples.astype(np.float32), up, down).astype(np.int16)


def _unpack_pcm(data: bytes) -> tuple[np.ndarray, int]:
    """从 v2 自描述 PCM 包提取 (samples, sample_rate)。

    线上格式: [4B meta_json_len(uint32 BE)] [meta_json(UTF-8)] [pcm(int16 LE)]
    meta 含 rate/channels/dtype 三键；旧包无三键时兜底 44100。
    """
    meta_len = struct.unpack(">I", data[:4])[0]
    meta_dict = json.loads(data[4:4 + meta_len].decode("utf-8"))
    pcm = np.frombuffer(data[4 + meta_len:], dtype=np.int16)
    rate = meta_dict.get("rate", 44100)
    return pcm, rate
