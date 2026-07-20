"""自描述 PCM 流契约(议题2 定稿,design/audio-stream-contract.md)。

背景:stream payload 并非裸 PCM,wheel pack_chunk 线上格式为
``[4B meta_json_len(uint32 BE)] [meta JSON] [pcm int16 LE]``,meta 已有
seq/timestamp/rms_db/bands/is_silent,唯独没有格式三键。格式靠两端各自
import AudioCaptureConfig(sample_rate=44100)对表,导致机器人麦
16k→44.1k→16k 双重重采样。

本模块是项目侧平行实现(不改 wheel):pack/unpack_chunk_v2 在现有 meta JSON
里加 rate/channels/dtype 三键。**所有发送者都写,读端只信包,配置对表出局。**
兼容性双向闭合:

- 新包 → wheel 旧 unpack:按固定键名取值,多余键不被碰,安全;
- 旧包 → 本 unpack:``meta.get("rate", 44100)`` 兜底,滚动升级安全。

各源发原生采样率(机器人 16k 直发 16k),重采样由消费端按自己需要做一次。
终态:给 wheel 提 PR 收编三键进官方 pack_chunk,合入后删本模块 v2 函数。
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel

from ghoshell_moss.contracts.audio import AudioChunk, AudioFrameMeta

__all__ = [
    "PcmFormat",
    "PcmChunk",
    "pack_chunk_v2",
    "unpack_chunk_v2",
]

# 旧包(无格式三键)的解读兜底 = wheel AudioCaptureConfig 的历史"格式共识"。
# 只在 unpack 兜底处使用;发送侧一律显式声明,不得引用此值。
_LEGACY_RATE = 44100
_LEGACY_CHANNELS = 1
_LEGACY_DTYPE = "s16le"


class PcmFormat(BaseModel):
    """一路 PCM 流的格式面单,随包走。

    首版全链路约定 dtype="s16le";字段存在 = 契约可演化。
    """

    rate: int
    channels: int = 1
    dtype: str = "s16le"


@dataclass
class PcmChunk:
    """自描述 PCM 块 = wheel AudioChunk + 随包格式面单。

    读端只信包:格式从 chunk 自身取,不查任何配置。
    """

    chunk: AudioChunk
    format: PcmFormat


def pack_chunk_v2(chunk: AudioChunk, fmt: PcmFormat) -> bytes:
    """序列化 AudioChunk,线上格式与 wheel pack_chunk 完全兼容,meta 多三键。

    Format: [4B meta_json_len(uint32 BE)] [meta_json(UTF-8)] [pcm(int16 LE)]
    """
    meta_json = json.dumps({
        "seq": chunk.seq,
        "timestamp": chunk.timestamp,
        "rms_db": chunk.meta.rms_db,
        "bands": chunk.meta.bands,
        "is_silent": chunk.meta.is_silent,
        "rate": fmt.rate,
        "channels": fmt.channels,
        "dtype": fmt.dtype,
    }).encode("utf-8")
    header = struct.pack(">I", len(meta_json))
    pcm = chunk.samples.astype(np.int16).tobytes()
    return header + meta_json + pcm


def unpack_chunk_v2(data: bytes) -> PcmChunk:
    """反序列化为自描述 PcmChunk;旧包(无三键)按历史共识兜底。"""
    meta_len = struct.unpack(">I", data[:4])[0]
    meta_dict = json.loads(data[4:4 + meta_len].decode("utf-8"))
    pcm = np.frombuffer(data[4 + meta_len:], dtype=np.int16)

    chunk = AudioChunk(
        seq=meta_dict["seq"],
        timestamp=meta_dict["timestamp"],
        samples=pcm,
        meta=AudioFrameMeta(
            rms_db=meta_dict["rms_db"],
            bands=meta_dict["bands"],
            is_silent=meta_dict["is_silent"],
        ),
    )
    fmt = PcmFormat(
        rate=meta_dict.get("rate", _LEGACY_RATE),
        channels=meta_dict.get("channels", _LEGACY_CHANNELS),
        dtype=meta_dict.get("dtype", _LEGACY_DTYPE),
    )
    return PcmChunk(chunk=chunk, format=fmt)
