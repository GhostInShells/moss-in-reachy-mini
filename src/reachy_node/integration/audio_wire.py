"""Audio PCM wire format: `AudioChunk` ⇄ bytes (b0 wire format + v2's three keys, owned on the repo side).

## Why it was moved in (b1 upgrade, 2026-09-20)

b0's `ghoshell_moss/host/speech/capture/miniaudio_capture.py` did two things at once:
① capture from devices; ② **serialize `AudioChunk` into a Zenoh stream payload**
(`pack_chunk` / `unpack_chunk`, exported in `__all__`).

b1 removed ② entirely: `host/listener/capture/miniaudio_capture.py`'s `__all__` now
only has `MiniAudioCaptureSource` / `MiniAudioSequentialConsumer`, and the module
docstring states the new stance explicitly —

    It does not publish PCM to Zenoh: audio stays local, so single-process
    listen+speak (and AEC) never round-trips through the session bus.

This repository, however, does **cross-process** audio: the microphone lives in
`sensors/audio_capture` (Mac) and in each body node (onboard mics stream to the
listener), while recognition happens in the listener — so the capture segment must
go through the bus. (Playback is now owned by the body node itself: the speaker
belongs to it and no longer goes through the bus; the original
`framework.audio.RemotePlayer` has been retired.) So the wire format is defined in
this repository, under `framework/audio/` (on the same layer as
`SourceAudioTransport`: whoever decides to write to the bus defines the format
written).

b1 still provides the two types `AudioChunk` / `AudioFrameMeta` (`contracts.audio`,
with fields unchanged verbatim), so here we only add serialization and do not copy
the data model.

## The two wire formats

v1 (byte-for-byte compatible with b0, `pack_chunk`/`unpack_chunk`):

    [4B meta_json_len(uint32 BE)] [meta_json(UTF-8)] [pcm(int16 LE)]

meta contains `seq` / `timestamp` / `rms_db` / `bands` / `is_silent`.

v2 (finalized as issue 2, `pack_chunk_v2`/`unpack_chunk_v2`): on top of v1, meta
carries three extra keys `rate`/`channels`/`dtype` — **the format travels with the
packet, and the reader trusts only the packet**, with no config table to keep in sync
on both ends (the old implementation relied on `AudioCaptureConfig(sample_rate=44100)`
in a table, causing the robot mic to be resampled twice: 16k→44.1k→16k).
Compatibility is closed in both directions:

- new packet → wheel's old `unpack_chunk`: it reads by fixed key names and ignores
  extra keys, which is safe;
- old packet → this `unpack_chunk_v2`: falls back via `meta.get("rate", 44100)`,
  making rolling upgrades safe.

Each source emits its native sample rate; resampling is done once by the consumer
on its own terms.
**The v2 implementation was moved here from the audio_capture node on 2026-09-23**:
the readers of cross-process PCM are not only the listener (the host-side Zenoh
capture source also has to unpack it), so the format can no longer live in some
node's `contracts/`.

Exit condition: if upstream provides an official wire format (or decides to fully
move to in-process capture), delete this module and switch the call sites back; or
once the three keys of `pack_chunk_v2` are folded into the wheel's `pack_chunk`.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np
from ghoshell_moss.contracts.audio import AudioChunk, AudioFrameMeta
from pydantic import BaseModel

__all__ = [
    "PcmChunk",
    "PcmFormat",
    "pack_chunk",
    "pack_chunk_v2",
    "unpack_chunk",
    "unpack_chunk_v2",
]

# Fallback interpretation of old packets (no three format keys) = the wheel
# AudioCaptureConfig's historical "format consensus".
# Used only in the unpack fallback; senders always declare explicitly and must not
# reference this value.
_LEGACY_RATE = 44100
_LEGACY_CHANNELS = 1
_LEGACY_DTYPE = "s16le"


def pack_chunk(chunk: AudioChunk) -> bytes:
    """Serialize AudioChunk to bytes for transport (v1).

    Format: [4B meta_json_len(uint32 BE)] [meta_json(UTF-8)] [pcm(int16 LE)]
    """
    meta_json = json.dumps({
        "seq": chunk.seq,
        "timestamp": chunk.timestamp,
        "rms_db": chunk.meta.rms_db,
        "bands": chunk.meta.bands,
        "is_silent": chunk.meta.is_silent,
    }).encode("utf-8")
    header = struct.pack(">I", len(meta_json))
    pcm = chunk.samples.astype(np.int16).tobytes()
    return header + meta_json + pcm


def unpack_chunk(data: bytes) -> AudioChunk:
    """Deserialize bytes back to AudioChunk (v1)."""
    meta_len = struct.unpack(">I", data[:4])[0]
    meta_json = data[4:4 + meta_len].decode("utf-8")
    meta_dict = json.loads(meta_json)
    pcm = np.frombuffer(data[4 + meta_len:], dtype=np.int16)

    meta = AudioFrameMeta(
        rms_db=meta_dict["rms_db"],
        bands=meta_dict["bands"],
        is_silent=meta_dict["is_silent"],
    )
    return AudioChunk(
        seq=meta_dict["seq"],
        timestamp=meta_dict["timestamp"],
        samples=pcm,
        meta=meta,
    )


class PcmFormat(BaseModel):
    """Format spec for one PCM stream, carried alongside the packet.

    The first version uses dtype="s16le" across the whole chain; the presence of the
    fields is what lets the contract evolve.
    """

    rate: int
    channels: int = 1
    dtype: str = "s16le"


@dataclass
class PcmChunk:
    """Self-describing PCM chunk = wheel AudioChunk + accompanying format spec.

    The reader trusts only the packet: the format comes from the chunk itself, with
    no config lookup.
    """

    chunk: AudioChunk
    format: PcmFormat


def pack_chunk_v2(chunk: AudioChunk, fmt: PcmFormat) -> bytes:
    """Serialize AudioChunk; the wire format is fully compatible with wheel pack_chunk, with three extra meta keys.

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
    """Deserialize into a self-describing PcmChunk; old packets (without the three keys) fall back to the historical consensus."""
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
