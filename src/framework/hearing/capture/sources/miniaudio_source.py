"""miniaudio 本地麦源(阶段2 自 audio_capture app 平移)+ v2 自描述打包。

两处与 wheel MiniAudioCaptureSource 的分歧,都有事故/契约背书:

1. 选设备修复(平移保留):框架自带 _find_device 调了不存在的
   miniaudio.Devices().capture(应为 get_captures()),必然抛异常退回系统
   默认设备;默认 device_pattern 又是 'blackhole' 虚拟声卡。结果是赌系统
   默认输入,设错就喂静音。这里用正确的 get_captures() 枚举,按名字子串
   显式选设备,顺带避免 USB 麦克风冷启动吐静音。
2. 打包改 pack_chunk_v2(议题2 定稿):meta 加 rate/channels/dtype 三键,
   "所有发送者都写,读端只信包"。线上格式与 wheel pack_chunk 完全兼容
   (旧读端按固定键名取值,多余键不被碰)。
"""
from __future__ import annotations

import time

import miniaudio
import numpy as np

from ghoshell_moss.contracts.audio import AudioCaptureConfig, AudioChunk
from ghoshell_moss.host.speech.capture.miniaudio_capture import (
    MiniAudioCaptureSource,  # 继承:覆写其 _find_device/_make_capture_generator,FEATURE 有记账
    _compute_frame_meta,     # wheel 私有依赖,FEATURE 有记账
)

from framework.audio import RoleAudioTransport
from framework.hearing.contracts.audio import PcmFormat, pack_chunk_v2
from framework.hearing.capture.source import AudioSource

__all__ = ["MiniaudioMicSource", "DEFAULT_CAPTURE_DEVICE"]

# 默认麦克风设备名(子串匹配,大小写不敏感)。Reachy Mini 的 USB 声卡。
DEFAULT_CAPTURE_DEVICE = "reachy mini audio"


class _DeviceSelectingCaptureSource(MiniAudioCaptureSource):
    """按设备名显式选输入设备 + v2 打包的 MiniAudioCaptureSource(分歧见模块 docstring)。"""

    def __init__(self, *, transport, config, device_pattern: str = ""):
        super().__init__(transport=transport, config=config)
        self._device_pattern = (device_pattern or DEFAULT_CAPTURE_DEVICE).strip().lower()
        self._format = PcmFormat(rate=config.sample_rate, channels=config.channels, dtype="s16le")

    def _find_device(self):
        pattern = self._device_pattern
        if not pattern:
            return None
        try:
            captures = miniaudio.Devices().get_captures()
        except Exception as e:
            self._logger.warning("Device enumeration failed: %s → 退回系统默认输入", e)
            return None
        for d in captures:
            if pattern in d["name"].lower():
                self._logger.info("Audio capture matched device '%s' (pattern=%r)", d["name"], pattern)
                return d["id"]
        available = ", ".join(d["name"] for d in captures)
        self._logger.warning(
            "未找到匹配 %r 的输入设备 → 退回系统默认。可用设备: %s", pattern, available
        )
        return None

    def _make_capture_generator(self):
        # 基类生成器的逐帧逻辑照抄,唯一分歧:pack_chunk → pack_chunk_v2(格式三键)。
        channels = self._config.channels
        fmt = self._format
        logger = self._logger
        pub = self._transport.pub_pcm
        seq_ref = [0]

        def _capture_generator():
            while True:
                data = yield
                try:
                    ts = time.time()
                    samples = np.frombuffer(data, dtype=np.int16).reshape(-1, channels)
                    meta = _compute_frame_meta(samples)
                    seq = seq_ref[0]
                    seq_ref[0] += 1

                    chunk = AudioChunk(seq=seq, timestamp=ts, samples=samples, meta=meta)
                    pub(pack_chunk_v2(chunk, fmt))
                except Exception:
                    logger.exception("Error in capture callback")

        return _capture_generator()


class MiniaudioMicSource(AudioSource):
    """本地外设麦(Mic Air / 内置麦)的 AudioSource 实现。"""

    def __init__(self, *, config: AudioCaptureConfig | None = None, device_pattern: str = ""):
        self._config = config or AudioCaptureConfig()
        self._device_pattern = device_pattern
        self._inner: _DeviceSelectingCaptureSource | None = None

    async def start(self, transport: RoleAudioTransport) -> None:
        if self._inner is not None:
            return
        self._inner = _DeviceSelectingCaptureSource(
            transport=transport, config=self._config, device_pattern=self._device_pattern,
        )
        await self._inner.start()

    async def stop(self) -> None:
        if self._inner is None:
            return
        inner, self._inner = self._inner, None
        await inner.close()

    def format(self) -> PcmFormat:
        return PcmFormat(
            rate=self._config.sample_rate, channels=self._config.channels, dtype="s16le",
        )

    def device_explain(self) -> str:
        if self._inner is None:
            return f"miniaudio (not started, pattern={self._device_pattern or DEFAULT_CAPTURE_DEVICE!r})"
        return self._inner.device_explain()
