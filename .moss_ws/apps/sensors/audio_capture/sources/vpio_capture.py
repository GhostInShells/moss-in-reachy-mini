"""macOS VPIO capture — PyObjC AVAudioEngine 直调，系统级 AEC，无 Swift 子进程。

替代 Swift subprocess 方案(macos_vpio.py + vpio_tool/main.swift)。
AVAudioEngine 在 Python 进程内运行：input + output 双开 VPIO，tap input 回调
在 CoreAudio 实时线程投递 float32 PCM 到 asyncio 队列，asyncio 侧做重采样
(48k→16k int16)、打包 pack_chunk_v2、经 SourceAudioTransport 发布。

依赖: pyobjc-framework-AVFoundation (仅 macOS), scipy, numpy。
"""

from __future__ import annotations

import asyncio
import collections
import logging
import math
import os
import time

import numpy as np

from ghoshell_moss.contracts.audio import AudioChunk
from ghoshell_moss.host.speech.capture.miniaudio_capture import _compute_frame_meta
from ghoshell_moss.topics.audio import AudioRuntimeTopic

from framework.audio import SourceAudioTransport
from contracts.audio import PcmFormat, pack_chunk_v2
from contracts.source import AudioSource

__all__ = ["VPIOCaptureSource"]

_VPIO_NATIVE_SR = 48000
_OUTPUT_SR = 16000
_FRAME_MS = 50
_MAX_DIAG_CHANNELS = 16


def _channel_mode() -> str:
    mode = os.environ.get("VPIO_CHANNEL_MODE", "best").strip().lower()
    if mode in {"best", "mix", "0"}:
        return mode
    return "best"


class VPIOCaptureSource(AudioSource):
    """macOS VPIO 采集源：PyObjC 直驱 AVAudioEngine，input + output 双开 VPIO。

    output: 16kHz / mono / int16 PCM，经 pack_chunk_v2(三键格式面单) 发布。
    """

    def __init__(self, *, logger: logging.Logger):
        self._logger = logger
        self._transport: SourceAudioTransport | None = None
        self._seq = 0
        self._started = False
        self._closing = False

        # AVAudioEngine state
        self._engine = None
        self._input_node = None
        self._output_node = None
        self._input_tap_bus = 0
        self._tap_format = None

        # Thread bridge: CoreAudio real-time thread → asyncio
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[np.ndarray | None] | None = None
        self._pump_task: asyncio.Task | None = None
        self._watchdog_task: asyncio.Task | None = None
        self._last_frame_at = 0.0
        self._last_stall_report_at = 0.0
        self._restart_lock: asyncio.Lock | None = None
        self._last_restart_at = 0.0
        self._restart_attempts = 0

    # -- AudioSource contract --

    async def start(self, transport: SourceAudioTransport) -> None:
        if self._started:
            return
        self._transport = transport

        if not transport.acquire_lock():
            self._logger.warning("[vpio] capture lock held by another process, skipping start")
            self._started = True
            return

        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=64)
        self._restart_lock = asyncio.Lock()

        try:
            await self._start_engine()
        except Exception:
            await self._cleanup_engine()
            self._transport.release_lock()
            raise

        self._last_frame_at = time.monotonic()
        self._pump_task = asyncio.create_task(self._pump_loop(), name="vpio-pump")
        self._watchdog_task = asyncio.create_task(self._watchdog_loop(), name="vpio-watchdog")

        self._started = True
        self._transport.pub_topic(AudioRuntimeTopic(
            running=True,
            device_name="vpio",
            device_explain=self.device_explain(),
            started_at=time.time(),
            last_heartbeat=time.time(),
        ))
        self._logger.info("VPIO: capture started (%s)", self.device_explain())

    async def stop(self) -> None:
        if self._closing:
            return
        self._closing = True

        if self._pump_task is not None and self._queue is not None:
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                try:
                    self._queue.get_nowait()
                    self._queue.put_nowait(None)
                except asyncio.QueueEmpty:
                    pass
            try:
                await asyncio.wait_for(self._pump_task, timeout=2.0)
            except asyncio.TimeoutError:
                self._pump_task.cancel()
            except Exception:
                pass
            self._pump_task = None

        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None

        await self._cleanup_engine()

        assert self._transport is not None
        self._transport.pub_topic(AudioRuntimeTopic(
            running=False,
            last_heartbeat=time.time(),
        ))
        self._transport.release_lock()
        self._started = False
        self._logger.info("VPIO: capture stopped")

    def format(self) -> PcmFormat | None:
        return PcmFormat(rate=_OUTPUT_SR, channels=1, dtype="s16le")

    def device_explain(self) -> str:
        if self._engine is None:
            return "macOS VPIO (not started)"
        return f"macOS VPIO (AEC), native={_VPIO_NATIVE_SR}Hz -> out={_OUTPUT_SR}Hz, 1ch, s16le"

    # -- internals: engine lifecycle --

    async def _start_engine(self) -> None:
        try:
            import AVFoundation  # noqa: F401
            from AVFoundation import AVAudioEngine  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "VPIOCaptureSource requires macOS with pyobjc-framework-AVFoundation. "
                f"Import failed: {e}. Install with: uv pip install pyobjc-framework-AVFoundation"
            ) from e

        from AVFoundation import AVAudioEngine

        self._engine = AVAudioEngine.new()
        self._input_node = self._engine.inputNode()
        self._output_node = self._engine.outputNode()

        # Enable VPIO on input node
        try:
            ok = self._input_node.setVoiceProcessingEnabled_error_(True, None)
            if isinstance(ok, tuple):
                ok, err = ok
            else:
                err = None
            if not ok:
                self._logger.warning(
                    "VPIO: inputNode VPIO enable failed (AEC may not engage): %s",
                    err and err.localizedDescription(),
                )
            else:
                self._logger.info("VPIO: inputNode.setVoiceProcessingEnabled = True")
        except Exception as e:
            self._logger.warning("VPIO: inputNode VPIO enable failed: %s", e)

        # Enable VPIO on output node — required for AEC to engage
        try:
            ok = self._output_node.setVoiceProcessingEnabled_error_(True, None)
            if isinstance(ok, tuple):
                ok, err = ok
            else:
                err = None
            if not ok:
                self._logger.warning(
                    "VPIO: outputNode VPIO enable failed (AEC may not engage): %s",
                    err and err.localizedDescription(),
                )
            else:
                self._logger.info("VPIO: outputNode.setVoiceProcessingEnabled = True")
        except Exception as e:
            self._logger.warning("VPIO: outputNode VPIO enable failed: %s", e)

        self._log_vpio_diagnostics()

        # Native tap format
        self._tap_format = self._input_node.outputFormatForBus_(self._input_tap_bus)
        native_sr = int(self._tap_format.sampleRate())
        native_ch = int(self._tap_format.channelCount())
        self._logger.info(
            "VPIO: tap format native_sr=%d ch=%d commonFormat=%s",
            native_sr, native_ch, self._tap_format.commonFormat(),
        )

        if native_sr != _VPIO_NATIVE_SR:
            self._logger.warning(
                "VPIO: native_sr=%d is not %d — AEC may fail on some macOS versions",
                native_sr, _VPIO_NATIVE_SR,
            )

        self._install_tap()

        try:
            self._engine.prepare()
            ok, err = self._engine.startAndReturnError_(None)
            if not ok:
                raise RuntimeError(f"engine.start failed: {err and err.localizedDescription()}")
        except Exception as e:
            self._logger.exception("VPIO: engine start failed: %s", e)
            await self._cleanup_engine()
            raise

    async def _cleanup_engine(self) -> None:
        if self._input_node is not None:
            try:
                self._input_node.removeTapOnBus_(self._input_tap_bus)
            except Exception as e:
                self._logger.warning("VPIO: removeTap failed: %s", e)
            self._input_node = None

        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
            try:
                self._engine.reset()
            except Exception:
                pass
            self._engine = None

        self._output_node = None
        self._tap_format = None

    # -- internals: diagnostics --

    def _log_vpio_diagnostics(self) -> None:
        try:
            in_vpio = self._input_node.isVoiceProcessingEnabled()
            out_vpio = self._output_node.isVoiceProcessingEnabled()
            self._logger.info(
                "VPIO report · input.vpio=%s · output.vpio=%s · "
                "(both must be True for AEC to engage)",
                in_vpio, out_vpio,
            )
        except Exception as e:
            self._logger.warning("VPIO report failed: %s", e)

    # -- internals: tap (CoreAudio real-time thread) --

    def _install_tap(self) -> None:
        buf_size = int(_VPIO_NATIVE_SR * _FRAME_MS / 1000)
        loop = self._loop

        def _tap_callback(buffer, when):
            try:
                n = int(buffer.frameLength())
                if n == 0:
                    return
                ch_data = buffer.floatChannelData()
                if ch_data is None:
                    return
                channel_count = min(
                    int(buffer.format().channelCount()), len(ch_data), _MAX_DIAG_CHANNELS,
                )
                if channel_count <= 1:
                    arr = np.array(ch_data[0][0:n], dtype=np.float32)
                else:
                    channels = [
                        np.array(ch_data[ch][0:n], dtype=np.float32)
                        for ch in range(channel_count)
                    ]
                    arr = np.stack(channels, axis=0)
                try:
                    loop.call_soon_threadsafe(self._enqueue, arr)
                except RuntimeError:
                    pass
            except Exception:
                pass

        self._input_node.installTapOnBus_bufferSize_format_block_(
            self._input_tap_bus,
            buf_size,
            self._tap_format,
            _tap_callback,
        )
        self._logger.info("VPIO: tap installed on bus %d, bufSize=%d", self._input_tap_bus, buf_size)

    def _enqueue(self, pcm: np.ndarray) -> None:
        if self._queue is None or self._closing:
            return
        self._last_frame_at = time.monotonic()
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait(pcm)
        except asyncio.QueueFull:
            pass

    # -- internals: watchdog --

    async def _watchdog_loop(self) -> None:
        threshold = float(os.environ.get("VPIO_STALL_SECONDS", "2.5") or "2.5")
        restart_threshold = float(os.environ.get("VPIO_RESTART_STALL_SECONDS", "8.0") or "8.0")
        restart_cooldown = float(os.environ.get("VPIO_RESTART_COOLDOWN_SECONDS", "5.0") or "5.0")
        auto_restart = os.environ.get("VPIO_AUTO_RESTART_ON_STALL", "1").strip() != "0"
        while not self._closing:
            await asyncio.sleep(0.5)
            if not self._started:
                continue
            age = time.monotonic() - self._last_frame_at
            if age < threshold:
                continue
            now = time.monotonic()
            if now - self._last_stall_report_at < threshold:
                continue
            self._last_stall_report_at = now
            diag = f"state=stalled,no_frames_for={age:.1f}s"
            self._logger.warning("VPIO stalled: no frames for %.1fs", age)
            assert self._transport is not None
            self._transport.pub_topic(AudioRuntimeTopic(
                running=False,
                device_name="vpio",
                device_explain=diag,
                started_at=time.time(),
                last_heartbeat=time.time(),
            ))
            if auto_restart and age >= restart_threshold and now - self._last_restart_at >= restart_cooldown:
                await self._recover_from_stall(age)

    async def _recover_from_stall(self, age: float) -> None:
        if self._restart_lock is None or self._closing:
            return
        assert self._transport is not None

        async with self._restart_lock:
            if self._closing:
                return
            fresh_age = time.monotonic() - self._last_frame_at
            if fresh_age < age:
                return

            self._last_restart_at = time.monotonic()
            self._restart_attempts += 1
            self._logger.warning(
                "VPIO stalled: restarting AVAudioEngine after %.1fs without frames (attempt=%d)",
                fresh_age, self._restart_attempts,
            )
            self._transport.pub_topic(AudioRuntimeTopic(
                running=False,
                device_name="vpio",
                device_explain=f"state=restarting,no_frames_for={fresh_age:.1f}s,attempt={self._restart_attempts}",
                started_at=time.time(),
                last_heartbeat=time.time(),
            ))

            try:
                await self._cleanup_engine()
                drained = self._drain_audio_queue()
                if drained:
                    self._logger.info("VPIO: drained %d queued audio frames before restart", drained)
                await asyncio.sleep(0.2)
                await self._start_engine()
                self._last_frame_at = time.monotonic()
                self._last_stall_report_at = 0.0
                self._transport.pub_topic(AudioRuntimeTopic(
                    running=True,
                    device_name="vpio",
                    device_explain=f"state=restarted,attempt={self._restart_attempts}",
                    started_at=time.time(),
                    last_heartbeat=time.time(),
                ))
                self._logger.info("VPIO: AVAudioEngine restart completed")
            except Exception as e:
                self._logger.exception("VPIO: AVAudioEngine restart failed: %s", e)
                self._transport.pub_topic(AudioRuntimeTopic(
                    running=False,
                    device_name="vpio",
                    device_explain=f"state=restart_failed,error={type(e).__name__}",
                    started_at=time.time(),
                    last_heartbeat=time.time(),
                ))

    def _drain_audio_queue(self) -> int:
        if self._queue is None:
            return 0
        drained = 0
        while True:
            try:
                self._queue.get_nowait()
                drained += 1
            except asyncio.QueueEmpty:
                return drained

    # -- internals: pump (asyncio side) --

    async def _pump_loop(self) -> None:
        from scipy import signal as _scipy_signal

        assert self._queue is not None
        assert self._transport is not None

        _up = _OUTPUT_SR
        _down = _VPIO_NATIVE_SR
        _g = math.gcd(_up, _down)
        _up_r = _up // _g
        _down_r = _down // _g

        fmt = PcmFormat(rate=_OUTPUT_SR, channels=1, dtype="s16le")
        channel_mode = _channel_mode()

        stat_next_log = time.monotonic() + 1.0
        stat_frames = 0
        stat_max_rms = 0.0
        stat_max_peak = 0.0
        stat_best_ch_counts: collections.Counter[int] = collections.Counter()
        stat_max_channel_rms: np.ndarray | None = None

        self._logger.info("VPIO: channel mode=%s (env VPIO_CHANNEL_MODE=best|mix|0)", channel_mode)

        while True:
            pcm_f32 = await self._queue.get()
            if pcm_f32 is None:
                return
            try:
                ts = time.time()
                if pcm_f32.size == 0:
                    continue

                best_ch = 0
                channel_rms = None
                if pcm_f32.ndim == 2:
                    channel_rms = np.sqrt(np.mean(pcm_f32 * pcm_f32, axis=1))
                    best_ch = int(np.argmax(channel_rms)) if channel_rms.size else 0
                    stat_best_ch_counts[best_ch] += 1
                    if stat_max_channel_rms is None or stat_max_channel_rms.shape != channel_rms.shape:
                        stat_max_channel_rms = channel_rms.copy()
                    else:
                        stat_max_channel_rms = np.maximum(stat_max_channel_rms, channel_rms)

                    if channel_mode == "mix":
                        pcm_f32 = np.mean(pcm_f32, axis=0, dtype=np.float32)
                    elif channel_mode == "0":
                        pcm_f32 = pcm_f32[0]
                    else:
                        pcm_f32 = pcm_f32[best_ch]

                # Resample 48k -> 16k polyphase
                resampled = _scipy_signal.resample_poly(
                    pcm_f32.astype(np.float32), _up_r, _down_r,
                )
                resampled_f32 = resampled.astype(np.float32, copy=False)
                rms = float(np.sqrt(np.mean(resampled_f32 * resampled_f32))) if resampled_f32.size else 0.0
                peak = float(np.max(np.abs(resampled_f32))) if resampled_f32.size else 0.0
                stat_frames += 1
                stat_max_rms = max(stat_max_rms, rms)
                stat_max_peak = max(stat_max_peak, peak)

                pcm_i16 = (resampled * 32767.0).clip(-32768, 32767).astype(np.int16)
                samples = pcm_i16.reshape(-1, 1)
                meta = _compute_frame_meta(samples)
                seq = self._seq
                self._seq += 1
                chunk = AudioChunk(seq=seq, timestamp=ts, samples=samples, meta=meta)
                packed = pack_chunk_v2(chunk, fmt)
                self._transport.pub_pcm(packed)

                now = time.monotonic()
                if now >= stat_next_log:
                    top_channels = ""
                    if stat_max_channel_rms is not None:
                        ranked = sorted(
                            enumerate(stat_max_channel_rms.tolist()),
                            key=lambda item: item[1],
                            reverse=True,
                        )[:4]
                        top_channels = ",".join(f"{idx}:{rms:.4f}" for idx, rms in ranked)
                    dominant_ch = stat_best_ch_counts.most_common(1)[0][0] if stat_best_ch_counts else 0
                    self._logger.info(
                        "VPIO frames=%d max_rms=%.5f max_peak=%.5f best_ch=%d ch_rms=%s mode=%s seq=%d",
                        stat_frames, stat_max_rms, stat_max_peak,
                        dominant_ch, top_channels or "n/a", channel_mode, seq,
                    )
                    self._transport.pub_topic(AudioRuntimeTopic(
                        running=True,
                        device_name="vpio",
                        device_explain=f"mode={channel_mode},best_ch={dominant_ch},"
                                       f"rms={stat_max_rms:.5f},peak={stat_max_peak:.5f},frames={stat_frames}",
                        started_at=time.time(),
                        last_heartbeat=time.time(),
                    ))
                    stat_next_log = now + 1.0
                    stat_frames = 0
                    stat_max_rms = 0.0
                    stat_max_peak = 0.0
                    stat_best_ch_counts.clear()
                    stat_max_channel_rms = None
            except Exception:
                self._logger.exception("VPIO: error in pump loop")
