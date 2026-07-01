"""订阅总线 audio/pcm → 计算音量包络(RMS)+ 频谱条(FFT),供前端画圆球波纹。

同时兼任「录音累积器」:enroll 时把原始 PCM 攒起来,停止后交给 EnrollService。
这样声纹录入不另开麦,直接复用 audio_capture 已在发布的同一条流(与运行时同源)。

回调 `on_chunk` 在 Matrix 内部线程触发,内部状态用锁保护;`snapshot` 供 aiohttp
WS handler(另一线程)读取。
"""

import struct
import threading
import time

import numpy as np

# FFT 窗口:最近 N 采样。2048 @44100 ≈ 46ms,足够解析低频又不至于太糊。
_FFT_WINDOW = 2048
# 超过这个时间没收到新 chunk 就认为音频源掉线(前端显示「等待 audio_capture」)。
_STALE_SEC = 0.6


class AudioBus:
    def __init__(self, sample_rate: int = 44100, channels: int = 1, n_bins: int = 48) -> None:
        self._sr = int(sample_rate)
        self._ch = max(1, int(channels))
        self._n_bins = int(n_bins)

        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)
        self._rms = 0.0
        self._bins = [0.0] * self._n_bins
        self._last_ts = 0.0

        # 频段边界:对数分布的 rfft bin 索引(低频窄、高频宽,更接近听感)。
        n_spec = _FFT_WINDOW // 2 + 1
        self._edges = np.unique(
            np.geomspace(1, n_spec - 1, self._n_bins + 1).astype(int)
        )

        # -- 录音累积器(enroll 用) --
        self._rec_lock = threading.Lock()
        self._recording = False
        self._rec_frames: list[np.ndarray] = []

    # -- 总线回调 --------------------------------------------------------------

    def on_chunk(self, payload: bytes) -> None:
        # 总线帧格式(见 miniaudio_capture.pack_chunk):
        # [4B meta_json_len(uint32 BE)] [meta_json(UTF-8)] [pcm(int16 LE)]。
        # 直接 frombuffer 整个 payload 会因头部字节导致长度非偶数报错。
        if not payload or len(payload) < 4:
            return
        meta_len = struct.unpack(">I", payload[:4])[0]
        pcm = payload[4 + meta_len:]
        if not pcm:
            return
        samples = np.frombuffer(pcm, dtype=np.int16)
        if self._ch > 1:
            samples = samples.reshape(-1, self._ch).mean(axis=1).astype(np.int16)

        # 录音:攒原始 int16(保真,重采样留给 stop 后统一做)。
        with self._rec_lock:
            if self._recording:
                self._rec_frames.append(samples.copy())

        self._update_envelope(samples.astype(np.float32) / 32768.0)

    def _update_envelope(self, win_new: np.ndarray) -> None:
        with self._lock:
            buf = np.concatenate([self._buf, win_new])
            if buf.size > _FFT_WINDOW:
                buf = buf[-_FFT_WINDOW:]
            self._buf = buf
            self._rms = float(np.sqrt(np.mean(buf**2))) if buf.size else 0.0
            self._bins = self._compute_bins(buf)
            self._last_ts = time.time()

    def _compute_bins(self, buf: np.ndarray) -> list[float]:
        if buf.size < 64:
            return [0.0] * self._n_bins
        w = buf * np.hanning(buf.size)
        spec = np.abs(np.fft.rfft(w, n=_FFT_WINDOW))
        out: list[float] = []
        for i in range(self._n_bins):
            lo = self._edges[min(i, len(self._edges) - 1)]
            hi = self._edges[min(i + 1, len(self._edges) - 1)]
            seg = spec[lo:hi] if hi > lo else spec[lo:lo + 1]
            mag = float(seg.mean()) if seg.size else 0.0
            # 对数压缩 + 归一,拿到 0~1 附近好画的值。经验系数,前端再平滑。
            out.append(float(np.log1p(mag) / 6.0))
        return out

    # -- 供前端读取 ------------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            stale = (time.time() - self._last_ts) > _STALE_SEC
            if stale:
                return {"active": False, "rms": 0.0, "bins": [0.0] * self._n_bins}
            return {"active": True, "rms": self._rms, "bins": list(self._bins)}

    # -- 录音累积器(enroll 用) ------------------------------------------------

    def start_recording(self) -> None:
        with self._rec_lock:
            self._rec_frames = []
            self._recording = True

    def stop_recording(self) -> np.ndarray:
        """结束录音,返回攒到的 int16 单声道 PCM(@ self._sr);没录到返回空数组。"""
        with self._rec_lock:
            self._recording = False
            frames = self._rec_frames
            self._rec_frames = []
        if not frames:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(frames).astype(np.int16)

    @property
    def sample_rate(self) -> int:
        return self._sr
