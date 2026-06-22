---
title: WiFi Reachy Mini Audio Input
status: completed
priority: P1
created: 2026-06-17
updated: '2026-06-19'
status_note: 已实现 audio_capture 自动选择 Reachy Mini WebRTC 麦克风并在失败时回退本地 miniaudio。
depends: []
milestone:
description: >-
  When Reachy Mini is connected via WiFi, route microphone capture through
  the robot's onboard mic (with echo cancellation) instead of the Mac's
  built-in microphone, so ASR gets clean voice input.
---

# WiFi Reachy Mini Audio Input

## Motivation

Reachy Mini 有两种连接方式：

- **Lite / USB 直连**：Mac 通过 USB 直接识别机器人的麦克风，PyAudio 抓取，工作正常。
- **WiFi 连接**：机器人通过 `reachy-mini.local` 或 IP 连接，Mac 和机器人之间只有网络。**此时 ASR 用的是 Mac 本机麦克风，质量差且没有回声消除。**

WiFi 版机器人的守护进程（daemon）通过 WebRTC 双向传输音频——输出方向已经能把 TTS/音乐发到机器人喇叭，输入方向也能把机器人麦克风采集的音频发回 Mac。但目前输入方向没有对接，ASR 仍在用 PyAudio 抓 Mac 本地麦。

目标是：**WiFi 连接时，ASR 音频输入自动从 Mac 本地麦切换到机器人 WebRTC 音频流。**

## Design Index

| 文件 | 角色 |
|------|------|
| `src/moss_in_reachy_mini/audio/mic_hub.py` | `MicHub` — 当前硬编码 PyAudio，需支持可插拔音频源 |
| `.venv/.../reachy_mini/media/webrtc_client_gstreamer.py` | `GstWebRTCClient` — WebRTC 双向音频流（已有，不需改） |
| `.venv/.../reachy_mini/media/audio_gstreamer.py` | `AudioBase` — `start_recording()` / `get_audio_sample()` 接口 |
| `.venv/.../reachy_mini/media/media_manager.py` | `MediaManager` — `media_backend="webrtc"` 选择 |
| `framework/listener/configs.py` | `ListenerConfig` — ASR 音频输入配置 |
| `.moss_ws/.env` | `REACHY_AUDIO_HOST`（已加）|

## Key Decisions

### 1. MicHub 抽象化

当前 `MicHub` 的 `start()` 直接调 `pyaudio.PyAudio().open(...)`，没有扩展点。

**改为**：`MicHub` 接受一个 `AudioSource` 接口，默认 PyAudio，可切 WebRTC。

```python
class AudioSource(ABC):
    @abstractmethod
    def open(self) -> None: ...
    @abstractmethod
    def read(self, frames: int) -> bytes: ...
    @abstractmethod
    def close(self) -> None: ...

class MicHub:
    def __init__(self, *, source: AudioSource, ...):
        self._source = source
```

### 2. WebRTCAudioSource

新建，把 ReachyMini 的 WebRTC 音频流包装成 `AudioSource`：

```python
class WebRTCAudioSource(AudioSource):
    def __init__(self, mini: ReachyMini):
        self._mini = mini  # media_backend="webrtc"

    def open(self):
        self._mini.media.audio.start_recording()

    def read(self, frames: int) -> bytes:
        return self._mini.media.audio.get_audio_sample(frames)

    def close(self):
        self._mini.media.audio.stop_recording()
```

### 3. MicHubProvider 自动选择

```python
class MicHubProvider(Provider[MicHub]):
    def factory(self, con: IoCContainer) -> MicHub:
        wifi_host = os.environ.get("REACHY_AUDIO_HOST", "")
        if wifi_host:
            mini = ReachyMini(host=wifi_host, connection_mode="network",
                              media_backend="webrtc")
            source = WebRTCAudioSource(mini)
            return MicHub(source=source, rate=16000, channels=1, ...)
        # default: PyAudio
        return MicHub(source=PyAudioSource(...), ...)
```

### 4. GStreamer 依赖

WebRTC 音频流底层走 GStreamer pipeline，Mac 上需安装：

```bash
brew install gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad
```

GStreamer 不可用时自动回退 PyAudio + warning 日志。

## Implementation Notes

### 改动清单

| 文件 | 改动 | 复杂度 |
|------|------|--------|
| `src/moss_in_reachy_mini/audio/mic_hub.py` | `AudioSource` 抽象 + `MicHub` 接受 source；`MicHubProvider` 自动选择 | 🟡 |
| `src/moss_in_reachy_mini/audio/webrtc_source.py` | **新建** — `WebRTCAudioSource` | 🟡 |

### 不需要改的

- `channel.py` / `player.py` / `mixer.py` — 已有的 `REACHY_AUDIO_HOST` 音频输出路由不受影响
- ASR / Listener — 只消费 `MicHub`，不需要知道底层是 PyAudio 还是 WebRTC

## MVP 范围

| 能力 | MVP | 说明 |
|------|-----|------|
| `AudioSource` 抽象 | ✅ | |
| `WebRTCAudioSource` | ✅ | |
| `MicHubProvider` 按 `REACHY_AUDIO_HOST` 自动切源 | ✅ | |
| GStreamer 不可用时回退 PyAudio | ✅ | |

## Final Implementation

最终实现位于：

- `.moss_ws/apps/sensors/audio_capture/main.py`：自动探测 WiFi Reachy Mini，失败时回退 `MiniAudioCaptureSource`
- `src/moss_in_reachy_mini/audio/robot_audio_capture.py`：机器人 WebRTC 音频转换并发布到统一 AudioTransport
- `src/moss_in_reachy_mini/audio/mic_hub.py`：保留可插拔 AudioSource 抽象供其他输入链路复用

当前 Listener 无需感知底层来源，继续消费统一 PCM 流。远程 DoA 不属于本 feature，由 `spatial-listening` 的 WiFi 适配阶段负责。
