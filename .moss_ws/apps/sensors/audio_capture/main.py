"""Audio capture app — auto-selects miniaudio or Reachy Mini WebRTC source.

- WiFi Reachy Mini: captures from robot's onboard mic via WebRTC.
- USB/Lite Reachy Mini (or no robot): captures from local mic via miniaudio.
"""
import asyncio
import logging
import os

import miniaudio
from dotenv import load_dotenv
from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.miniaudio_capture import MiniAudioCaptureSource

from framework.audio import RoleAudioTransport

load_dotenv()

# 默认麦克风设备名(子串匹配,大小写不敏感)。Reachy Mini 的 USB 声卡。
# 用 REACHY_AUDIO_DEVICE 覆盖。
_DEFAULT_CAPTURE_DEVICE = "reachy mini audio"


class _RolePrefixLogger(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return f"[{self.extra['role']}] {msg}", kwargs


def _role_env(name: str, role: str) -> str:
    """role 后缀 env 覆盖全局: REACHY_AUDIO_DEVICE_PRIMARY > REACHY_AUDIO_DEVICE。

    T2 双通道两个实例各接不同物理源(primary=Mic Air 本地, ambient=Reachy 板载),
    设备/回退策略必须按 role 区分,全局值只作缺省。
    """
    if role:
        v = os.environ.get(f"{name}_{role.upper()}")
        if v is not None:
            return v
    return os.environ.get(name, "")


class _DeviceSelectingCaptureSource(MiniAudioCaptureSource):
    """按设备名显式选输入设备的 MiniAudioCaptureSource。

    框架自带的 _find_device 调了不存在的 miniaudio.Devices().capture(应为
    get_captures()),必然抛异常退回系统默认设备;默认 device_pattern 又是
    'blackhole' 虚拟声卡。结果是赌系统默认输入,设错就喂静音。这里用正确的
    get_captures() 枚举,按 REACHY_AUDIO_DEVICE(默认 reachy mini audio)选,
    显式 device_id + 格式打开,顺带避免 USB 麦克风冷启动吐静音。
    """

    def __init__(self, *, transport, config, device_pattern: str = ""):
        super().__init__(transport=transport, config=config)
        self._device_pattern = (device_pattern or _DEFAULT_CAPTURE_DEVICE).strip().lower()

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

async def main(matrix: Matrix) -> None:
    logger = matrix.logger or logging.getLogger("moss.audio_capture")
    logger.info("Audio capture app starting")

    # T2 双通道: primary/ambient 各起一个实例, PCM 流与采集锁按 role 后缀隔离。
    # 空 role = 传统单实例 (audio/pcm)。listener 侧 LISTENER_ROLE 必须一致。
    role = os.environ.get("AUDIO_CAPTURE_ROLE", "").strip().lower()
    transport = RoleAudioTransport(matrix=matrix, role=role)
    if role:
        logger.info("Audio capture role=%s (stream audio/pcm/%s)", role, role)
        # 四路进程共享 moss.log, 不带 role 前缀无法归属日志行
        logger = _RolePrefixLogger(logger, {"role": role})
    config = AudioCaptureConfig()

    # -- select capture source --------------------------------------------------
    capture = await _create_capture_source(matrix, transport, config, logger, role)

    await capture.start()
    logger.info("Audio capture app started (device: %s)", capture.device_explain())

    stop_event = asyncio.Event()

    try:
        await stop_event.wait()
    except asyncio.CancelledError:
        logger.info("Audio capture app cancelled, shutting down")
    except KeyboardInterrupt:
        pass
    finally:
        await capture.close()
        logger.info("Audio capture app stopped")


async def _create_capture_source(
    matrix: Matrix,
    transport: "RoleAudioTransport",
    config: AudioCaptureConfig,
    logger: logging.Logger,
    role: str = "",
):
    """Try Reachy Mini WebRTC first; fall back to miniaudio (local mic).

    T2 双通道下按 role 选物理源: primary=私有麦(本地 miniaudio, 强制 local),
    ambient=Reachy 板载麦(WebRTC)。env 用 role 后缀覆盖全局值。
    """

    # Allow explicit override via env var (for Lite/USB users).
    force_local = _role_env("REACHY_AUDIO_FORCE_LOCAL", role).strip().lower() in ("1", "true", "yes")
    device_pattern = _role_env("REACHY_AUDIO_DEVICE", role)

    if force_local:
        logger.info("Audio capture: force local → using miniaudio (role=%s, device=%r)", role or "-", device_pattern)
        return _DeviceSelectingCaptureSource(transport=transport, config=config, device_pattern=device_pattern)

    try:
        from reachy_mini import ReachyMini

        # Use explicit network mode — auto mode may be fooled by a daemon on
        # localhost and never try the WiFi robot.
        host = os.environ.get("REACHY_MINI_HOST", "reachy-mini.local")
        port = int(os.environ.get("REACHY_MINI_PORT", "8000"))

        logger.info(
            "Audio capture: trying network connection to %s:%s...",
            host, port,
        )
        mini = await asyncio.to_thread(
            lambda: ReachyMini(
                host=host,
                port=port,
                connection_mode="network",
                log_level="WARNING",
            )
        )
        logger.info(
            "Audio capture: Reachy Mini connected via %s (host=%s)",
            mini.connection_mode, mini.host,
        )

        from moss_in_reachy_mini.audio.robot_audio_capture import (
            ReachyMiniAudioCaptureSource,
        )
        # Robot WebRTC audio is ~16 kHz, but the listener hardcodes 44100.
        # The capture loop upsamples 16k→44.1k so the listener's resampler
        # (44.1k→16k) produces the correct result.  See robot_audio_capture.py.
        logger.info("Audio capture: WiFi robot → using WebRTC onboard mic")
        return ReachyMiniAudioCaptureSource(
            mini=mini, transport=transport, config=config,
        )

    except Exception as e:
        logger.warning("Audio capture: WiFi robot probe failed (%s) → miniaudio fallback", e)

    return _DeviceSelectingCaptureSource(transport=transport, config=config, device_pattern=device_pattern)


if __name__ == "__main__":
    Matrix.discover().run(main)