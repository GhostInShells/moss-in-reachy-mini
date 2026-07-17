"""Audio capture app — auto-selects miniaudio or Reachy Mini WebRTC source.

- WiFi Reachy Mini: captures from robot's onboard mic via WebRTC.
- USB/Lite Reachy Mini (or no robot): captures from local mic via miniaudio.

T2 双通道合并版: 一个进程内按 AUDIO_CAPTURE_ROLES(默认 "primary,ambient")跑多条
采集 pipeline —— primary=私有麦(本地 miniaudio), ambient=Reachy 板载麦(WebRTC)。
PCM 流与采集锁按 role 后缀隔离(audio/pcm/{role}), 与 listener 侧 role 对应。
AudioRuntimeTopic 无 role 标记, 双 pipeline 交错发布 —— 与合并前双进程行为一致。

契约② 麦克风闸门在本进程(mic_gate.py, 从 sensors/mic_key 迁入): primary 的
PCM 发布经 _GatedRoleAudioTransport 过闸, 静音 = audio/pcm/primary 断流。
初始态由 voice_setup.yml `mic_mode` 声明(env MIC_MODE 临时覆盖), ambient 不过闸。
"""
import asyncio
import logging
import os

import miniaudio
from dotenv import load_dotenv
from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.miniaudio_capture import MiniAudioCaptureSource

from framework.audio import AUDIO_ROLES, RoleAudioTransport, VoiceSetupConfig

from mic_gate import MicGate, run_stdin_reader, start_hotkeys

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

class _GatedRoleAudioTransport(RoleAudioTransport):
    """primary 专用: PCM 发布前过麦克风闸门。

    pub_pcm 在采集线程逐帧调用 —— gate.is_open 是 GIL 原子 bool 读, 无锁。
    静音 = 帧在源头丢弃, 总线上零流量("静音态无音频进系统"是物理事实)。
    """

    def __init__(self, *, matrix: Matrix, role: str, gate: MicGate):
        super().__init__(matrix=matrix, role=role)
        self._gate = gate

    def pub_pcm(self, chunk: bytes) -> None:
        if self._gate.is_open:
            super().pub_pcm(chunk)


def _parse_roles(default: str = "primary,ambient") -> list[str]:
    """解析本进程要跑的采集 role 列表。

    AUDIO_CAPTURE_ROLES(逗号分隔) > legacy AUDIO_CAPTURE_ROLE(单 role) >
    default(来自 voice_setup.yml 的 reachy_present)。
    解析结果为空(显式设了空串)退回 [""] = 传统单实例(audio/pcm 无后缀)。
    """
    raw = os.environ.get("AUDIO_CAPTURE_ROLES")
    if raw is None:
        raw = os.environ.get("AUDIO_CAPTURE_ROLE")
    if raw is None:
        raw = default
    roles: list[str] = []
    for part in raw.split(","):
        r = part.strip().lower()
        if r in roles:
            continue
        if r not in AUDIO_ROLES:
            raise ValueError(f"unknown audio capture role {r!r}, expected one of {AUDIO_ROLES}")
        if r:
            roles.append(r)
    return roles or [""]


async def main(matrix: Matrix) -> None:
    base_logger = matrix.logger or logging.getLogger("moss.audio_capture")
    base_logger.info("Audio capture app starting")

    setup = matrix.configs.get_or_create(VoiceSetupConfig())
    roles = _parse_roles(setup.roles())

    # 契约② 麦克风闸门 —— 每进程一份, 只挂在 primary 的 transport 上。
    mic_mode = os.environ.get("MIC_MODE", "").strip().lower() or setup.mic_mode
    gate = MicGate(matrix, base_logger, initial_open=(mic_mode == "always_open"))
    loop = asyncio.get_running_loop()
    gate_events: asyncio.Queue[str] = asyncio.Queue()

    def emit(cmd: str) -> None:
        # pynput 回调在自己的线程里, 必须线程安全地投递回事件循环。
        loop.call_soon_threadsafe(gate_events.put_nowait, cmd)

    async def _gate_loop() -> None:
        while True:
            gate.apply(await gate_events.get())

    hotkey_listeners = start_hotkeys(emit, base_logger)
    gate_tasks = [
        asyncio.create_task(_gate_loop()),
        asyncio.create_task(run_stdin_reader(emit, base_logger)),
    ]
    base_logger.info(
        "Mic gate: mode=%s, initial state=%s (gate %s) — "
        "ctrl+o/page_up=常开, ctrl+p/page_down=静音, hold right-Option=PTT, stdin o/m",
        mic_mode, gate.state, "open" if gate.is_open else "closed",
    )

    # 故障隔离: 每条 pipeline 各自 try/except, 一条起不来(如 Reachy WebRTC 探测失败)
    # 只降级不拖死其他 —— 保持合并前双进程互不牵连的语义。
    started: list = []
    for role in roles:
        logger = _RolePrefixLogger(base_logger, {"role": role}) if role else base_logger
        try:
            if role == "primary":
                transport = _GatedRoleAudioTransport(matrix=matrix, role=role, gate=gate)
            else:
                transport = RoleAudioTransport(matrix=matrix, role=role)
            if role:
                logger.info("Audio capture role=%s (stream audio/pcm/%s)", role, role)
            capture = await _create_capture_source(matrix, transport, AudioCaptureConfig(), logger, role, setup)
            await capture.start()
            logger.info("Audio capture started (device: %s)", capture.device_explain())
            started.append(capture)
        except Exception as e:
            logger.warning("Audio capture pipeline (role=%s) 启动失败, 跳过该通道: %s", role or "-", e)

    if not started:
        base_logger.error("Audio capture: 所有 pipeline 均未启动 (roles=%s)", roles)

    stop_event = asyncio.Event()

    try:
        await stop_event.wait()
    except asyncio.CancelledError:
        base_logger.info("Audio capture app cancelled, shutting down")
    except KeyboardInterrupt:
        pass
    finally:
        for task in gate_tasks:
            task.cancel()
        for listener in hotkey_listeners:
            listener.stop()
        await asyncio.gather(*(c.close() for c in started), return_exceptions=True)
        base_logger.info("Audio capture app stopped")


async def _create_capture_source(
    matrix: Matrix,
    transport: "RoleAudioTransport",
    config: AudioCaptureConfig,
    logger: logging.Logger,
    role: str = "",
    setup: VoiceSetupConfig | None = None,
):
    """Try Reachy Mini WebRTC first; fall back to miniaudio (local mic).

    T2 双通道下按 role 选物理源: primary=私有麦(本地 miniaudio, 强制 local),
    ambient=Reachy 板载麦(WebRTC)。env 用 role 后缀覆盖全局值。

    开箱即用: primary 缺省即 force_local + voice_setup.yml 的 mic_device
    (默认 Insta360 Mic Air, 团队标配私有麦), env 全空也能起; 显式设
    REACHY_AUDIO_FORCE_LOCAL_PRIMARY=0 可改回 WebRTC 探测。
    ambient 缺省仍走 WebRTC 探测 Reachy 板载麦, 不受影响。
    """

    # Allow explicit override via env var (for Lite/USB users).
    force_local_raw = _role_env("REACHY_AUDIO_FORCE_LOCAL", role).strip().lower()
    if not force_local_raw and role == "primary":
        force_local_raw = "1"
    force_local = force_local_raw in ("1", "true", "yes")
    device_pattern = _role_env("REACHY_AUDIO_DEVICE", role)
    if not device_pattern and role == "primary" and setup is not None:
        device_pattern = setup.mic_device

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