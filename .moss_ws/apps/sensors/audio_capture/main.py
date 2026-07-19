"""audio_capture app — 装配 primary 源 + gate(库代码在 framework.hearing.capture)。

议题2 纯化(audio-stream-contract.md 结论①):本进程只管电脑本地外设,
**恒只采 primary 一路**,不读 role 拓扑。瑞奇板载麦(ambient)发布权归
host cell(机体连接唯一持有者,机器人在不在它自己最清楚),本进程不
import reachy_mini。listener 订 audio/pcm/{role} 流,不关心发布者。

进程装配(Matrix 入口、配置读取、热键/stdin 接线)留在本文件——
Matrix 依赖不进 hearing 库(2026-07-19 用户裁决)。

配置:.moss_ws/configs/hearing/capture.yml(source / device / mic_mode)。
采集开关全走 configstore, 无 env 开关
(2026-07-19 用户裁决);改文件即切换。
"""
import asyncio
import logging

from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.core.blueprint.matrix import Matrix

from framework.audio import AudioRole
from framework.hearing.capture.config import CaptureConfig
from framework.hearing.capture.gate import GatedRoleAudioTransport, MicGate, run_stdin_reader, start_hotkeys
from framework.hearing.capture.source import AudioSource
from framework.hearing.capture.sources.macos_vpio import VpioSource
from framework.hearing.capture.sources.miniaudio_source import MiniaudioMicSource


def _create_source(capture: CaptureConfig, logger: logging.Logger) -> AudioSource:
    if capture.source == "vpio":
        logger.info("capture source=vpio (macOS AEC, 系统默认输入)")
        return VpioSource()
    logger.info("capture source=miniaudio (device=%r)", capture.device)
    return MiniaudioMicSource(config=AudioCaptureConfig(), device_pattern=capture.device)


async def main(matrix: Matrix) -> None:
    logger = matrix.logger or logging.getLogger("moss.audio_capture")
    logger.info("Audio capture app starting")

    capture = matrix.configs.get_or_create(CaptureConfig())

    # 契约② 麦克风闸门 —— 挂在 primary 的 transport 上。
    gate = MicGate(
        matrix.session.topics.pub, logger,
        initial_open=(capture.mic_mode == "always_open"),
    )
    loop = asyncio.get_running_loop()
    gate_events: asyncio.Queue[str] = asyncio.Queue()

    def emit(cmd: str) -> None:
        # pynput 回调在自己的线程里, 必须线程安全地投递回事件循环。
        loop.call_soon_threadsafe(gate_events.put_nowait, cmd)

    async def _gate_loop() -> None:
        while True:
            gate.apply(await gate_events.get())

    hotkey_listeners = start_hotkeys(emit, logger)
    gate_tasks = [
        asyncio.create_task(_gate_loop()),
        asyncio.create_task(run_stdin_reader(emit, logger)),
    ]
    logger.info(
        "Mic gate: mode=%s, initial state=%s (gate %s) — "
        "F1/page_up=常开, F2/page_down=静音, hold right-Option=PTT, stdin o/m",
        capture.mic_mode, gate.state, "open" if gate.is_open else "closed",
    )

    transport = GatedRoleAudioTransport(matrix=matrix, role=AudioRole.PRIMARY, gate=gate)
    source: AudioSource | None = _create_source(capture, logger)
    try:
        await source.start(transport)
        logger.info("Audio capture started (primary, device: %s)", source.device_explain())
    except Exception:
        logger.exception("Audio capture 启动失败 (source=%s)", capture.source)
        source = None

    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        logger.info("Audio capture app cancelled, shutting down")
    except KeyboardInterrupt:
        pass
    finally:
        for task in gate_tasks:
            task.cancel()
        for listener in hotkey_listeners:
            listener.stop()
        if source is not None:
            await source.stop()
        logger.info("Audio capture app stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
