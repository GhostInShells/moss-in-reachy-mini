"""audio_capture app — 装配 primary 源,持续发 PCM(库代码在 framework.hearing.capture)。

议题2 纯化(audio-stream-contract.md 结论①):本进程只管电脑本地外设,
**恒只采 primary 一路**,不读 role 拓扑。瑞奇板载麦(ambient)发布权归
host cell(机体连接唯一持有者,机器人在不在它自己最清楚),本进程不
import reachy_mini。listener 订 audio/pcm/{role} 流,不关心发布者。

mic-key-retirement 后纯化为采集层:持续发 PCM(不管订阅者),AEC(VPIO)
持续运行不断。按键三态闸门(常开/静音/PTT)移入 listener(软件静音),
本进程不再持闸门。

进程装配(Matrix 入口、配置读取)留在本文件——Matrix 依赖不进 hearing 库
(2026-07-19 用户裁决)。

配置:configs/capture.yml(source / device),经 cell_workspace 读。
采集开关全走 configstore, 无 env 开关
(2026-07-19 用户裁决);改文件即切换。
"""
import asyncio
import logging

from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.core.blueprint.matrix import Matrix

from framework.audio import AudioRole, RoleAudioTransport
from framework.hearing.capture.config import CaptureConfig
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

    cfg_store = YamlConfigStore(matrix.cell_workspace.configs())
    capture = cfg_store.get_or_create(CaptureConfig())

    transport = RoleAudioTransport(matrix=matrix, role=AudioRole.PRIMARY)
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
        if source is not None:
            await source.stop()
        logger.info("Audio capture app stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
