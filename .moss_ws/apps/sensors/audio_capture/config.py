"""capture 层部署配置 — apps/sensors/audio_capture/configs/capture.yml(cell_workspace)。

采集开关全部走 configstore,不设 env 开关(2026-07-19 用户裁决:原
MIC_MODE / MIC_KEY_HOTKEYS / AUDIO_CAPTURE_SOURCE / AUDIO_CAPTURE_DEVICE /
VPIO_TOOL_BIN 等 env 覆盖机制整体退役)。改文件即切换。

本进程恒只采 Mac 本地麦(source_name="mac"), source 切换只选物理实现(vpio/miniaudio)。
listener 侧由 listener.yml `sources` 列表声明要订阅哪些源。
`mic_mode` 原属 capture 层(闸门在采集源头),mic-key-retirement 后闸门
移入 listener(软件静音),`mic_mode` 随之迁入 ListenerConfig。
"""
from typing import Literal

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType

__all__ = ["CaptureConfig"]


class CaptureConfig(ConfigType):
    """hearing capture 进程的部署开关:用什么源 / 什么设备。"""

    source: Literal["miniaudio", "vpio"] = Field(
        default="vpio",
        description="primary 采集源: vpio=macOS 系统级回声消除(内置麦+扬声器自由对话, "
        "设备走系统默认输入, 忽略 device, Mac 部署默认); miniaudio=外设麦直采(按 device 选)。",
    )
    device: str = Field(
        default="insta360 mic air rx",
        description="miniaudio 源的设备名(子串匹配, 大小写不敏感)。电脑内置麦填 macbook。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "capture"
