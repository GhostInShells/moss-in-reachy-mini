"""capture 层部署配置 — .moss_ws/configs/hearing/capture.yml。

采集开关全部走 configstore,不设 env 开关(2026-07-19 用户裁决:原
MIC_MODE / MIC_KEY_HOTKEYS / AUDIO_CAPTURE_SOURCE / AUDIO_CAPTURE_DEVICE /
VPIO_TOOL_BIN 等 env 覆盖机制整体退役)。改文件即切换。
本进程恒只采 primary(议题2 纯化),无 role 拓扑开关;`reachy_present`
(voice_setup.yml)是 listener 侧"要不要跑 ambient 识别"的开关,capture 不读。
"""
from typing import Literal

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType

__all__ = ["CaptureConfig"]


class CaptureConfig(ConfigType):
    """hearing capture 进程的部署开关:用什么源 / 什么设备 / 闸门初始态 / 热键。"""

    source: Literal["miniaudio", "vpio"] = Field(
        default="vpio",
        description="primary 采集源: vpio=macOS 系统级回声消除(内置麦+扬声器自由对话, "
        "设备走系统默认输入, 忽略 device, Mac 部署默认); miniaudio=外设麦直采(按 device 选)。",
    )
    device: str = Field(
        default="insta360 mic air rx",
        description="miniaudio 源的设备名(子串匹配, 大小写不敏感)。电脑内置麦填 macbook。",
    )
    mic_mode: Literal["ptt", "always_open"] = Field(
        default="ptt",
        description="麦克风初始形态: ptt=启动静音按住说话(隐私安全默认); always_open=启动即开麦。"
        "部署有无按键由本字段显式声明, 不做运行时推断。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "hearing/capture"
