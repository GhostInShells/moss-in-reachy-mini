from __future__ import annotations

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class VisionSettings(ConfigType):
    """视觉管线配置。"""

    @classmethod
    def conf_name(cls) -> str:
        return "vision"

    enabled: bool = Field(description="是否启用视觉管线", default=True)
    endpoint: str = Field(
        description="vision_infer HTTP endpoint URL",
        default="http://127.0.0.1:19876",
    )
    capture_fps: float = Field(description="相机取帧频率（Hz），越高越实时", default=30.0)
    detect_fps: float = Field(description="视觉检测频率（Hz），越低越省算力", default=5.0)
    debug_ui: bool = Field(description="MJPEG 调试视频流开关", default=False)
    debug_port: int = Field(description="MJPEG 调试视频流端口", default=8088)
