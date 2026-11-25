from __future__ import annotations

from typing import Literal

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class VisionSettings(ConfigType):
    """Vision pipeline configuration."""

    @classmethod
    def conf_name(cls) -> str:
        return "vision"

    enabled: bool = Field(description="Whether to enable the vision pipeline", default=True)
    head_tracking: Literal["auto", "local", "external", "off"] = Field(
        description=(
            "Who computes face tracking. "
            "auto = external visual servo when vision_infer is reachable, otherwise local face boxes; "
            "local = local face tracking with the SDK YuNet detector, no identity recognition; "
            "external = vision_infer detection and optional identity recognition; "
            "off = neither is enabled. "
        ),
        default="auto",
    )
    endpoint: str = Field(
        description="vision_infer HTTP endpoint URL",
        default="http://127.0.0.1:19876",
    )
    capture_fps: float = Field(description="Camera frame capture rate (Hz); higher is more real-time", default=30.0)
    detect_fps: float = Field(description="Vision detection rate (Hz); lower saves compute", default=5.0)
    stream_port: int = Field(description="MJPEG vision stream port", default=8088)
