"""Groove screen configuration. The port and the toggle are things a deployment might
want to adjust, so they go through configs rather than code constants (the same rule as
``vision.stream_port``; only window-shape values that nobody would adjust stay as code
constants).
"""

from __future__ import annotations

from ghoshell_moss.contracts.configs import ConfigType
from pydantic import Field


class MusicVisualSettings(ConfigType):
    """Music groove screen (a read-only page exposed by reachy_mini to the webview)."""

    @classmethod
    def conf_name(cls) -> str:
        return "music_visual"

    enabled: bool = Field(description="Whether to start the groove screen HTTP service", default=True)
    port: int = Field(description="Groove screen port (avoid vision's 8088)", default=8090)
    host: str = Field(description="Listen address; 127.0.0.1 is enough for a same-host webview", default="0.0.0.0")
