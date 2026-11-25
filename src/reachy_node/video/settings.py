from __future__ import annotations

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class VideoRecordSettings(ConfigType):
    """Settings for Reachy Mini video recording.

    Registered in MOSS.manifests.configs — resolved via ConfigStore at bootstrap.
    Env var overrides use ``$ENV_VAR`` syntax in default strings (ConfigType.resolve).
    """

    @classmethod
    def conf_name(cls) -> str:
        return "video_record"

    video_record_fps: int = Field(description="Frames per second", default=25)
    video_record_mic_enabled: bool = Field(description="Whether microphone recording is enabled", default=True)
    video_record_mic_rate: int = Field(description="Microphone sample rate in Hz", default=48000)
    video_record_mic_channels: int = Field(description="Number of microphone channels", default=1)
    video_record_mic_delay_ms: int = Field(
        description="Fixed mic delay compensation in ms (positive = shift audio earlier)",
        default=0,
    )

    video_record_x264_crf: int = Field(description="x264 Constant Rate Factor (lower = higher quality)", default=18)
    video_record_x264_preset: str = Field(
        description="x264 encoding preset (speed vs compression trade-off)", default="fast"
    )
    video_record_audio_bitrate_kbps: int = Field(description="Audio bitrate in kbps", default=256)

    video_record_scale: str = Field(description="Video scaling factor (empty string for no scaling)", default="")
    video_record_max_width: int = Field(description="Maximum video width in pixels (0 for no limit)", default=1280)
    video_record_max_height: int = Field(description="Maximum video height in pixels (0 for no limit)", default=0)

    video_record_keep_tmp: bool = Field(description="Whether to keep temporary files after recording", default=False)
