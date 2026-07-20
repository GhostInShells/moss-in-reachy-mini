"""Listener 部署级开关: 通道/后端/门控。

替代原 framework.audio.voice_setup:VoiceSetupConfig。三字段现全部只影响 listener,
迁入本 app 私有配置; reachy_present 正名 ambient_channel。
"""
from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class ListenerConfig(ConfigType):
    """Listener 私有部署配置。

    读 .moss_ws/configs/hearing/listener.yml; 同名 env 仍可临时覆盖
    (LISTENER_ROLES / LISTENER_ASR_BACKEND / LISTENER_DISABLE_TTS_GATE)。
    """

    ambient_channel: bool = Field(
        default=False,
        description="是否有 ambient 通道(原 reachy_present)。true=双通道识别(primary + ambient); false=只跑 primary。",
    )
    asr_backend: str = Field(
        default="funasr",
        description="ASR 后端: funasr(5090 流式 WS) / volcengine(需 VOLCENGINE_BM_ASR_*)。",
    )
    tts_gate: bool = Field(
        default=False,
        description="TTS 播放时是否屏蔽麦克风。false=播放中也听(能喊「停下」); 回声严重设 true。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "hearing/listener"

    def roles(self) -> str:
        return "primary,ambient" if self.ambient_channel else "primary"
