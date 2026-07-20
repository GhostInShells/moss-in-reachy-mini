"""Listener 部署级开关: 通道/后端/声纹归属超时。

替代原 framework.audio.voice_setup:VoiceSetupConfig(Phase 3 迁入)。
所有字段读 configs/hearing/listener.yml,无 env 旁路——临时调试改 yml 或 matrix.configs。
"""
from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class ListenerConfig(ConfigType):
    """Listener 私有部署配置。

    读 .moss_ws/configs/hearing/listener.yml。无 env 旁路,改 yml 即改行为。
    """

    ambient_channel: bool = Field(
        default=False,
        description="是否有 ambient 通道(原 reachy_present)。true=双通道识别(primary + ambient); false=只跑 primary。",
    )
    asr_backend: str = Field(
        default="funasr",
        description="ASR 后端: funasr(5090 流式 WS) / volcengine(需 VOLCENGINE_BM_ASR_*)。",
    )
    attribution_timeout: float = Field(
        default=0.5,
        description="ECAPA 声纹归属超时(秒)。超时退回 unknown, 不阻塞 SpeechTopic 发布。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "hearing/listener"

    def roles(self) -> list[str]:
        return ["primary", "ambient"] if self.ambient_channel else ["primary"]
