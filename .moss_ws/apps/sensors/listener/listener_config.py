"""Listener 部署级开关: 通道/后端/声纹归属超时/闸门初始态。

替代原 framework.audio.voice_setup:VoiceSetupConfig(Phase 3 迁入)。
所有字段读 apps/sensors/listener/configs/listener.yml(cell_workspace),无 env 旁路——
临时调试改 yml 或 matrix.configs。
"""
from typing import Literal

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class ListenerConfig(ConfigType):
    """Listener 私有部署配置。

    读 apps/sensors/listener/configs/listener.yml(cell_workspace)。无 env 旁路,改 yml 即改行为。
    """

    ambient_channel: bool = Field(
        default=False,
        description="是否有 ambient 通道(原 reachy_present)。true=双通道识别(primary + ambient); false=只跑 primary。",
    )
    asr_backend: str = Field(
        default="funasr",
        description="ASR 后端: funasr(5090 流式 WS) / volcengine(需 VOLCENGINE_BM_ASR*)。",
    )
    attribution_timeout: float = Field(
        default=0.5,
        description="ECAPA 声纹归属超时(秒)。超时退回 unknown, 不阻塞 SpeechTopic 发布。",
    )
    mic_mode: Literal["ptt", "always_open"] = Field(
        default="ptt",
        description="麦克风闸门初始形态: ptt=启动静音按住说话(隐私安全默认); always_open=启动即开麦。"
        "闸门归 listener 持有(软件静音), 双轨过渡期 audio_capture 也读此字段初始化旧闸门。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "listener"

    def roles(self) -> list[str]:
        return ["primary", "ambient"] if self.ambient_channel else ["primary"]
