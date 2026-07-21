"""Listener 部署级开关: 订阅源列表/后端/声纹归属超时/闸门初始态。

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

    sources: list[str] = Field(
        default=["mac"],
        description="订阅的音频源列表,每个源对应 audio/pcm/{source} 流。"
        "如 [\"mac\"] 只本地麦, [\"mac\", \"reachy_mini\"] 双源部署。",
    )
    asr_backend: str = Field(
        default="volcengine",
        description="ASR 后端: funasr(5090 流式 WS) / volcengine(需 VOLCENGINE_BM_ASR*)。",
    )
    attribution_timeout: float = Field(
        default=0.5,
        description="ECAPA 声纹归属超时(秒)。超时退回 unknown, 不阻塞 SpeechTopic 发布。",
    )
    stale_seconds: float = Field(
        default=3.0,
        description="UtteranceSignal stale 超时(秒)。超过此窗口的信号被 mindflow 丢弃。",
    )
    silence_timeout: float = Field(
        default=5.0,
        description="静音防丢失兜底(秒)。持续静音超此阈值强制结束当前 utterance。",
    )
    deliberate_mode: Literal["ptt", "always_open", "free_talk"] = Field(
        default="ptt",
        description="deliberate 判定模式: ptt=启动静音按住说话(隐私安全默认); "
        "always_open=启动即开麦(所有语音标记 deliberate); "
        "free_talk=声纹判定 deliberate(终局,步骤5落地)。"
        "闸门归 listener 持有, gate.is_open 写 UtteranceSignal.deliberate 标签。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "listener"
