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

    asr_backend: str = Field(
        default="volcengine",
        description="ASR 后端: funasr(5090 流式 WS) / volcengine(需 VOLCENGINE_BM_ASR*)。",
    )
    attribution_timeout: float = Field(
        default=0.5,
        description="ECAPA 声纹归属超时(秒)。超时退回 unknown, 不阻塞 SpeechTopic 发布。",
    )
    stale_seconds: float = Field(
        default=30.0,
        description="HearingSignal stale 超时(秒)。环境音在此窗口内保留在 side-buffer，等待下个 deliberate turn 合并。",
    )
    silence_timeout: float = Field(
        default=5.0,
        description="静音防丢失兜底(秒)。持续静音超此阈值强制结束当前 utterance。",
    )
    onset_rms_threshold: float = Field(
        default=0.01,
        ge=0.0,
        description="能量 onset 归一化 RMS 阈值(0~1)。gate 开时 PCM 能量连续过阈即提前发 "
        "kind=started(不等首个带字 ASR partial, 兑现 started=物理开口事件的契约)。"
        "0=关闭, 回退到首 partial 才发 started。",
    )
    onset_min_ms: float = Field(
        default=60.0,
        ge=0.0,
        description="能量 onset 防抖: 连续过阈达此时长(毫秒)才触发, 低于阈值即重置累计。",
    )
    deliberate_mode: Literal["ptt", "always_open", "free_talk"] = Field(
        default="ptt",
        description="deliberate 判定模式: ptt=启动被动听/按住说话(隐私安全默认); "
        "always_open=启动即主动听(所有语音标记 deliberate); "
        "free_talk=声纹判定 deliberate(终局,步骤5落地)。"
        "闸门归 listener 持有, gate.is_open 写 HearingSignal.deliberate 标签。",
    )
    primary_source: str = Field(
        default="reachy_mini",
        description="多源并存时的主源(source_name)。主源正常读 gate，其他源强制 non-deliberate。"
        "可选: reachy_mini(机器人板载麦) / mac(Mac 本地麦)。单源时不生效。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "listener"
