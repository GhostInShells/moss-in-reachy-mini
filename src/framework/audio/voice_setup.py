"""语音链路部署开关 —— 改 .moss_ws/configs/voice_setup.yml 即切换, 不必动 env/代码。"""
from typing import Literal

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class VoiceSetupConfig(ConfigType):
    """语音链路部署开关: 有无机器人 / 用什么麦 / 用哪个 ASR / TTS 门控。

    audio_capture 与 listener 两个 app 启动时都读它 (matrix.configs)。
    同名 env (LISTENER_ROLES / AUDIO_CAPTURE_ROLES / REACHY_AUDIO_DEVICE_* /
    LISTENER_ASR_BACKEND / LISTENER_DISABLE_TTS_GATE) 仍可临时覆盖, 优先于本文件。
    """

    reachy_present: bool = Field(
        default=False,
        description="有没有 Reachy Mini。true=双通道(primary 私有麦 + ambient 板载); false=只跑 primary。",
    )
    mic_device: str = Field(
        default="insta360 mic air rx",
        description="primary 私有麦设备名(子串匹配, 大小写不敏感)。电脑内置麦填 macbook。",
    )
    asr_backend: str = Field(
        default="funasr",
        description="ASR 后端: funasr(5090 流式 WS) / volcengine(需 VOLCENGINE_BM_ASR_*) / qwen(离线)。",
    )
    tts_gate: bool = Field(
        default=False,
        description="TTS 播放时是否屏蔽麦克风。false=播放中也听(能喊「停下」); 回声严重设 true。",
    )
    mic_mode: Literal["ptt", "always_open"] = Field(
        default="ptt",
        description="麦克风初始形态: ptt=启动静音按住说话(隐私安全默认); always_open=启动即开麦。"
        "部署有无按键由本字段显式声明, 不做运行时推断。env MIC_MODE 可临时覆盖。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "voice_setup"

    def roles(self) -> str:
        return "primary,ambient" if self.reachy_present else "primary"
