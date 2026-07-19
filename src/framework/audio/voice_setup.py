"""语音链路部署开关 —— 改 .moss_ws/configs/voice_setup.yml 即切换, 不必动 env/代码。"""
from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class VoiceSetupConfig(ConfigType):
    """语音链路部署开关: 有无机器人 / 用哪个 ASR / TTS 门控。

    现仅 listener 读它 (matrix.configs)。audio_capture 恒只采 primary
    (议题2 纯化), 不再读本配置; 采集层私有开关在 hearing/capture.yml
    (framework.hearing.capture.config:CaptureConfig, 阶段2)。
    reachy_present 实质是 listener "要不要跑 ambient 识别 pipeline"的开关,
    阶段3 listener 重写时随 asr_backend/tts_gate 一起迁入 recognize 私有配置。
    """

    reachy_present: bool = Field(
        default=False,
        description="有没有 Reachy Mini。true=双通道(primary 私有麦 + ambient 板载); false=只跑 primary。",
    )
    asr_backend: str = Field(
        default="funasr",
        description="ASR 后端: funasr(5090 流式 WS) / volcengine(需 VOLCENGINE_BM_ASR_*) / qwen(离线)。",
    )
    tts_gate: bool = Field(
        default=False,
        description="TTS 播放时是否屏蔽麦克风。false=播放中也听(能喊「停下」); 回声严重设 true。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "voice_setup"

    def roles(self) -> str:
        return "primary,ambient" if self.reachy_present else "primary"
