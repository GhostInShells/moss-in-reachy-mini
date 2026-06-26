from MOSS.manifests.configs import *  # noqa: F403
from ghoshell_moss.host.providers.tts_service_provider import TTSManagerConfig
from ghoshell_moss.host.speech.volcengine_tts import VolcengineTTSConf

tts_manager = TTSManagerConfig(
    volcengine_stream_tts_model_config=VolcengineTTSConf(
        default_speaker="爽朗少年"
    )
)
