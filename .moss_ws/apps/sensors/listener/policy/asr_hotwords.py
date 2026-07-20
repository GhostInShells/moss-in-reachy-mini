"""ASR 识别提示热词配置(listener app 自管)。

2026-07-20 hearing-app-migration 步骤4 从 framework/hearing/policy/config.py 抽出,
随 asr_hotwords.yml 一起迁入 listener app configs/。conf_name 去掉 hearing/ 前缀,
yml 走 cell_workspace 自管(参考 ListenerConfig/FunASRConfig)。

人名不进本表——PersonRegistry 有独立注册来源,listener main.py 启动时合并。
"""
from __future__ import annotations

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType

__all__ = ["AsrHotwordsConfig"]


class AsrHotwordsConfig(ConfigType):
    """ASR 识别提示热词(§6.2)。降专名/术语误识别;人名不进本表。"""

    words: list[str] = Field(
        default_factory=list,
        description="送 ASR 后端的识别提示;停止词表会在运行时单向并入。",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "asr_hotwords"
