"""ASR 识别提示热词配置(listener app 自管)。

2026-07-20 hearing-app-migration 步骤4 从 hearing 框架 policy/config.py 抽出,
随 asr_hotwords.yml 一起迁入 listener app configs/。conf_name 去掉 hearing/ 前缀,
yml 走 cell_workspace 自管(参考 ListenerConfig/FunASRConfig)。

人名不进本表——PersonRegistry 有独立注册来源,listener main.py 启动时合并。
"""
from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from ghoshell_common.helpers import yaml_pretty_dump
from ghoshell_moss.contracts.configs import ConfigType

__all__ = ["AsrHotwordsConfig"]


class AsrHotwordsConfig(ConfigType):
    """ASR 识别提示热词(§6.2)。降专名/术语误识别;人名不进本表。

    YAML 顶层 key=分类, value=该分类热词列表,不设外层容器 key。
    消费方通过 flat_words 获取合并后的扁平列表。
    """

    categories: dict[str, list[str]] = Field(
        default_factory=dict,
        description="分类组织的热词(key=类别, value=热词列表)。",
    )

    @model_validator(mode="before")
    @classmethod
    def _wrap_categories(cls, data: Any) -> Any:
        """ConfigStore 直传 YAML 顶层 dict,包进 categories 字段。"""
        if isinstance(data, dict) and "categories" not in data:
            return {"categories": data}
        return data

    @property
    def flat_words(self) -> list[str]:
        """合并所有分类热词为扁平列表,去重保序。"""
        return list(dict.fromkeys(w for ws in self.categories.values() for w in ws))

    def to_yaml(self) -> str:
        return yaml_pretty_dump(self.categories)

    @classmethod
    def conf_name(cls) -> str:
        return "asr_hotwords"
