"""ASR 热词数据守卫——校验随仓库发布的 configs/asr_hotwords.yml 本身。

2026-07-20 hearing-app-migration 步骤4 从 tests/hearing/policy/test_data_guards.py
拆出——AsrHotwordsConfig 守卫随 yml 迁入 listener app。
"""
from __future__ import annotations

from policy.asr_hotwords import AsrHotwordsConfig


class TestAsrHotwordsData:
    def test_asr_hotwords_nonempty(self, listener_configs):
        assert listener_configs.get(AsrHotwordsConfig).flat_words
