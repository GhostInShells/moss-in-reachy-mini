"""token 计数工具测试（T1）: tiktoken o200k_base 优先 + 字符启发式兜底。

tiktoken 是软依赖——测试在有无它的环境都绿：count_tokens 与启发式在容差内，
降级路径用 monkeypatch 编码器为 None 确定性触发。
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from framework.apps.memory import token_count
from framework.apps.memory.token_count import count_tokens, heuristic_count


def test_empty_string_counts_zero():
    assert count_tokens("") == 0
    assert heuristic_count("") == 0
    assert heuristic_count("   \n  ") == 0


def test_ascii_roughly_proportional():
    # ~4 字符/token：计数为正、随长度增长、约等于 chars/4。
    assert count_tokens("hello world") > 0
    short = count_tokens("a" * 20)
    long = count_tokens("a" * 200)
    assert long > short
    assert 4 <= long <= 200


def test_chinese_one_token_per_char():
    # 中文 1 字 ≈ 1 token（启发式严格；tiktoken 常见字合并后只会更少）。
    assert heuristic_count("你好，世界。") == 6
    assert count_tokens("你好，世界。") > 0


def test_mixed_chinese_english_within_tolerance():
    text = "你好 world，今天天气 123 great! " * 10
    tokens = count_tokens(text)
    approx = heuristic_count(text)
    assert tokens > 0
    # 容差 3x——启发式保守（宁高），tiktoken 只会接近或更低。
    assert approx * 0.3 <= tokens <= approx * 3.0


def test_fallback_when_tiktoken_unavailable(monkeypatch):
    monkeypatch.setattr(token_count, "_tiktoken_encode", lambda: None)
    text = "你好 world 混合 mixed text 测试"
    assert count_tokens(text) == heuristic_count(text)
    assert count_tokens(text) > 0


def test_monotonic_with_content():
    # 更多内容 → 计数不减少（同样的前缀）。
    base = "今天我们在讨论 memento history compaction 的 token 预算方案。"
    assert count_tokens(base) <= count_tokens(base + base)
