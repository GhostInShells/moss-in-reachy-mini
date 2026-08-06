"""近似 token 计数，供 memory history 预算记账。

tiktoken o200k_base 优先（中英混合更准），不可用时降级到保守字符启发式——
不引入硬依赖，任何环境都能计数。误差无所谓（预算只管连贯性/成本，余量巨大）。

启发式规则（宁高勿低）：
- 东亚字符（CJK 表意/假名/谚文/全角/中文标点）：1 token/字；
- 其余非空白字符（拉丁/数字/符号）：约 4 字符/token；
- 空串计 0。
"""

import functools
from collections.abc import Callable

_CJK_RANGES = (
    (0x1100, 0x11FF),  # Hangul Jamo
    (0x3000, 0x303F),  # CJK 标点（含全角空格、句读）
    (0x3040, 0x30FF),  # 平假名 / 片假名
    (0x3400, 0x4DBF),  # CJK 扩展 A
    (0x4E00, 0x9FFF),  # CJK 统一表意
    (0xAC00, 0xD7AF),  # 谚文音节
    (0xF900, 0xFAFF),  # CJK 兼容表意
    (0xFF00, 0xFFEF),  # 全角形式
)

_ASCII_CHARS_PER_TOKEN = 4.0


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _CJK_RANGES)


def heuristic_count(text: str) -> int:
    """保守字符启发式计数——tiktoken 不可用时的兜底路径。"""
    cjk = 0
    other = 0
    for ch in text:
        if ch.isspace():
            continue
        if _is_cjk(ch):
            cjk += 1
        else:
            other += 1
    if not text.strip():
        return 0
    if other:
        return cjk + max(1, int(round(other / _ASCII_CHARS_PER_TOKEN)))
    return cjk


@functools.lru_cache(maxsize=1)
def _tiktoken_encode() -> Callable[[str], list[int]] | None:
    try:
        import tiktoken

        return tiktoken.get_encoding("o200k_base").encode
    except Exception:
        # 未安装/加载失败 → 退回启发式，绝不因计数工具破坏对话。
        return None


def count_tokens(text: str) -> int:
    """近似 token 计数：tiktoken o200k_base 优先，字符启发式兜底。"""
    encode = _tiktoken_encode()
    if encode is not None:
        return len(encode(text))
    return heuristic_count(text)
