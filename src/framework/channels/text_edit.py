"""通用文本编辑机制 —— SEARCH/REPLACE 解析与节结构助手（app 无关）.

从 course 存储里抽出的纯文本编辑机制，零领域语义：任何 app 的文件编辑
channel 都可复用。course.py 反向 import 这里的符号（依赖方向：领域 → 通用）。

- ``FileEditError``：编辑校验失败，message 面向 AI，channel 层转 Observe 报错。
- ``parse_search_replace_block``：aider 风格 SEARCH/REPLACE 块解析。
- ``match_sections`` / ``section_titles``：``## `` 节结构助手，服务 edit 多匹配
  报错坐标与写后结构报告。
"""

import yaml

__all__ = [
    "FileEditError",
    "parse_search_replace_block",
    "section_titles",
    "match_sections",
]


class FileEditError(Exception):
    """文件编辑校验失败。message 面向 AI，channel 层直接转 Observe 报错。"""


def _split_frontmatter(text: str) -> tuple[dict, str]:
    """分离 YAML frontmatter 和 markdown body。"""
    text = text.strip()
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    return yaml.safe_load(parts[1]) or {}, parts[2].strip()


def section_titles(text: str) -> list[str]:
    """提取 ``## `` 节标题。

    纯显示助手：只服务写后报告与 edit 报错坐标，不进索引、不产生 id，
    零标题的文件完全合法（此时返回空列表）。
    """
    _, body = _split_frontmatter(text)
    return [ln[3:].strip() for ln in body.splitlines() if ln.startswith("## ")]


def match_sections(text: str, needle: str) -> list[str]:
    """返回 needle 在 text 中每处出现所在的节标题（非重叠计数，与 str.replace 对齐）。

    纯显示助手：edit 多匹配报错的坐标系。匹配位置在首个 ``## `` 标题之前
    （或全文无标题）时记为「文首」。needle 为空返回空列表。
    """
    if not needle:
        return []
    heads: list[tuple[int, str]] = []
    pos = 0
    for ln in text.splitlines(keepends=True):
        if ln.startswith("## "):
            heads.append((pos, ln[3:].strip()))
        pos += len(ln)
    out: list[str] = []
    start = 0
    while (idx := text.find(needle, start)) >= 0:
        title = "文首"
        for hpos, htitle in heads:
            if hpos <= idx:
                title = htitle
            else:
                break
        out.append(title)
        start = idx + len(needle)
    return out


_SEARCH_MARKER = "<<<<<<< SEARCH"
_DIVIDER = "======="
_REPLACE_MARKER = ">>>>>>> REPLACE"


def parse_search_replace_block(text: str) -> tuple[str, str]:
    """从 SEARCH/REPLACE 块中切出 (old_text, new_text)。

    格式（aider 标准，LLM 训练语料强先验）：:

        <<<<<<< SEARCH
        原文（逐字，含空行与标点）
        =======
        新文（逐字）
        >>>>>>> REPLACE

    三标记必须各占独立行。old_text 不能为空（无锚点编辑 = 不可校验意图）。
    标记不成对 / SEARCH 空 / 正文含标记均抛 FileEditError 并附可操作指引。
    """
    if not text:
        raise FileEditError("SEARCH/REPLACE 块为空。")
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")

    # 定位三个标记（必须各占独立行，行内无其他内容）
    search_at: int | None = None
    divider_at: int | None = None
    replace_at: int | None = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s == _SEARCH_MARKER:
            if search_at is not None:
                raise FileEditError(
                    "SEARCH/REPLACE 块含多个 <<<<<<< SEARCH 标记，请只保留一个。"
                )
            search_at = i
        elif s == _DIVIDER:
            if divider_at is not None:
                raise FileEditError(
                    "SEARCH/REPLACE 块含多个 ======= 分隔线，请只保留一个。"
                )
            divider_at = i
        elif s == _REPLACE_MARKER:
            if replace_at is not None:
                raise FileEditError(
                    "SEARCH/REPLACE 块含多个 >>>>>>> REPLACE 标记，请只保留一个。"
                )
            replace_at = i

    if search_at is None:
        raise FileEditError(
            "SEARCH/REPLACE 块缺少开标记 <<<<<<< SEARCH。"
            "格式：<<<<<<< SEARCH\\n原文\\n=======\\n新文\\n>>>>>>> REPLACE"
        )
    if divider_at is None:
        raise FileEditError(
            "SEARCH/REPLACE 块缺少分隔线 =======。"
            "格式：<<<<<<< SEARCH\\n原文\\n=======\\n新文\\n>>>>>>> REPLACE"
        )
    if replace_at is None:
        raise FileEditError(
            "SEARCH/REPLACE 块缺少闭标记 >>>>>>> REPLACE。"
            "格式：<<<<<<< SEARCH\\n原文\\n=======\\n新文\\n>>>>>>> REPLACE"
        )
    if not (search_at < divider_at < replace_at):
        raise FileEditError(
            "SEARCH/REPLACE 块标记顺序错误，应为"
            " <<<<<<< SEARCH → ======= → >>>>>>> REPLACE。"
        )

    old_text = "\n".join(lines[search_at + 1 : divider_at])
    new_text = "\n".join(lines[divider_at + 1 : replace_at])
    if not old_text:
        raise FileEditError(
            "SEARCH/REPLACE 块的 SEARCH 段为空——没有锚点，无法校验替换意图。"
            "请在 <<<<<<< SEARCH 和 ======= 之间填入要替换的原文（逐字复制）。"
        )
    return old_text, new_text
