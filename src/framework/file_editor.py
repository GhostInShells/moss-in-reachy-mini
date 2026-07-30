"""独立文件编辑核心类 —— read-before-write + 乐观锁 + append。

不依赖 MOSS 框架。moshi 直接 import，在 load_course 时构建实例。
路径穿越防护、SEARCH/REPLACE 解析复用 framework.channels.text_edit。
"""

from pathlib import Path

from framework.channels.text_edit import (
    FileEditError,
    match_sections,
    parse_search_replace_block,
)

__all__ = ["FileEditError", "FileEditor", "StaleFileError"]


class StaleFileError(FileEditError):
    """乐观锁冲突：read 后文件被外部修改（mtime 不匹配）。"""


class FileEditor:
    """课程文件编辑器，带乐观锁保护。

    在 load_course 时构建实例，_default_startup 时清空。
    _last_read 随实例销毁，新课程新实例。
    """

    def __init__(self, root: Path):
        self._root = root.resolve()
        self._last_read: dict[str, float] = {}

    # ── 公开方法 ──────────────────────────────────────────────────────────

    def read(self, name: str) -> str:
        """读取文件全文并记录 mtime，供后续 edit/append 乐观锁校验。"""
        f = self._resolve(name)
        if not f.is_file():
            raise FileEditError(f"文件 {name} 不存在。")
        text = f.read_text(encoding="utf-8")
        self._last_read[name] = f.stat().st_mtime
        return text

    def edit(self, name: str, text__: str) -> str:
        """SEARCH/REPLACE 局部替换，写前做乐观锁检查。

        Returns:
            替换位置所在的节标题（全文无标题时为「文首」），供成功回执播报。

        Raises:
            StaleFileError: read 后文件被外部修改。
            FileEditError: SEARCH 解析/匹配失败、文件不存在、路径越界。
        """
        f = self._resolve(name)
        if not f.is_file():
            raise FileEditError(f"文件 {name} 不存在。")
        self._check_lock(name, f)
        old_text, new_text = parse_search_replace_block(text__)
        text = f.read_text(encoding="utf-8")
        hits = match_sections(text, old_text)
        if not hits:
            raise FileEditError(
                f"SEARCH 未命中——old_text 在 {name} 中找到 0 处。"
                "请用 read_file 重新读取文件，从返回内容中逐字复制 SEARCH 段。"
            )
        if len(hits) > 1:
            loc = "、".join(f"## {t}" if t != "文首" else t for t in hits)
            raise FileEditError(
                f"old_text 出现 {len(hits)} 处（位于：{loc}）。"
                "请扩大引用范围（多带前后各一行）使其唯一。"
            )
        f.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        self._last_read[name] = f.stat().st_mtime
        return hits[0]

    def append(self, name: str, text: str) -> None:
        """文件末尾追加内容，写前做乐观锁检查。

        Raises:
            StaleFileError: read 后文件被外部修改。
            FileEditError: 文件不存在、路径越界。
        """
        f = self._resolve(name)
        if not f.is_file():
            raise FileEditError(f"文件 {name} 不存在。")
        self._check_lock(name, f)
        with f.open("a", encoding="utf-8") as fh:
            fh.write(text)
        self._last_read[name] = f.stat().st_mtime

    def write(self, name: str, content: str) -> None:
        """整写覆盖，不加乐观锁。"""
        f = self._resolve(name)
        f.write_text(content, encoding="utf-8")

    # ── 内部 ──────────────────────────────────────────────────────────────

    def _resolve(self, name: str) -> Path:
        target = (self._root / name).resolve()
        try:
            target.relative_to(self._root)
        except ValueError:
            raise FileEditError(f"文件名越界（超出当前课程目录）：'{name}'。")
        return target

    def _check_lock(self, name: str, f: Path) -> None:
        if name in self._last_read:
            current_mtime = f.stat().st_mtime
            if current_mtime != self._last_read[name]:
                raise StaleFileError(
                    f"文件 {name} 在 read 后被外部修改。"
                    "请用 read_file 重新读取后再编辑。"
                )
