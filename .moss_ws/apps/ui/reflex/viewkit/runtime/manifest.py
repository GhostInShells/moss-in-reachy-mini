"""LAYOUT.md 清单 —— layout 元信息的渐进式披露数据源。

每个 layout 目录可放一份 LAYOUT.md(yaml frontmatter + markdown 正文):
- frontmatter: name(短名=目录名)/ class(校验归属用,不给模型)/ summary / status;
- 正文: AI 向使用说明,进入该 layout 时作为 channel state description 注入。

两级披露:
- 层级0(常驻): catalog_line() → 所有 layout 的「name (status): summary」清单,
  挂在 channel instruction 里,模型不在该 layout 也能看到;
- 层级1(进入时): layout_description() → LAYOUT.md 正文,无 MD 回退类 docstring。

config 的 layouts 仍用完整 Python 类路径(加载与披露解耦);
LAYOUT.md 只负责给模型看的元信息,不承担加载配置。
"""

import inspect
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass(frozen=True)
class LayoutManifest:
    """一份 LAYOUT.md 的解析结果。class_name 仅供加载,不投影给模型。"""

    name: str
    class_name: str
    summary: str
    status: str
    body: str
    path: Path


def parse_layout_md(path: Path) -> LayoutManifest:
    """解析 LAYOUT.md: yaml frontmatter + 正文(HTML 注释剥除,不进上下文)。"""
    text = path.read_text(encoding="utf-8")
    meta: dict = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            meta = yaml.safe_load(parts[1]) or {}
            body = parts[2]
    body = _HTML_COMMENT_RE.sub("", body).strip()
    return LayoutManifest(
        name=str(meta.get("name", path.parent.name)),
        class_name=str(meta.get("class", "")),
        summary=str(meta.get("summary", "")),
        status=str(meta.get("status", "stable")),
        body=body,
        path=path,
    )


def manifest_for(layout_class: type) -> LayoutManifest | None:
    """找 layout 类同目录的 LAYOUT.md。

    单文件 layout(如 media.py)的 module 目录是 layouts/ 本身,那里若出现
    LAYOUT.md 并不属于它——用 frontmatter class 与类名互验,防止误认领。
    """
    module = inspect.getmodule(layout_class)
    if module is None or not getattr(module, "__file__", None):
        return None
    md_path = Path(module.__file__).parent / "LAYOUT.md"
    if not md_path.is_file():
        return None
    manifest = parse_layout_md(md_path)
    if manifest.class_name != layout_class.__name__:
        return None
    return manifest


def layout_description(layout_class: type) -> str:
    """层级1: channel state description。LAYOUT.md 正文优先,回退类 docstring。"""
    manifest = manifest_for(layout_class)
    if manifest is not None and manifest.body:
        return manifest.body
    return inspect.getdoc(layout_class) or ""


def layout_summary(layout_class: type) -> str:
    """层级0(<states> 行内): 纯 summary。<states> 已单列 name,故不带 name/status。

    无 LAYOUT.md 时回退类 docstring 首行。
    """
    manifest = manifest_for(layout_class)
    if manifest is not None and manifest.summary:
        return manifest.summary
    doc = inspect.getdoc(layout_class) or ""
    return doc.splitlines()[0].strip() if doc else ""


def catalog_line(layout_class: type) -> str:
    """层级0: 目录清单里的一行「name (status): summary」。

    无 LAYOUT.md 时回退「短名 (stable): docstring 首行」。
    """
    manifest = manifest_for(layout_class)
    if manifest is not None:
        return f"{manifest.name} ({manifest.status}): {manifest.summary}"
    doc = inspect.getdoc(layout_class) or ""
    first_line = doc.splitlines()[0].strip() if doc else ""
    return f"{layout_class.name()} (stable): {first_line}"
