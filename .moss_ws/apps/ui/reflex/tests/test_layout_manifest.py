"""LAYOUT.md 清单体系纯离线单测。

覆盖:
1. parse_layout_md:frontmatter 解析、HTML 注释剥除;
2. manifest_for:class 互验(同目录 LAYOUT.md 不属于该类时拒认领);
3. layout_description:MD 正文优先、无 MD 回退 docstring;
4. catalog_line:层级0 目录行格式与回退;
5. home LAYOUT.md 一致性:name==目录名、class 可导入、
   正文中的 CTML 命令名 ⊆ build() 实际生成的命令面。
"""

import asyncio
import inspect
import re
from pathlib import Path

from viewkit.layouts.home import HomeLayout
from viewkit.layouts.media import MediaLayout
from viewkit.runtime.event_generator import build
from viewkit.runtime.manifest import (
    catalog_line,
    layout_summary,
    layout_description,
    manifest_for,
    parse_layout_md,
)

_HOME_DIR = Path(__file__).parent.parent / "viewkit" / "layouts" / "home"


# ── 1/2. 解析与归属 ──

def test_parse_home_layout_md():
    m = parse_layout_md(_HOME_DIR / "LAYOUT.md")
    assert m.name == "home"
    assert m.class_name == "HomeLayout"
    assert m.summary
    assert m.status == "stable"
    # HTML 注释(写作纪律)剥除,不进模型上下文
    assert "<!--" not in m.body
    assert "写作纪律" not in m.body
    assert m.body  # 正文非空


def test_parse_md_without_frontmatter(tmp_path):
    p = tmp_path / "LAYOUT.md"
    p.write_text("正文而已", encoding="utf-8")
    m = parse_layout_md(p)
    assert m.name == tmp_path.name  # 回退目录名
    assert m.status == "stable"
    assert m.body == "正文而已"


def test_manifest_ownership():
    # home 是目录式 layout,LAYOUT.md 归属成立
    m = manifest_for(HomeLayout)
    assert m is not None and m.name == "home"
    # media 是单文件 layout,module 目录是 layouts/ 本身 → 不得误认领
    assert manifest_for(MediaLayout) is None


# ── 3/4. 披露投影 ──

def test_layout_description_prefers_md():
    desc = layout_description(HomeLayout)
    m = parse_layout_md(_HOME_DIR / "LAYOUT.md")
    assert desc == m.body
    # 层级1 说明必须带完整 channel 路径的 CTML 示例
    assert "apps.ui_reflex:" in desc


def test_layout_description_fallback_docstring():
    assert layout_description(MediaLayout) == inspect.getdoc(MediaLayout)
    assert layout_description(MediaLayout)  # 回退非空


def test_catalog_line_formats():
    line = catalog_line(HomeLayout)
    m = parse_layout_md(_HOME_DIR / "LAYOUT.md")
    assert line == f"home (stable): {m.summary}"
    # 无 MD 回退: 短名 (stable): docstring 首行
    fallback = catalog_line(MediaLayout)
    assert fallback.startswith(f"{MediaLayout.name()} (stable):")


def test_layout_summary_is_bare_summary():
    """<states> 行内用纯 summary:已单列 name,故不含 name/status 前缀。"""
    m = parse_layout_md(_HOME_DIR / "LAYOUT.md")
    assert layout_summary(HomeLayout) == m.summary
    # catalog_line 带前缀,layout_summary 不带
    assert layout_summary(HomeLayout) in catalog_line(HomeLayout)
    assert not layout_summary(HomeLayout).startswith("home (")


# ── 5. LAYOUT.md ↔ 命令面一致性 ──

def test_home_md_commands_subset_of_build():
    """正文中出现的 <apps.ui_reflex:cmd .../> 命令名必须真实存在于 build() 命令面。"""
    m = parse_layout_md(_HOME_DIR / "LAYOUT.md")
    doc_cmds = set(re.findall(r"<apps\.ui_reflex:([a-z_]+)", m.body))
    assert doc_cmds, "LAYOUT.md 正文应包含 CTML 命令示例"

    comp = HomeLayout.create()
    state = build("home", comp.State, asyncio.Queue(), HomeLayout)
    real_cmds = set(state.own_commands())
    unknown = doc_cmds - real_cmds
    assert not unknown, f"LAYOUT.md 提及了不存在的命令: {unknown}(实际命令面: {sorted(real_cmds)})"


def test_home_md_name_matches_folder_and_class():
    m = parse_layout_md(_HOME_DIR / "LAYOUT.md")
    assert m.name == _HOME_DIR.name  # 短名 == 目录名
    assert m.class_name == HomeLayout.__name__
    assert HomeLayout.name() == m.name  # LayoutMixin 短名一致
