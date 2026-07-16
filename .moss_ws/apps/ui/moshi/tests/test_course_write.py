"""CourseResourceStorage 真链路测试：真组件 + 真磁盘（LocalStorage over tmp_path）。

不 mock 内部状态——storage 构造在真目录上，写→扫→读全走真实文件系统，
覆盖 SEARCH/REPLACE 解析、写前预检、bespoke 写门面、资源级 put/delete、
locator 回读。
"""

import pytest
from ghoshell_moss.contracts.workspace import LocalStorage

from framework.resources.course import (
    CourseResourceInfo,
    CourseResourceItem,
    CourseResourceStorage,
    CourseWriteError,
    match_sections,
    parse_search_replace_block,
    precheck_content,
    section_titles,
)


@pytest.fixture
def storage(tmp_path):
    """真 storage：LocalStorage 指向 tmp_path/moshi_courses，与生产构造路径一致。"""
    course_storage = LocalStorage(tmp_path).sub_storage("moshi_courses")
    st = CourseResourceStorage(course_storage)
    st.scan()
    return st


# ── parse_search_replace_block ──────────────────────────────────────────────


def test_parse_search_replace_normal():
    text = "<<<<<<< SEARCH\nold line\n=======\nnew line\n>>>>>>> REPLACE"
    old, new = parse_search_replace_block(text)
    assert old == "old line"
    assert new == "new line"


def test_parse_search_replace_multiline_and_insert():
    # 插入 = REPLACE 段含锚点 + 新内容
    text = "<<<<<<< SEARCH\nanchor\n=======\nanchor\nadded\n>>>>>>> REPLACE"
    old, new = parse_search_replace_block(text)
    assert old == "anchor"
    assert new == "anchor\nadded"


def test_parse_search_replace_delete():
    # 删除 = REPLACE 段为空
    text = "<<<<<<< SEARCH\ngone\n=======\n>>>>>>> REPLACE"
    old, new = parse_search_replace_block(text)
    assert old == "gone"
    assert new == ""


def test_parse_search_replace_empty():
    with pytest.raises(CourseWriteError, match="为空"):
        parse_search_replace_block("")


def test_parse_search_replace_missing_search():
    with pytest.raises(CourseWriteError, match="SEARCH"):
        parse_search_replace_block("=======\nnew\n>>>>>>> REPLACE")


def test_parse_search_replace_missing_divider():
    with pytest.raises(CourseWriteError, match="====="):
        parse_search_replace_block("<<<<<<< SEARCH\nold\n>>>>>>> REPLACE")


def test_parse_search_replace_missing_replace():
    with pytest.raises(CourseWriteError, match="REPLACE"):
        parse_search_replace_block("<<<<<<< SEARCH\nold\n=======\nnew")


def test_parse_search_replace_empty_search_section():
    with pytest.raises(CourseWriteError, match="SEARCH 段为空"):
        parse_search_replace_block("<<<<<<< SEARCH\n=======\nnew\n>>>>>>> REPLACE")


def test_parse_search_replace_wrong_order():
    text = "=======\n>>>>>>> REPLACE\nx\n<<<<<<< SEARCH"
    with pytest.raises(CourseWriteError, match="顺序"):
        parse_search_replace_block(text)


def test_parse_search_replace_duplicate_marker():
    text = "<<<<<<< SEARCH\na\n<<<<<<< SEARCH\n=======\nb\n>>>>>>> REPLACE"
    with pytest.raises(CourseWriteError, match="多个"):
        parse_search_replace_block(text)


# ── precheck_content ─────────────────────────────────────────────────────────


def test_precheck_free_content_ok():
    # 不以 --- 开头 → 内容完全自由
    precheck_content("01-all.md", "# title\n\nbody")


def test_precheck_unclosed_frontmatter():
    with pytest.raises(CourseWriteError, match="未闭合"):
        precheck_content("01-all.md", "---\ntitle: x\nbody without close")


def test_precheck_bad_yaml():
    with pytest.raises(CourseWriteError, match="YAML"):
        precheck_content("01-all.md", "---\ntitle: : :\n---\nbody")


def test_precheck_meta_requires_description():
    with pytest.raises(CourseWriteError, match="description"):
        precheck_content(".meta.md", "---\ntitle: x\n---\nbody")


def test_precheck_meta_with_description_ok():
    precheck_content(".meta.md", "---\ndescription: hi\n---\nbody")


# ── section_titles / match_sections ──────────────────────────────────────────


def test_section_titles():
    text = "---\ndescription: x\n---\n## 一\nbody\n## 二\nmore"
    assert section_titles(text) == ["一", "二"]


def test_section_titles_empty_is_legal():
    assert section_titles("just body, no headings") == []


def test_match_sections_locates_by_heading():
    text = "intro\n## 甲\nfoo target\n## 乙\nbar target"
    hits = match_sections(text, "target")
    assert hits == ["甲", "乙"]


def test_match_sections_before_first_heading():
    text = "target here\n## 甲\nbody"
    assert match_sections(text, "target") == ["文首"]


def test_match_sections_empty_needle():
    assert match_sections("anything", "") == []


# ── storage 端到端：create → scan → write → read → edit ──────────────────────


@pytest.mark.asyncio
async def test_create_course_scaffolds(storage):
    storage.create_course("demo", "一个演示课程")
    infos = await storage.list_infos()
    metas = [i for i in infos if not i.chapter_id]
    assert any(m.course_name == "demo" for m in metas)
    # 脚手架带草稿标记
    demo_meta = next(m for m in metas if m.course_name == "demo")
    assert "【备课中】" in demo_meta.description
    # 01-all.md 同生 → 有章节
    chaps = [i for i in infos if i.course_name == "demo" and i.chapter_id]
    assert len(chaps) == 1


@pytest.mark.asyncio
async def test_create_course_duplicate_name(storage):
    storage.create_course("dup", "描述甲")
    with pytest.raises(CourseWriteError, match="已存在"):
        storage.create_course("dup", "描述乙")


@pytest.mark.asyncio
async def test_create_course_duplicate_description(storage):
    storage.create_course("c1", "同一句描述")
    with pytest.raises(CourseWriteError, match="撞车"):
        storage.create_course("c2", "同一句描述")


def test_write_and_read_file(storage):
    storage.create_course("wr", "写读课程")
    storage.write_file("wr", "01-all.md", "# 章\n\n新正文")
    assert storage.read_file("wr", "01-all.md") == "# 章\n\n新正文"


def test_write_file_rejects_bad_filename(storage):
    storage.create_course("wr2", "白名单课程")
    with pytest.raises(CourseWriteError, match="白名单"):
        storage.write_file("wr2", "notes.txt", "x")


def test_write_file_rejects_missing_course(storage):
    with pytest.raises(CourseWriteError, match="不存在"):
        storage.write_file("nope", "01-all.md", "x")


def test_write_file_precheck_blocks_bad_meta(storage):
    storage.create_course("mc", "元课程")
    with pytest.raises(CourseWriteError, match="description"):
        storage.write_file("mc", ".meta.md", "---\ntitle: no desc\n---\nbody")


def test_edit_via_search_replace(storage):
    storage.create_course("ed", "编辑课程")
    storage.write_file("ed", "01-all.md", "# 章\n\n旧内容")
    text = storage.read_file("ed", "01-all.md")
    old, new = parse_search_replace_block(
        "<<<<<<< SEARCH\n旧内容\n=======\n新内容\n>>>>>>> REPLACE"
    )
    assert match_sections(text, old) == ["文首"]
    storage.write_file("ed", "01-all.md", text.replace(old, new, 1))
    assert "新内容" in storage.read_file("ed", "01-all.md")


def test_edit_no_hit(storage):
    storage.create_course("nh", "无命中课程")
    text = storage.read_file("nh", "01-all.md")
    assert match_sections(text, "不存在的原文") == []


# ── 资源级 put / delete / locator 回读 ───────────────────────────────────────


@pytest.mark.asyncio
async def test_put_creates_course(storage):
    info = CourseResourceInfo(path="putc/_meta", description="put 建课")
    item = CourseResourceItem(info, "---\ndescription: put 建课\n---\n知识背景")
    locator = await storage.put(item)
    assert "putc/_meta" in locator
    got = await storage.get("putc/_meta")
    assert got is not None
    assert "知识背景" in await got.get()


@pytest.mark.asyncio
async def test_put_rejects_bad_path(storage):
    info = CourseResourceInfo(path="badpath", description="x")
    item = CourseResourceItem(info, "---\ndescription: x\n---\nbody")
    with pytest.raises(CourseWriteError, match="非法 path"):
        await storage.put(item)


@pytest.mark.asyncio
async def test_delete_chapter(storage):
    storage.create_course("del", "删章课程")
    storage.write_file("del", "02-more.md", "# 二章\n\nbody")
    assert await storage.delete("del/02-more.md") is True
    assert await storage.get("del/02-more.md") is None
    # 课程主体还在
    assert await storage.get("del/_meta") is not None


@pytest.mark.asyncio
async def test_delete_meta_removes_course(storage):
    storage.create_course("gone", "整删课程")
    assert await storage.delete("gone/_meta") is True
    assert await storage.get("gone/_meta") is None
    assert await storage.get("gone/01-all.md") is None


@pytest.mark.asyncio
async def test_delete_missing_returns_false(storage):
    assert await storage.delete("ghost/_meta") is False


@pytest.mark.asyncio
async def test_get_meta_returns_disk_source(storage):
    storage.create_course("src", "原文课程")
    item = await storage.get("src/_meta")
    assert item is not None
    raw = await item.get()
    # 原文视图消费 .meta.md 磁盘原文（含 frontmatter）
    assert raw.startswith("---")
    assert "description" in raw


# ── 寻址：sub_storage 构造后 scan 正常 ───────────────────────────────────────


def test_construct_over_local_storage(tmp_path):
    course_storage = LocalStorage(tmp_path).sub_storage("moshi_courses")
    st = CourseResourceStorage(course_storage)
    st.scan()  # 空目录扫描不崩
    assert st.host == "workspace-courses"
    assert st.scheme() == "moshi-course"
