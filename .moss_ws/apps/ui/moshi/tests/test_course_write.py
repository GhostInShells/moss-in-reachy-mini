"""CourseResourceStorage 真链路测试：真组件 + 真磁盘（LocalStorage over tmp_path）。

不 mock 内部状态——storage 构造在真目录上，建课→扫→读全走真实文件系统，
覆盖写前预检、脚手架建课、资源级 put/delete、locator 回读。逐字编辑机制
已下放通用 editor channel（file_editor 五动词契约），在 host 侧
tests/framework_channels/test_editor_contract.py / test_editor_channel.py 覆盖。
"""

from pathlib import Path

import pytest
from ghoshell_moss.contracts.workspace import LocalStorage

from framework.resources.course import (
    CourseMetaTemplateConfig,
    CourseResourceInfo,
    CourseResourceItem,
    CourseResourceStorage,
    FileEditError,
    precheck_content,
)


_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"


@pytest.fixture
def storage(tmp_path):
    """真 storage：模板读生产目录，course 数据走 tmp_path。"""
    course_storage = LocalStorage(tmp_path).sub_storage("moshi_courses")
    template_storage = LocalStorage(_TEMPLATES_DIR)
    st = CourseResourceStorage(course_storage, template_storage=template_storage)
    st.scan()
    return st


# ── precheck_content ─────────────────────────────────────────────────────────


def test_precheck_free_content_ok():
    # 不以 --- 开头 → 内容完全自由
    precheck_content("01-all.md", "# title\n\nbody")


def test_precheck_unclosed_frontmatter():
    # python-frontmatter 不抛错——未闭合 --- 视为无 frontmatter，内容合法
    precheck_content("01-all.md", "---\ntitle: x\nbody without close")


def test_precheck_bad_yaml():
    with pytest.raises(FileEditError, match="frontmatter 解析失败"):
        precheck_content("01-all.md", "---\ntitle: : :\n---\nbody")


def test_precheck_meta_requires_description():
    with pytest.raises(FileEditError, match="description"):
        precheck_content("COURSE.md", "---\ntitle: x\n---\nbody")


def test_precheck_meta_with_description_ok():
    precheck_content("COURSE.md", "---\ndescription: hi\n---\nbody")


# ── storage 脚手架建课：create → scan ────────────────────────────────────────


@pytest.mark.asyncio
async def test_create_course_scaffolds(storage):
    storage.create_course("demo", "一个演示课程")
    infos = await storage.list_infos()
    assert any(m.course.name == "demo" for m in infos)
    demo_meta = next(m for m in infos if m.course.name == "demo")
    assert demo_meta.description == "一个演示课程"
    # create_course 不自动创建章节
    assert len(demo_meta.chapters) == 0
    # v2 四小节脚手架：标题占位符已注入、四小节齐、无残留 {{ }} / $COURSE_NAME
    body = demo_meta.course.body
    assert "# demo" in body
    for section in ("## 定位", "## 价值", "## 情景设定", "## 准备"):
        assert section in body
    assert "$COURSE_NAME" not in body
    assert "{{" not in body and "}}" not in body
    # total_duration 空注入（resources 已下放到章节 frontmatter，course 级不再持有）
    assert demo_meta.course.total_duration == ""


@pytest.mark.asyncio
async def test_create_course_scaffolds_legacy(tmp_path):
    """template_version="legacy" → 建课产出旧四节模板。"""
    course_storage = LocalStorage(tmp_path).sub_storage("moshi_courses")
    template_storage = LocalStorage(_TEMPLATES_DIR)
    st = CourseResourceStorage(
        course_storage, template_storage=template_storage, template_version="legacy"
    )
    st.scan()
    st.create_course("demo_legacy", "一个演示课程")
    infos = await st.list_infos()
    meta = next(m for m in infos if m.course.name == "demo_legacy")
    body = meta.course.body
    for section in ("## 大纲", "## 素材索引", "## 角色音色", "## 表演提示"):
        assert section in body
    for section in ("## 定位", "## 价值", "## 情景设定", "## 准备"):
        assert section not in body
    assert "$COURSE_NAME" not in body
    assert "{{" not in body and "}}" not in body


def test_course_meta_template_config_default():
    cfg = CourseMetaTemplateConfig()
    assert cfg.version == "v2"
    assert cfg.conf_name() == "course_meta_template"


def test_course_meta_template_config_legacy_override():
    assert CourseMetaTemplateConfig(version="legacy").version == "legacy"


@pytest.mark.asyncio
async def test_create_course_duplicate_name(storage):
    storage.create_course("dup", "描述甲")
    with pytest.raises(FileEditError, match="已存在"):
        storage.create_course("dup", "描述乙")


@pytest.mark.asyncio
async def test_create_course_same_description_no_longer_conflicts(storage):
    """description 不再承载反查职责——同名课才冲突，同描述不同名合法。"""
    storage.create_course("c1", "同一句描述")
    # 同描述不同 course 名不抛错（身份 = 目录名，description 只作展示）
    storage.create_course("c2", "同一句描述")


# ── create_chapter ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_create_chapter_success(storage):
    storage.create_course("ch_test", "章节测试")
    storage.create_chapter("ch_test", "intro")
    infos = await storage.list_infos()
    course = next(m for m in infos if m.course.name == "ch_test")
    assert len(course.chapters) == 1
    assert course.chapters[0].id == "01-intro"


@pytest.mark.asyncio
async def test_create_chapter_v2_scaffolds_resources_field(storage):
    """v2 建章模板带 `resources:` frontmatter（章节级资源声明，空项滤掉）。"""
    storage.create_course("ch_v2", "v2 建章")
    storage.create_chapter("ch_v2", "intro")
    infos = await storage.list_infos()
    course = next(m for m in infos if m.course.name == "ch_v2")
    chap = course.chapters[0]
    # 空项 `- ` 解析为 None → 滤掉 → resources 为 []
    assert chap.resources == []
    # 模板占位符已注入、无残留 {{ }}
    assert chap.title == "intro"
    assert "{{" not in chap.body and "}}" not in chap.body
    # 磁盘原文 frontmatter 含 resources 键（模板形态）
    raw = (storage.course_dir("ch_v2") / "01-intro.md").read_text(encoding="utf-8")
    assert "resources:" in raw


@pytest.mark.asyncio
async def test_create_chapter_legacy_has_no_resources_field(tmp_path):
    """legacy 建章模板无 `resources:` frontmatter → 解析 [] 不注入（与 legacy course 一致）。"""
    course_storage = LocalStorage(tmp_path).sub_storage("moshi_courses")
    template_storage = LocalStorage(_TEMPLATES_DIR)
    st = CourseResourceStorage(
        course_storage, template_storage=template_storage, template_version="legacy"
    )
    st.scan()
    st.create_course("ch_legacy", "legacy 建章")
    st.create_chapter("ch_legacy", "intro")
    infos = await st.list_infos()
    course = next(m for m in infos if m.course.name == "ch_legacy")
    assert course.chapters[0].resources == []
    raw = (st.course_dir("ch_legacy") / "01-intro.md").read_text(encoding="utf-8")
    assert "resources:" not in raw


@pytest.mark.asyncio
async def test_create_chapter_duplicate_name_rejected(storage):
    storage.create_course("ch_dup", "重复测试")
    storage.create_chapter("ch_dup", "intro")
    with pytest.raises(FileEditError, match="已存在"):
        storage.create_chapter("ch_dup", "intro")


@pytest.mark.asyncio
async def test_create_chapter_duplicate_with_double_digit_prefix(storage):
    """手动写入 11-intro.md 模拟 10+ 章场景，验证 [0-9]* 能匹配多位数前缀。"""
    storage.create_course("ch_many", "多章测试")
    course_dir = storage.course_dir("ch_many")
    (course_dir / "11-intro.md").write_text("---\ntitle: intro\n---\n# intro\n\n正文", encoding="utf-8")
    storage.scan()
    with pytest.raises(FileEditError, match="已存在"):
        storage.create_chapter("ch_many", "intro")


@pytest.mark.asyncio
async def test_create_chapter_course_not_found(storage):
    with pytest.raises(FileEditError, match="不存在"):
        storage.create_chapter("ghost", "intro")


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
    with pytest.raises(FileEditError, match="非法 path"):
        await storage.put(item)


@pytest.mark.asyncio
async def test_delete_chapter(storage):
    storage.create_course("del", "删章课程")
    # 经资源级 put 追加章节文件（逐字编辑门面已下放 editor channel）
    ch = CourseResourceItem(
        CourseResourceInfo(path="del/02-more.md"), "# 二章\n\nbody"
    )
    await storage.put(ch)
    assert await storage.delete("del/02-more.md") is True
    assert await storage.get("del/02-more.md") is None
    # course 主体还在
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
    # 原文视图消费 COURSE.md 磁盘原文（含 frontmatter）
    assert raw.startswith("---")
    assert "description" in raw


# ── 寻址：sub_storage 构造后 scan 正常 ───────────────────────────────────────


def test_construct_over_local_storage(tmp_path):
    course_storage = LocalStorage(tmp_path).sub_storage("moshi_courses")
    st = CourseResourceStorage(course_storage)
    st.scan()  # 空目录扫描不崩
    assert st.host == "workspace-courses"
    assert st.scheme() == "moshi-course"
