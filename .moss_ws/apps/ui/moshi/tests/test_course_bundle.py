"""course_bundle 真链路测试：真组件 + 真磁盘 + 真 JSONL。

export → zip → import 往返，验证 course 文件和素材 JSONL 索引一致性。
"""

import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.core.resources.local_image import LocalImageStorage
from ghoshell_moss.core.resources.memory_registry import InMemoryResourcesRegistry

from framework.resources.course import CourseResourceStorage
from src.course_bundle import (
    BUNDLE_FORMAT,
    _extract_locators,
    export_course,
    import_course,
)


# ── locator 提取 ─────────────────────────────────────────────────────────────


def test_extract_locators_basic():
    """基本格式。"""
    text = "pil-image://workspace-assets/test.png"
    assert _extract_locators(text) == {"pil-image://workspace-assets/test.png"}


def test_extract_locators_markdown_image():
    """Markdown 图片语法中的 locator 正确提取，不含尾部 )。"""
    text = "![alt](pil-image://workspace-assets/img.png)"
    assert _extract_locators(text) == {"pil-image://workspace-assets/img.png"}


def test_extract_locators_mixed_schemes():
    """多种 scheme 混合 + 去重。"""
    text = """
    image: pil-image://workspace-assets/a.png
    video: local-webm://workspace-assets/b.webm
    audio: local-audio://workspace-assets/c.m4a
    dup:  pil-image://workspace-assets/a.png
    """
    result = _extract_locators(text)
    assert "pil-image://workspace-assets/a.png" in result
    assert "local-webm://workspace-assets/b.webm" in result
    assert "local-audio://workspace-assets/c.m4a" in result
    assert len(result) == 3


def test_extract_locators_excludes_moshi_course():
    """moshi-course 不在 asset scheme 列表，不被提取。"""
    text = "ref: moshi-course://workspace-courses/other/_meta"
    assert _extract_locators(text) == set()


def test_extract_locators_chinese_path():
    """中文路径名。"""
    text = "pil-image://workspace-assets/溪流.png"
    assert _extract_locators(text) == {"pil-image://workspace-assets/溪流.png"}


def test_extract_locators_fullwidth_parens():
    """全角括号中的 locator 正确提取，不含尾部 ）。"""
    text = "（pil-image://workspace-assets/e1e3b60218dd）"
    assert _extract_locators(text) == {"pil-image://workspace-assets/e1e3b60218dd"}


def test_extract_locators_square_bracket_suffix():
    """屏幕 course 表格里的 [locator] 正确提取，不含尾部 ]。"""
    text = "上屏:无眼的我[pil-image://workspace-assets/无眼的我.png]"
    assert _extract_locators(text) == {"pil-image://workspace-assets/无眼的我.png"}


def test_extract_locators_square_bracket_then_stage_note():
    """[locator]（独占舞台） 不带走 ]（独占舞台。"""
    text = "①上屏:感知[pil-image://workspace-assets/感知.png]（独占舞台）"
    assert _extract_locators(text) == {"pil-image://workspace-assets/感知.png"}


def test_extract_locators_backtick_wrapped():
    """反引号包裹的 locator 正确提取，不含尾部反引号。"""
    text = "统一 `pil-image://workspace-assets/无眼的我.png` 引用"
    assert _extract_locators(text) == {"pil-image://workspace-assets/无眼的我.png"}


def test_extract_locators_doc_placeholder_no_path():
    """文档占位 scheme://host/<file>（无 path）不被当作 locator。"""
    text = "统一 `pil-image://workspace-assets/<file>`"
    assert _extract_locators(text) == set()


def test_extract_locators_host_only_no_path():
    """裸 scheme://host（无 /path）不被当作 locator。"""
    text = "引用方式 pil-image://workspace-assets，后接正文"
    assert _extract_locators(text) == set()


# ── 真链路往返 ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_export_import_roundtrip(tmp_path):
    """建课+素材 → export zip → import 新位置 → 验证文件与 JSONL。"""

    # === 素材 ===
    assets_root = tmp_path / "assets"
    pil_files = assets_root / "pil-images" / "pil-image"
    pil_files.mkdir(parents=True)

    img = Image.new("RGB", (100, 100), color="red")
    img.save(pil_files / "test.png")

    pil_entry = {
        "host": "workspace-assets",
        "path": "test",
        "description": "一张测试用的红色方块图",
        "file_name": "test.png",
        "width": 100,
        "height": 100,
        "format": "PNG",
        "file_size": (pil_files / "test.png").stat().st_size,
        "tags": [],
        "created_at": "2026-07-27T00:00:00+00:00",
    }
    (assets_root / "pil-images" / "pil-image.jsonl").write_text(
        json.dumps(pil_entry, ensure_ascii=False) + "\n"
    )

    # === course ===
    course_root = tmp_path / "moshi_courses"
    course_dir = course_root / "test_course"
    course_dir.mkdir(parents=True)

    (course_dir / "COURSE.md").write_text("""---
description: 测试课程
---

## 知识背景
""")
    (course_dir / "01-ch1.md").write_text("""---
id: ch1
title: 第一章
order: 1
---

# 第一章

图片引用: ![test](pil-image://workspace-assets/test)
""")

    # === Storage + Registry ===
    storage = CourseResourceStorage(LocalStorage(course_root))
    storage.scan()

    registry = InMemoryResourcesRegistry()
    registry.register(
        LocalImageStorage(assets_root / "pil-images", host="workspace-assets")
    )

    # === Export ===
    zip_path = tmp_path / "test_course.moss-course.zip"
    result = await export_course(storage, registry, "test_course", zip_path)
    assert result == zip_path
    assert zip_path.exists()

    # 检查 zip 内容（新版布局：course/ 前缀下是完整课程文件夹，assets/ 放素材）
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert "course/COURSE.md" in names
        assert "course/01-ch1.md" in names
        assert "assets/test.png" in names
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["format"] == BUNDLE_FORMAT
        assert manifest["course"]["name"] == "test_course"
        assert len(manifest["chapters"]) == 1
        # id = 章节文件名 stem（course.py 扫描约定，非 frontmatter id）
        assert manifest["chapters"][0]["id"] == "01-ch1"
        assert len(manifest["assets"]) == 1
        assert manifest["assets"][0]["scheme"] == "pil-image"
        assert manifest["assets"][0]["description"] == "一张测试用的红色方块图"

    # === Import to new location ===
    new_assets = tmp_path / "new_assets"
    new_course_root = tmp_path / "new_moshi_courses"
    new_course_root.mkdir(parents=True)
    new_storage = CourseResourceStorage(LocalStorage(new_course_root))

    imported_name = await import_course(new_storage, new_assets, zip_path)
    assert imported_name == "test_course"

    # === Verify: course 文件 ===
    new_storage.scan()
    assert (new_course_root / "test_course" / "COURSE.md").exists()
    assert (new_course_root / "test_course" / "01-ch1.md").exists()
    assert (new_course_root / "test_course" / "COURSE.md").read_text() == (
        course_dir / "COURSE.md"
    ).read_text()

    # === Verify: 素材文件 + JSONL ===
    assert (new_assets / "pil-images" / "pil-image" / "test.png").exists()

    new_jsonl = new_assets / "pil-images" / "pil-image.jsonl"
    assert new_jsonl.exists()
    new_entries = [
        json.loads(l) for l in new_jsonl.read_text().splitlines() if l.strip()
    ]
    assert len(new_entries) == 1
    e = new_entries[0]
    assert e["path"] == "test"
    assert e["file_name"] == "test.png"
    assert e["host"] == "workspace-assets"
    assert e["width"] == 100
    assert e["height"] == 100
    # description 随 export→import 全程保留
    assert e["description"] == "一张测试用的红色方块图"


@pytest.mark.asyncio
async def test_export_import_knowledge_dir_arbitrary_name(tmp_path):
    """course 文件夹内任意命名的知识子目录整体打包并写回——不依赖 knowledges/ 固定目录名。"""

    course_root = tmp_path / "moshi_courses"
    course_dir = course_root / "kn_course"
    course_dir.mkdir(parents=True)
    know_dir = course_dir / "参考素材"  # 任意目录名
    know_dir.mkdir()
    (course_dir / "COURSE.md").write_text("---\ndescription: 知识课\n---\nk")
    (course_dir / "01-ch.md").write_text(
        "---\ntitle: t\n---\n知识在 `参考素材/知识.md`\n"
    )
    (know_dir / "知识.md").write_text("知识正文内容")

    storage = CourseResourceStorage(LocalStorage(course_root))
    storage.scan()
    registry = InMemoryResourcesRegistry()

    zip_path = tmp_path / "kn.moss-course.zip"
    await export_course(storage, registry, "kn_course", zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "course/COURSE.md" in names
        assert "course/01-ch.md" in names
        assert "course/参考素材/知识.md" in names
        assert zf.read("course/参考素材/知识.md") == "知识正文内容".encode()

    # 导入到新位置 → 知识子目录按相对路径写回 course 目录
    new_root = tmp_path / "new_moshi_courses"
    new_root.mkdir(parents=True)
    new_storage = CourseResourceStorage(LocalStorage(new_root))
    name = await import_course(new_storage, tmp_path / "new_assets", zip_path)
    assert name == "kn_course"

    new_storage.scan()
    assert (new_root / "kn_course" / "参考素材" / "知识.md").read_text() == "知识正文内容"
    assert (new_root / "kn_course" / "01-ch.md").exists()
    assert (new_root / "kn_course" / "COURSE.md").exists()


@pytest.mark.asyncio
async def test_export_prefers_chapter_resources_over_regex(tmp_path):
    """章节有 frontmatter resources 声明 → 以声明为准打包，不再正则扫描该章；
    COURSE.md 内联引用仍正则收集。

    关键断言：该章正文里出现但未声明的 inline locator（c）不被打包，
    因为章有 resources 声明即跳过该章正则扫描；COURSE.md 的 inline（d）仍打包。
    """

    # === 素材：a/b/c/d 四张图全注册 ===
    assets_root = tmp_path / "assets"
    pil_files = assets_root / "pil-images" / "pil-image"
    pil_files.mkdir(parents=True)
    for name in ("a", "b", "c", "d"):
        Image.new("RGB", (10, 10), color="blue").save(pil_files / f"{name}.png")

    entries = []
    for name in ("a", "b", "c", "d"):
        entries.append(json.dumps(
            {
                "host": "workspace-assets",
                "path": name,
                "description": f"图 {name}",
                "file_name": f"{name}.png",
                "width": 10,
                "height": 10,
                "format": "PNG",
                "file_size": (pil_files / f"{name}.png").stat().st_size,
                "tags": [],
                "created_at": "2026-07-27T00:00:00+00:00",
            },
            ensure_ascii=False,
        ))
    (assets_root / "pil-images" / "pil-image.jsonl").write_text(
        "\n".join(entries) + "\n"
    )

    # === course：COURSE.md 有 inline d；01 章声明 a/b，正文另有未声明 c ===
    course_root = tmp_path / "moshi_courses"
    course_dir = course_root / "pref_course"
    course_dir.mkdir(parents=True)
    (course_dir / "COURSE.md").write_text(
        "---\ndescription: x\n---\n\nCOURSE 级内联: pil-image://workspace-assets/d\n"
    )
    (course_dir / "01-ch.md").write_text(
        "---\ntitle: t\nresources:\n"
        "  - pil-image://workspace-assets/a\n"
        "  - pil-image://workspace-assets/b\n"
        "---\n正文未声明内联: pil-image://workspace-assets/c\n"
    )

    storage = CourseResourceStorage(LocalStorage(course_root))
    storage.scan()

    registry = InMemoryResourcesRegistry()
    registry.register(
        LocalImageStorage(assets_root / "pil-images", host="workspace-assets")
    )

    zip_path = tmp_path / "pref.moss-course.zip"
    await export_course(storage, registry, "pref_course", zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        paths = sorted(a["path"] for a in manifest["assets"])
        assert paths == ["a", "b", "d"]  # c 未声明且章有 resources → 不打包


# ── 导入冲突 ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_import_course_exists_error(tmp_path):
    """已存在同名 course + force=False → ValueError。"""
    course_root = tmp_path / "moshi_courses"
    (course_root / "existing").mkdir(parents=True)
    (course_root / "existing" / "COURSE.md").write_text(
        "---\ndescription: x\n---\nbody"
    )

    storage = CourseResourceStorage(LocalStorage(course_root))
    storage.scan()

    zip_path = tmp_path / "existing.moss-course.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "format": BUNDLE_FORMAT,
                    "course": {"name": "existing", "description": "x"},
                    "chapters": [],
                    "assets": [],
                }
            ),
        )
        zf.writestr("COURSE.md", "---\ndescription: x\n---\nbody")

    with pytest.raises(ValueError, match="已存在"):
        await import_course(storage, tmp_path / "assets", zip_path, force=False)


@pytest.mark.asyncio
async def test_import_course_force_overwrite(tmp_path):
    """force=True 覆盖已有 course。"""
    course_root = tmp_path / "moshi_courses"
    (course_root / "overwrite_me").mkdir(parents=True)
    (course_root / "overwrite_me" / "COURSE.md").write_text(
        "---\ndescription: old\n---\nold body"
    )

    storage = CourseResourceStorage(LocalStorage(course_root))
    storage.scan()

    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "format": BUNDLE_FORMAT,
                    "course": {"name": "overwrite_me", "description": "new"},
                    "chapters": [],
                    "assets": [],
                }
            ),
        )
        zf.writestr("COURSE.md", "---\ndescription: new\n---\nnew body")

    result = await import_course(storage, tmp_path / "assets", zip_path, force=True)
    assert result == "overwrite_me"

    storage.refresh()
    content = (course_root / "overwrite_me" / "COURSE.md").read_text()
    assert "new body" in content


# ── 无素材 course ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_export_import_no_assets(tmp_path):
    """course 不含任何 asset locator — 正常导出，manifest.assets 为空。"""
    course_root = tmp_path / "moshi_courses"
    (course_root / "plain_course").mkdir(parents=True)
    (course_root / "plain_course" / "COURSE.md").write_text(
        "---\ndescription: 纯文本课\n---\n\n无素材\n"
    )

    storage = CourseResourceStorage(LocalStorage(course_root))
    storage.scan()

    registry = InMemoryResourcesRegistry()

    zip_path = tmp_path / "plain.moss-course.zip"
    result = await export_course(storage, registry, "plain_course", zip_path)
    assert result.exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["assets"] == []

    # 导入到新位置
    new_root = tmp_path / "new_moshi_courses"
    new_root.mkdir(parents=True)
    new_storage = CourseResourceStorage(LocalStorage(new_root))

    name = await import_course(new_storage, tmp_path / "new_assets", zip_path)
    assert name == "plain_course"
    new_storage.scan()
    assert (new_root / "plain_course" / "COURSE.md").exists()


# ── course 不存在 ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_export_course_not_found(tmp_path):
    """导出不存在的 course → ValueError。"""
    storage = CourseResourceStorage(LocalStorage(tmp_path / "moshi_courses"))
    storage.scan()
    registry = InMemoryResourcesRegistry()

    with pytest.raises(ValueError, match="不存在"):
        await export_course(storage, registry, "ghost", tmp_path / "out.zip")


# ── audio + webm 素材往返 ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_export_import_with_audio_and_webm(tmp_path):
    """course 引用 audio 和 webm 素材 — 导出后再导入，验证文件与 JSONL。"""

    assets_root = tmp_path / "assets"

    # audio
    aud_files = assets_root / "audios" / "local-audio"
    aud_files.mkdir(parents=True)
    (aud_files / "bgm.m4a").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (assets_root / "audios" / "local-audio.jsonl").write_text(
        json.dumps(
            {
                "host": "workspace-assets",
                "path": "bgm",
                "file_name": "bgm.m4a",
                "file_size": 12,
                "content_type": "audio/mp4",
                "description": "",
                "created_at": "2026-07-27T00:00:00+00:00",
            },
            ensure_ascii=False,
        )
        + "\n"
    )

    # webm
    webm_files = assets_root / "videos" / "local-webm"
    webm_files.mkdir(parents=True)
    (webm_files / "clip.webm").write_bytes(b"\x1a\x45\xdf\xa3")
    (assets_root / "videos" / "local-webm.jsonl").write_text(
        json.dumps(
            {
                "host": "workspace-assets",
                "path": "clip",
                "file_name": "clip.webm",
                "file_size": 4,
                "content_type": "video/webm",
                "description": "",
                "created_at": "2026-07-27T00:00:00+00:00",
            },
            ensure_ascii=False,
        )
        + "\n"
    )

    # course
    course_root = tmp_path / "moshi_courses"
    course_dir = course_root / "av_course"
    course_dir.mkdir(parents=True)
    (course_dir / "COURSE.md").write_text("---\ndescription: 音视频课\n---\nk")
    (course_dir / "01-main.md").write_text(
        "---\nid: main\norder: 1\ntitle: 主章\n---\n"
        "音频: local-audio://workspace-assets/bgm\n"
        "视频: local-webm://workspace-assets/clip\n"
    )

    storage = CourseResourceStorage(LocalStorage(course_root))
    storage.scan()

    registry = InMemoryResourcesRegistry()
    from framework.resources.local_audio import LocalAudioStorage
    from framework.resources.local_video import LocalWebmStorage

    registry.register(LocalAudioStorage(assets_root / "audios", host="workspace-assets"))
    registry.register(LocalWebmStorage(assets_root / "videos", host="workspace-assets"))

    # export
    zip_path = tmp_path / "av.moss-course.zip"
    await export_course(storage, registry, "av_course", zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert len(manifest["assets"]) == 2
        schemes = {a["scheme"] for a in manifest["assets"]}
        assert schemes == {"local-audio", "local-webm"}

    # import
    new_assets = tmp_path / "new_assets"
    new_root = tmp_path / "new_moshi_courses"
    new_root.mkdir(parents=True)
    new_storage = CourseResourceStorage(LocalStorage(new_root))

    await import_course(new_storage, new_assets, zip_path)

    # 文件落盘
    assert (new_assets / "audios" / "local-audio" / "bgm.m4a").exists()
    assert (new_assets / "videos" / "local-webm" / "clip.webm").exists()

    # JSONL
    audio_jsonl = new_assets / "audios" / "local-audio.jsonl"
    entries = [json.loads(l) for l in audio_jsonl.read_text().splitlines() if l.strip()]
    assert entries[0]["path"] == "bgm"
    assert entries[0]["content_type"] == "audio/mp4"

    webm_jsonl = new_assets / "videos" / "local-webm.jsonl"
    entries = [json.loads(l) for l in webm_jsonl.read_text().splitlines() if l.strip()]
    assert entries[0]["path"] == "clip"


# ── JSONL 替换已有条目 ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_import_jsonl_upsert_replaces(tmp_path):
    """导入前 JSONL 已有同名 path → 旧条目被替换而非追加。"""
    assets_dir = tmp_path / "assets"

    # 预写一条 JSONL（模拟之前已导入过同一素材）
    pil_dir = assets_dir / "pil-images"
    pil_dir.mkdir(parents=True)
    old_jsonl = pil_dir / "pil-image.jsonl"
    old_jsonl.write_text(
        json.dumps(
            {
                "host": "workspace-assets",
                "path": "same_path",
                "file_name": "old.png",
                "width": 10,
                "height": 10,
                "format": "PNG",
                "file_size": 99,
                "tags": [],
                "description": "",
                "created_at": "2000-01-01T00:00:00+00:00",
            },
            ensure_ascii=False,
        )
        + "\n"
    )

    # 造 zip（asset 指向同 path 但不同 file_name）
    course_root = tmp_path / "moshi_courses"

    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "format": BUNDLE_FORMAT,
                    "course": {"name": "c", "description": "d"},
                    "chapters": [],
                    "assets": [
                        {
                            "scheme": "pil-image",
                            "host": "workspace-assets",
                            "path": "same_path",
                            "file_name": "new.png",
                            "file": "assets/new.png",
                            "width": 200,
                            "height": 100,
                            "image_format": "PNG",
                        }
                    ],
                }
            ),
        )
        zf.writestr("COURSE.md", "---\ndescription: d\n---\nb")
        # 1x1 PNG
        import struct, zlib

        def _png(width, height):
            raw = b""
            for y in range(height):
                raw += b"\x00" + b"\x00\x00\xff" * width
            c = zlib.compress(raw)
            chunks = [
                b"\x89PNG\r\n\x1a\n",
                _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
                _chunk(b"IDAT", c),
                _chunk(b"IEND", b""),
            ]
            return b"".join(chunks)

        def _chunk(t, d):
            return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

        zf.writestr("assets/new.png", _png(1, 1))

    new_storage = CourseResourceStorage(LocalStorage(course_root))
    await import_course(new_storage, assets_dir, zip_path)

    # 验证：旧条目被替换，只有一条记录，且字段为新值
    entries = [json.loads(l) for l in old_jsonl.read_text().splitlines() if l.strip()]
    assert len(entries) == 1
    assert entries[0]["path"] == "same_path"
    assert entries[0]["file_name"] == "new.png"
    assert entries[0]["width"] == 200


# ── 素材未找到时跳过 ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_export_missing_asset_skipped(tmp_path, caplog):
    """course 引用 registry 中不存在的 locator → 跳过并警告，不崩。"""
    course_root = tmp_path / "moshi_courses"
    course_dir = course_root / "broken_refs"
    course_dir.mkdir(parents=True)
    (course_dir / "COURSE.md").write_text("---\ndescription: x\n---\nk")
    (course_dir / "01-ch.md").write_text(
        "---\nid: c1\norder: 1\ntitle: t\n---\n"
        "pil-image://workspace-assets/ghost.png\n"
    )

    storage = CourseResourceStorage(LocalStorage(course_root))
    storage.scan()

    # registry 里只注册一个空 image storage，没有 ghost.png
    registry = InMemoryResourcesRegistry()
    (tmp_path / "assets" / "pil-images").mkdir(parents=True)
    (tmp_path / "assets" / "pil-images" / "pil-image.jsonl").write_text("")
    registry.register(
        LocalImageStorage(tmp_path / "assets" / "pil-images", host="workspace-assets")
    )

    zip_path = tmp_path / "broken.moss-course.zip"
    result = await export_course(storage, registry, "broken_refs", zip_path)

    assert result.exists()
    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["assets"] == []

    assert "无法解析" in caplog.text


# ── bad format ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_import_bad_format(tmp_path):
    """非法 format 值 → ValueError。"""
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "format": "not-a-bundle",
                    "course": {"name": "x", "description": ""},
                    "chapters": [],
                    "assets": [],
                }
            ),
        )

    storage = CourseResourceStorage(LocalStorage(tmp_path / "moshi_courses"))

    with pytest.raises(ValueError, match="不是有效的 course bundle"):
        await import_course(storage, tmp_path / "assets", zip_path)
