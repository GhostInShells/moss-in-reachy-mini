"""Course bundle export/import — offline .moss-course.zip packaging.

导出：zip 内 manifest.json + course/（完整课程文件夹整体拷贝，含任意命名的知识子目录）
+ assets/（从 course body 提取 locator 引用的 scheme 素材）。
导入：course/ 整体解包写回 CourseResourceStorage，assets/ 写回各 scheme 存储目录并更新 JSONL 索引。

纯 Python，不依赖 Qt — moshi UI 和 CLI 都能复用。

本模块（course 离线打包）是 moshi 独占功能，住在 app 内（src.course_bundle）；
course 存储/音视频存储仍是共享 framework（host 与其它 app 依赖）。
"""

import io
import json
import logging
import mimetypes
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

import frontmatter
from ghoshell_moss.contracts.resource import ResourceRegistry
from framework.resources.course import (
    CourseResourceInfo,
    CourseResourceStorage,
)

__all__ = ["export_course", "import_course", "BUNDLE_FORMAT"]

_logger = logging.getLogger(__name__)

BUNDLE_FORMAT = "moss-course-bundle"

# Locator extraction — matches scheme://host/path in markdown bodies.
# Excludes moshi-course (self-referential, not a bundleable asset).
_SCHEME_PATTERN = "pil-image|local-webm|local-audio|local-video"
# 终止字符必须覆盖 markdown 表格/行内代码/括号的全部闭合符——漏掉任意一个，
# 尾部杂质（`]`、反引号、`（独占舞台` 等）会混进 path，registry.get() 精确匹配失败，
# 素材被静默跳过（详见 FEATURE.md「实现偏差」节）。
_LOCATOR_RE = re.compile(rf"(?:{_SCHEME_PATTERN})://[^\s<>\"')）】\]`（【]+")

# Storage directory layout relative to workspace.assets().
# Mirrors the ResourceMeta.__init__ defaults in manifests/resources.py
# and the MOSS framework's local_image.py.
_SCHEME_LAYOUT: dict[str, dict[str, str]] = {
    "pil-image": {
        "data_subdir": "pil-images",
        "files_subdir": "pil-image",
        "index_file": "pil-image.jsonl",
    },
    "local-audio": {
        "data_subdir": "audios",
        "files_subdir": "local-audio",
        "index_file": "local-audio.jsonl",
    },
    "local-video": {
        "data_subdir": "videos",
        "files_subdir": "local-video",
        "index_file": "local-video.jsonl",
    },
    "local-webm": {
        "data_subdir": "videos",
        "files_subdir": "local-webm",
        "index_file": "local-webm.jsonl",
    },
}


# ── helpers ──────────────────────────────────────────────────────────────────


def _extract_locators(text: str) -> set[str]:
    """从文本中提取所有 asset locator，去重返回。

    剔除 path 为空或缺失的误匹配（如文档占位 ``scheme://host/<file>`` 或裸 scheme://host/）。
    """
    found: set[str] = set()
    for loc in _LOCATOR_RE.findall(text):
        rest = loc.split("://", 1)[1]
        if "/" not in rest:
            continue
        _, path = rest.split("/", 1)
        if path:
            found.add(loc)
    return found


def _guess_content_type(file_name: str) -> str:
    ct, _ = mimetypes.guess_type(file_name)
    return ct or "application/octet-stream"


# ── export ───────────────────────────────────────────────────────────────────


async def export_course(
    storage: CourseResourceStorage,
    registry: ResourceRegistry,
    name: str,
    target_path: Path,
) -> Path:
    """导出 course 为 .moss-course.zip。

    1. 从 storage 获取 COURSE.md + 所有章节 md
    2. 对每份 md body 做正则提取 locator
    3. 去重后通过 registry 收集素材二进制
    4. 写 manifest.json + zip（course/ 完整课程文件夹 + assets/ 素材）

    Args:
        storage: course 存储
        registry: 跨 scheme 素材寻址
        name: course 名
        target_path: 输出 zip 路径（父目录不存在则自动创建）

    Returns:
        生成的 zip 文件 Path

    Raises:
        ValueError: course 不存在
    """
    # 获取所有资源并筛选 course
    all_infos = await storage.list_infos()
    matches = [m for m in all_infos if m.course.name == name]
    if not matches:
        raise ValueError(f"course '{name}' 不存在")
    course_meta = matches[0]

    chapters = course_meta.chapters  # 扫描时已有序

    # 读 COURSE.md 原文（含 frontmatter）
    course_item = await storage.get(f"{name}/_meta")
    if course_item is None:
        raise ValueError(f"course '{name}' 元文件无法读取")
    course_raw = await course_item.get()
    course_fm = dict(frontmatter.loads(course_raw).metadata or {})

    # 资产 locator 收集分两级：
    # - COURSE.md 原文（含 frontmatter）始终正则扫描——兼容老 course 的 course 级内联引用
    # - 章节有 frontmatter resources 声明 → 以声明为准，不再正则扫描该章（声明即权威依赖清单）；
    #   无声明（legacy 章）→ 回退正则扫描该章原文，向前兼容老课程
    locators: set[str] = set(_extract_locators(course_raw))
    for ch in chapters:
        ch_path = f"{name}/{ch.id}.md"
        item = await storage.get(ch_path)
        if item is None:
            continue
        raw = await item.get()
        if ch.resources:
            locators.update(_extract_locators("\n".join(ch.resources)))
        else:
            locators.update(_extract_locators(raw))
    manifest_assets: list[dict] = []
    asset_binaries: list[bytes] = []
    used_names: set[str] = set()

    for locator in sorted(locators):
        item = await registry.get(locator)
        if item is None:
            _logger.warning("导出 '%s': locator 无法解析 — %s", name, locator)
            continue

        scheme = item.info.scheme()
        if scheme not in _SCHEME_LAYOUT:
            continue

        # 获取二进制
        data = await item.get()
        if isinstance(data, Image.Image):
            buf = io.BytesIO()
            fmt = data.format or "PNG"
            data.save(buf, format=fmt)
            raw = buf.getvalue()
        elif isinstance(data, Path):
            raw = data.read_bytes()
        else:
            _logger.warning("导出 '%s': 不支持的 get() 返回类型 — %s", name, type(data))
            continue

        file_name = getattr(item.info, "file_name", None)
        if not file_name:
            ext = _guess_ext(scheme)
            file_name = f"{item.info.path}.{ext}"

        # 确保 zip 内文件名唯一（不同 path 可能映射到同名文件）
        zip_name = file_name
        counter = 1
        while zip_name in used_names:
            stem, dot_ext = (file_name.rsplit(".", 1) + [""])[:2]
            zip_name = f"{stem}_{counter}.{dot_ext}" if dot_ext else f"{stem}_{counter}"
            counter += 1
        used_names.add(zip_name)

        asset_entry: dict = {
            "scheme": scheme,
            "host": item.info.host,
            "path": item.info.path,
            "description": item.info.description,
            "file_name": file_name,
            "file": f"assets/{zip_name}",
        }

        if isinstance(data, Image.Image):
            asset_entry["width"] = data.width
            asset_entry["height"] = data.height
            asset_entry["image_format"] = data.format or "PNG"
        else:
            ct = getattr(item.info, "content_type", "") or _guess_content_type(file_name)
            asset_entry["content_type"] = ct

        manifest_assets.append(asset_entry)
        asset_binaries.append(raw)

    # 构建 manifest
    manifest = {
        "format": BUNDLE_FORMAT,
        "course": {
            "name": name,
            "description": course_fm.get("description", ""),
        },
        "chapters": [
            {
                "id": ch.id,
                "order": idx,
                "title": ch.title,
                "file": f"{ch.id}.md",
            }
            for idx, ch in enumerate(chapters, start=1)
        ],
        "assets": manifest_assets,
    }

    # 写 zip（不压缩 — 视频已编码，再压无益且慢）。
    # 布局：manifest.json + course/（完整课程文件夹，COURSE.md/章节/任意命名的知识子目录
    # 相对路径原样保留）+ assets/（scheme 素材）。导入时 course/ 整体写回课程目录、
    # assets/ 写回素材存储，互不干扰。
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target_path, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        course_dir = storage._root / name
        if course_dir.is_dir():
            for f in sorted(course_dir.rglob("*")):
                if not f.is_file() or f.name.startswith("."):
                    continue
                rel = f.relative_to(course_dir).as_posix()
                zf.writestr(f"course/{rel}", f.read_bytes())
        for entry, raw in zip(manifest_assets, asset_binaries):
            zf.writestr(entry["file"], raw)

    return target_path


def _guess_ext(scheme: str) -> str:
    """回退：按 scheme 猜文件扩展名（file_name 缺失时）。"""
    return {
        "pil-image": "png",
        "local-webm": "webm",
        "local-video": "mp4",
        "local-audio": "m4a",
    }.get(scheme, "bin")


# ── import ───────────────────────────────────────────────────────────────────


async def import_course(
    storage: CourseResourceStorage,
    assets_dir: Path,
    zip_path: Path,
    force: bool = False,
) -> str:
    """从 .moss-course.zip 导入 course。

    1. 解包读 manifest.json，校验 format
    2. 检查目标 course 是否已存在（非 force 则报错）
    3. 写完整 course 文件夹到 storage 根目录（新版 course/ 前缀整体解包，兼容旧版根布局）
    4. 写素材文件到各 scheme 对应目录并更新 JSONL 索引
    5. storage.refresh() 刷新内存索引

    Args:
        storage: course 存储（目标）
        assets_dir: workspace.assets() 绝对路径，素材写入根
        zip_path: 输入 zip 路径
        force: 覆盖已有 course

    Returns:
        course 名

    Raises:
        ValueError: format 不匹配、course 已存在（非 force）
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        # 1. 读 manifest
        manifest_raw = zf.read("manifest.json")
        manifest = json.loads(manifest_raw)

        if manifest.get("format") != BUNDLE_FORMAT:
            raise ValueError(
                f"不是有效的 course bundle (format={manifest.get('format')})"
            )

        course_name: str = manifest["course"]["name"]

        # 2. 检查已存在
        all_infos = await storage.list_infos()
        existing = [m for m in all_infos if m.course.name == course_name]
        if existing and not force:
            raise ValueError(
                f"course '{course_name}' 已存在，使用 force=True 覆盖"
            )

        if force:
            existing_dir = storage._root / course_name
            if existing_dir.exists():
                shutil.rmtree(existing_dir)

        # 3. 写 course 文件
        course_dir = storage._root / course_name
        course_dir.mkdir(parents=True, exist_ok=True)

        # 新版 bundle：course/ 前缀下是完整课程文件夹（COURSE.md + 章节 + 任意命名的知识
        # 子目录），整体解包、剥前缀写回；旧版 bundle：章节/COURSE.md 在 zip 根，同样写回
        # course 目录。越界路径（绝对路径 / ..）防护，防恶意 zip 写到 course_dir 之外。
        has_course_dir = any(n.startswith("course/") for n in zf.namelist())
        for info in zf.infolist():
            if info.is_dir() or info.filename == "manifest.json":
                continue
            if info.filename.startswith("assets/"):
                continue  # scheme 素材走下方素材写回
            if has_course_dir:
                if not info.filename.startswith("course/"):
                    continue
                rel = info.filename[len("course/"):]
            else:
                rel = info.filename
            rel_path = Path(rel)
            if not rel_path.parts or rel_path.is_absolute() or ".." in rel_path.parts:
                _logger.warning("导入 '%s': 跳过越界路径 — %s", course_name, info.filename)
                continue
            dest = course_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info.filename))

        # 4. 写素材文件
        for asset in manifest.get("assets", []):
            scheme = asset["scheme"]
            layout = _SCHEME_LAYOUT.get(scheme)
            if layout is None:
                _logger.warning("导入 '%s': 不支持的 scheme — %s", course_name, scheme)
                continue

            file_name: str = asset["file_name"]
            files_dir = assets_dir / layout["data_subdir"] / layout["files_subdir"]
            files_dir.mkdir(parents=True, exist_ok=True)
            dest = files_dir / file_name
            dest.write_bytes(zf.read(asset["file"]))

            # 更新 JSONL 索引
            jsonl_path = assets_dir / layout["data_subdir"] / layout["index_file"]
            _upsert_jsonl(jsonl_path, asset, file_name, dest)

        # 5. 刷新 storage
        storage.refresh()

        return course_name


def _upsert_jsonl(
    jsonl_path: Path,
    asset: dict,
    file_name: str,
    dest: Path,
) -> None:
    """在 JSONL 索引中新增或更新一条素材记录。

    读现有 JSONL → 删除同 path+host 的旧条目 → append 新条目。
    """
    entry: dict = {
        "host": asset["host"],
        "path": asset["path"],
        "description": asset.get("description", ""),
        "file_name": file_name,
        "file_size": dest.stat().st_size,
    }

    scheme = asset["scheme"]
    if scheme == "pil-image":
        entry["width"] = asset.get("width")
        entry["height"] = asset.get("height")
        entry["format"] = asset.get("image_format", "")
        entry["tags"] = []
    else:
        entry["content_type"] = asset.get("content_type", _guess_content_type(file_name))

    entry["created_at"] = datetime.now(timezone.utc).isoformat()

    # 读已有行，去旧留新
    lines: list[str] = []
    if jsonl_path.exists():
        text = jsonl_path.read_text(encoding="utf-8")
        lines = [l for l in text.splitlines() if l.strip()]

    kept: list[str] = []
    target_path = asset["path"]
    target_host = asset["host"]
    for line in lines:
        try:
            obj = json.loads(line)
            if obj.get("path") == target_path and obj.get("host") == target_host:
                continue
            kept.append(line)
        except json.JSONDecodeError:
            kept.append(line)

    kept.append(json.dumps(entry, ensure_ascii=False))

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(kept)
    if content:
        content += "\n"
    jsonl_path.write_text(content, encoding="utf-8")
