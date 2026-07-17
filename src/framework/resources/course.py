"""CourseResourceStorage — moshi-course 资源存储后端（host + app 共享）.

基于 ghoshell_moss.contracts.resource 抽象实现。
scheme = "moshi-course", host = "workspace-courses".
path 编码: "{course_name}/_meta" (课程级) 或 "{course_name}/{chapter_file}" (章节级).

底层数据落在 workspace assets 的 moshi_courses/ 下：每个课程一个目录，
COURSE.md 定义课程，0*.md 章节文件各自携带 YAML frontmatter。

寻址走 MOSS Storage 契约（构造时注入 course_storage: Storage）；Storage 无目录
遍历 API，故 scan() 在构造处一次性 .abspath() 转 pathlib 作遍历根。

本模块住在共享的 framework.resources，host 侧 mode 与 app 进程都能 import：
host 侧经 CourseResourceStorageMeta 注册进 ResourceRegistry（locator 可消费），
app 侧（moshi 备课）直接构造 storage 走 bespoke 写通道。
"""

import logging
import shutil
import yaml
from pathlib import Path
from typing import Sequence

from ghoshell_moss.contracts import Storage
from pydantic import Field

from ghoshell_moss.contracts.resource import (
    ResourceInfo,
    ResourceItem,
    ResourceStorage,
    ResourceStorageMeta,
)
from ghoshell_container import IoCContainer, INSTANCE

# frontmatter 切分复用通用实现（依赖方向：领域 → 通用）。
from framework.channels.text_edit import FileEditError, _split_frontmatter

# 课程级元信息的物理文件名（path token `_meta` 映射到它）。
COURSE_META_FILENAME = "COURSE.md"

__all__ = [
    "CourseResourceInfo",
    "CourseResourceItem",
    "CourseResourceStorage",
    "CourseResourceStorageMeta",
    "precheck_content",
]


# ── helpers ───────────────────────────────────────────────────────────────

def _decode_path(path: str) -> tuple[str, str]:
    """把资源 path 解码为 (course_name, filename)。

    path 编码 `{course}/_meta` → 物理文件 `COURSE.md`；
    `{course}/{chapter_file}` → 物理文件 `{chapter_file}`。
    非法（空段/多段）返回 ("", "")。
    """
    course_name, _, tail = path.partition("/")
    if not course_name or not tail or "/" in tail:
        return "", ""
    filename = COURSE_META_FILENAME if tail == "_meta" else tail
    return course_name, filename


# ── 写通道：预检（course 领域规则，非通用；通用机制见 channels.text_edit）──────

def precheck_content(filename: str, content: str) -> None:
    """写前预检：落盘前在内存里校验，不过则抛 FileEditError（拒写）。

    规则（作者面硬约定）：
    - 内容以 ``---`` 行开头 ⇒ 必须是合法 frontmatter（成对 ``---``、YAML 可解析）；
      否则内容完全自由。
    - ``COURSE.md`` 附加：description 非空（课程列表/标题/反查的唯一承重字段）。

    坏 YAML 若落盘会让 refresh() 扫描降级跳过该文件（课程"消失"），
    故必须在门口拦，磁盘永远不出现扫不动的文件。
    """
    stripped = content.strip()
    fm: dict = {}
    if stripped.startswith("---"):
        parts = stripped.split("---", 2)
        if len(parts) < 3:
            raise FileEditError(
                "内容以 --- 行开头但 frontmatter 未闭合（缺第二个 --- 行）。"
                "补全 frontmatter，或不要以 --- 行开头。"
            )
        try:
            fm = yaml.safe_load(parts[1]) or {}
        except yaml.YAMLError as e:
            mark = getattr(e, "problem_mark", None)
            loc = f"frontmatter 第 {mark.line + 1} 行" if mark else "frontmatter"
            raise FileEditError(f"{loc} YAML 解析失败：{e}") from e
        if not isinstance(fm, dict):
            raise FileEditError("frontmatter 必须是 YAML 映射（key: value 形式）。")
    if filename == COURSE_META_FILENAME and not str(fm.get("description") or "").strip():
        raise FileEditError(
            "COURSE.md 的 frontmatter 必须含非空 description"
            "（课程列表、标题与反查全靠它承重）。"
        )



# ── Meta ──────────────────────────────────────────────────────────────────


class CourseResourceInfo(ResourceInfo):
    """moshi-course 资源元信息。

    一个类型覆盖两种资源：
    - 课程级 (path={course}/_meta): course_name, total_duration, chapter_count
    - 章节级 (path={course}/{file}): chapter_id, order
    """

    host: str = Field(default="workspace-courses")
    path: str = Field(default="")
    description: str = Field(default="")

    # 共用
    course_name: str = Field(default="")
    title: str = Field(default="")

    # 课程级字段
    total_duration: str = Field(default="")
    chapter_count: int = Field(default=0)
    # 课程 body（AIOS 知识背景），仅课程级有值
    knowledge: str = Field(default="")

    # 章节级字段
    chapter_id: str = Field(default="")
    order: int = Field(default=0)

    @classmethod
    def scheme(cls) -> str:
        return "moshi-course"

    @classmethod
    def scheme_description(cls) -> str:
        return "Moshi 导演模式课程资源 — 章节化演示剧本，含课程级元信息和章节级剧本数据"


# ── Item ──────────────────────────────────────────────────────────────────


class CourseResourceItem(ResourceItem[CourseResourceInfo, str]):
    """课程资源项。meta 立即可用，get() 返回文件内容（章节 markdown 或课程 body）。

    put 场景下由调用方构造：meta.path 定位目标，content 为待写磁盘原文。
    """

    def __init__(self, meta: CourseResourceInfo, content: str | None = None) -> None:
        self._meta = meta
        if content is not None:
            self._content = content

    @classmethod
    def meta_type(cls) -> type[CourseResourceInfo]:
        return CourseResourceInfo

    @property
    def info(self) -> CourseResourceInfo:
        return self._meta

    async def get(self) -> str:
        """返回文件磁盘原文（章节 md 或 COURSE.md），无文件路径时回退课程 knowledge。"""
        return getattr(self, "_content", self._meta.knowledge)


# ── Storage ───────────────────────────────────────────────────────────────


class CourseResourceStorage(ResourceStorage[CourseResourceInfo, str]):
    """moshi-course 资源存储。

    构造时注入 course_storage: Storage（寻址走 MOSS workspace 契约）。
    Storage 无目录遍历 API，故构造处一次性 .abspath() 转 pathlib 作 scan 根。
    scan() 扫描根下所有课程目录，结果全量缓存在内存（课程数据量小，百 KB 级）。
    """

    def __init__(
        self,
        course_storage: Storage,
        host: str = "workspace-courses",
        template_storage: Storage | None = None,
    ) -> None:
        self._host = host
        self._course_storage = course_storage
        self._template_storage = template_storage
        # Storage 无遍历 API：寻址收口在此，一次转 pathlib 作所有磁盘操作的根
        self._root: Path = course_storage.abspath()
        self._metas: list[CourseResourceInfo] = []
        self._by_path: dict[str, CourseResourceInfo] = {}
        self._file_paths: dict[str, Path] = {}  # path → 文件路径，供 item.get() 用
        self._scanned = False

    def _load_template(self, filename: str) -> str:
        """读建课脚手架模板。调用方须注入 template_storage。"""
        if self._template_storage is None:
            raise RuntimeError(
                "CourseResourceStorage: template_storage 未注入，无法建课。"
                "构造时传入 template_storage=storage 启用。"
            )
        return self._template_storage.get(filename).decode("utf-8")

    # ── class-level ──────────────────────────────────────────────────

    def scheme(self) -> str:
        return CourseResourceInfo.scheme()

    def scheme_description(self) -> str:
        return CourseResourceInfo.scheme_description()

    @property
    def host(self) -> str:
        return self._host

    # ── self-describing ──────────────────────────────────────────────

    def usage(self) -> str:
        lines = [
            f"moshi-course://{self._host} — Moshi 课程资源",
            "",
            "路径格式:",
            "  {course}/_meta          课程级元信息（描述、表演纪律、知识背景）",
            "  {course}/0X-chapter.md  章节剧本（含 frontmatter 元信息 + markdown 剧本）",
            "",
            f"已扫描课程 ({len(self._course_names())} 门):",
        ]
        for name in self._course_names():
            chapters = [m for m in self._metas if m.course_name == name and m.chapter_id]
            lines.append(f"  {name}: {len(chapters)} 章")
        lines.append("")
        lines.append("查询: keyword 匹配 description / title")
        return "\n".join(lines)

    async def help(self, question: str | None = None) -> str:
        if question is None:
            return self.usage()
        q = question.lower()
        if "locator" in q or "地址" in q:
            return (
                f"完整句柄格式: moshi-course://{self._host}/<course>/<path>\n"
                f"示例: moshi-course://{self._host}/show_moshi/_meta"
            )
        if "查询" in q or "搜索" in q or "query" in q:
            return "query 支持 keyword 匹配 description / title 字段，大小写不敏感。"
        return f"[moshi-course help] {question}\n概览:\n{self.usage()}"

    # ── CRUD ─────────────────────────────────────────────────────────

    async def list_infos(
        self, query: str | None = None, limit: int = -1
    ) -> Sequence[CourseResourceInfo]:
        self._ensure_scanned()
        if query is None:
            if limit < 0 or limit >= len(self._metas):
                return list(self._metas)
            return self._metas[:limit]

        q = query.lower()
        result: list[CourseResourceInfo] = []
        for m in self._metas:
            if q in m.description.lower() or q in m.title.lower():
                result.append(m)
                if limit >= 0 and len(result) >= limit:
                    break
        return result

    async def get(self, path: str) -> CourseResourceItem | None:
        self._ensure_scanned()
        meta = self._by_path.get(path)
        if meta is None:
            return None
        # 注入文件路径用于 get() 时读取内容
        file_path = self._file_paths.get(path)
        content = None
        if file_path and file_path.exists():
            content = file_path.read_text(encoding="utf-8")
        return CourseResourceItem(meta, content)

    async def put(self, item: ResourceItem[CourseResourceInfo, str]) -> str:
        """资源级写入口 = 课程主体增删（upsert 单文件）。

        从 item.info.path 解码 (course, filename)，item.get() 取磁盘原文，
        走 precheck_content → 落盘 → refresh，返回 locator。课程目录不存在则新建
        （put 是通用搬运入口，允许建课；与 bespoke create_course 的脚手架职责分开）。
        """
        meta = item.info
        course_name, filename = _decode_path(meta.path)
        if not course_name:
            raise FileEditError(
                f"put: 非法 path '{meta.path}'（应为 {{course}}/_meta 或 {{course}}/{{file}}）"
            )
        content = await item.get()
        precheck_content(filename, content)
        course_dir = self._root / course_name
        course_dir.mkdir(parents=True, exist_ok=True)
        (course_dir / filename).write_text(content, encoding="utf-8")
        self.refresh()
        return CourseResourceInfo(
            host=self._host, path=meta.path, description=meta.description
        ).locator

    async def delete(self, path: str) -> bool:
        """资源级删除 = 课程主体删除。

        删 {course}/_meta → 连同整个课程目录移除（课程主体消亡）；
        删 {course}/{file} → 仅移除该章节文件。命中返回 True，refresh 同步索引。
        """
        course_name, filename = _decode_path(path)
        if not course_name:
            return False
        course_dir = self._root / course_name
        if not course_dir.is_dir():
            return False
        if filename == COURSE_META_FILENAME:
            shutil.rmtree(course_dir)
            self.refresh()
            return True
        target = course_dir / filename
        if not target.is_file():
            return False
        target.unlink()
        self.refresh()
        return True

    # ── 脚手架建课（course 领域动作，非通用文件编辑）─────────────────
    #
    # 逐字编辑（read/write/edit）由通用 editor channel 的 pin 模型承担；
    # 建课是 course 领域专属脚手架（模板 + 双查重），留在这里。

    def create_course(self, name: str, description: str) -> None:
        """脚手架建课：目录 + COURSE.md + 01-all.md（格式示范级占位）→ refresh。

        - name + description 双查重，撞车抛 FileEditError（description 是
          反查的唯一结构化字段，必须可区分）；
        - 草稿标记【备课中】由模板写进 description，备完最后一步 edit 去掉；
        - 01-all.md 与 COURSE.md 同生 ⇒ ordered_ids 永不为空。
        """
        if not name.strip():
            raise FileEditError("课程名不能为空。")
        if "/" in name or "\\" in name or ".." in name:
            raise FileEditError(f"课程名非法：'{name}'（不得含路径分隔符/..）")
        desc = description.strip()
        if not desc:
            raise FileEditError("description 不能为空（课程列表与反查靠它承重）。")

        self._ensure_scanned()
        names = self._course_names()
        if name in names or (self._root / name).exists():
            raise FileEditError(
                f"课程「{name}」已存在（现有：{'、'.join(names)}）。改稿请 load_course。"
            )
        for m in self._metas:
            if m.chapter_id:
                continue
            existing = m.description.replace("【备课中】", "").strip()
            if existing == desc:
                raise FileEditError(
                    f"description 与课程「{m.course_name}」撞车。"
                    "description 是课程反查的唯一依据，请换一句可区分的简介。"
                )

        course_dir = self._root / name
        course_dir.mkdir(parents=True)
        (course_dir / COURSE_META_FILENAME).write_text(
            self._load_template("course_meta.md").format(description=desc), encoding="utf-8"
        )
        (course_dir / "01-all.md").write_text(
            self._load_template("course_chapter.md").format(name=name), encoding="utf-8"
        )
        self.refresh()

    # ── scan ─────────────────────────────────────────────────────────

    def scan(self) -> None:
        """扫描根目录下所有课程目录，构建 meta 索引。"""
        self._metas.clear()
        self._by_path.clear()
        self._file_paths.clear()

        if not self._root.exists():
            self._scanned = True
            return

        for course_dir in sorted(self._root.iterdir()):
            if not course_dir.is_dir():
                continue
            meta_file = course_dir / COURSE_META_FILENAME
            if not meta_file.exists():
                continue
            # per-course 容错：单个课程写坏（如 COURSE.md 坏 YAML）只跳过该课，不崩全局扫描
            try:
                self._scan_course(course_dir, meta_file)
            except Exception:
                logging.getLogger("moshi.course_storage").exception(
                    "跳过无法扫描的课程目录: %s", course_dir.name
                )

        self._scanned = True

    def refresh(self) -> None:
        """重新扫描（scan 的别名）。"""
        self.scan()

    def _ensure_scanned(self) -> None:
        if not self._scanned:
            self.scan()

    def _scan_course(self, course_dir: Path, meta_file: Path) -> None:
        """扫描单个课程目录。"""
        course_name = course_dir.name
        fm, knowledge = _split_frontmatter(meta_file.read_text())

        # 扫描章节文件（按文件名排序，0*.md）
        chapters: list[CourseResourceInfo] = []
        for pos, ch_file in enumerate(sorted(course_dir.glob("0*.md")), start=1):
            # per-file 容错：单个章节坏 YAML 只跳过该文件
            try:
                ch_fm, _ = _split_frontmatter(ch_file.read_text())
            except yaml.YAMLError:
                logging.getLogger("moshi.course_storage").warning(
                    "跳过 YAML 损坏的章节文件: %s", ch_file
                )
                continue
            # id/title/order 文件名回退：零 frontmatter 章节（单章新格式）以文件名身份入册
            ch_id = ch_fm.get("id") or ch_file.stem
            ch_title = ch_fm.get("title") or ch_file.stem
            ch_order = ch_fm.get("order", pos)

            path = f"{course_name}/{ch_file.name}"

            info = CourseResourceInfo(
                host=self._host,
                path=path,
                description=f"第{ch_order}章「{ch_title}」",
                course_name=course_name,
                title=ch_title,
                chapter_id=ch_id,
                order=ch_order,
            )
            chapters.append(info)
            self._metas.append(info)
            self._by_path[path] = info
            self._file_paths[path] = ch_file

        # 课程级 meta
        description = fm.get("description", course_name)
        meta_path = f"{course_name}/_meta"
        course_info = CourseResourceInfo(
            host=self._host,
            path=meta_path,
            description=description,
            course_name=course_name,
            title=description,
            total_duration=fm.get("total_duration", ""),
            chapter_count=len(chapters),
            knowledge=knowledge,
        )
        self._metas.append(course_info)
        self._by_path[meta_path] = course_info
        # 注册 COURSE.md 文件路径：get(_meta).get() 返回磁盘原文（备课态原文视图消费）
        self._file_paths[meta_path] = meta_file

    def _course_names(self) -> list[str]:
        """返回已扫描的课程名列表（去重，保持顺序）。"""
        seen = set()
        names = []
        for m in self._metas:
            if m.course_name and m.course_name not in seen and m.chapter_id == "":
                seen.add(m.course_name)
                names.append(m.course_name)
        return names


# ── Meta (Provider) ───────────────────────────────────────────────────────


class CourseResourceStorageMeta(ResourceStorageMeta):
    """注册 CourseResourceStorage 到 ResourceRegistry。

    同时实现 ResourceStorageMeta，可被 MOSS.manifests.resources / mode resources 扫描发现。
    """

    def __init__(
        self,
        host: str = "workspace-courses",
        assets_sub_path: str = "moshi_courses",
    ) -> None:
        self._host = host
        self._assets_sub_path = assets_sub_path

    def factory(self, con: IoCContainer) -> INSTANCE:
        from ghoshell_moss.contracts.workspace import Workspace

        workspace = con.force_fetch(Workspace)
        course_storage = workspace.assets().sub_storage(self._assets_sub_path)
        storage = CourseResourceStorage(course_storage, host=self._host)
        storage.scan()
        return storage

    # ── ResourceStorageMeta ──────────────────────────────────────────

    def scheme(self) -> str:
        return CourseResourceInfo.scheme()

    @property
    def host(self) -> str:
        return self._host

    def description(self) -> str:
        return "Moshi 导演模式课程资源存储 — 章节化演示剧本的扫描与管理"
