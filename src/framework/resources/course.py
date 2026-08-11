"""CourseResourceStorage — moshi-course 资源存储后端（host + app 共享）.

基于 ghoshell_moss.contracts.resource 抽象实现。
scheme = "moshi-course", host = "workspace-courses".
path 编码: "{course_name}/_meta" (course 级) 或 "{course_name}/{chapter_file}" (章节级).

底层数据落在 workspace assets 的 moshi_courses/ 下：每个 course 一个目录，
COURSE.md 定义 course，0*.md 章节文件各自携带 YAML frontmatter。

寻址走 MOSS Storage 契约（构造时注入 course_storage: Storage）；Storage 无目录
遍历 API，故 scan() 在构造处一次性 .abspath() 转 pathlib 作遍历根。

本模块住在共享的 framework.resources，host 侧 mode 与 app 进程都能 import：
host 侧经 CourseResourceStorageMeta 注册进 ResourceRegistry（locator 可消费），
app 侧（moshi 创作）直接构造 storage 走 bespoke 写通道。
"""

import logging
import shutil
from pathlib import Path
from typing import Any, Literal, Sequence

import frontmatter
from ghoshell_moss.contracts import Storage
from ghoshell_moss.contracts.configs import ConfigType
from pydantic import BaseModel, Field

from ghoshell_moss.contracts.resource import (
    ResourceInfo,
    ResourceItem,
    ResourceStorage,
    ResourceStorageMeta,
)
from ghoshell_container import IoCContainer, INSTANCE

# course 级元信息的物理文件名（path token `_meta` 映射到它）。
COURSE_META_FILENAME = "COURSE.md"

__all__ = [
    "CourseMeta",
    "ChapterMeta",
    "CourseResourceInfo",
    "CourseResourceItem",
    "CourseResourceStorage",
    "CourseResourceStorageMeta",
    "CourseMetaTemplateConfig",
    "FileEditError",
    "precheck_content",
]


class CourseMetaTemplateConfig(ConfigType):
    """建课/建章模板版本：v2(默认)或 legacy(旧)。

    version 同时控制 create_course 的 course_meta 模板与 create_chapter 的章节模板：
    v2 章节模板带 `resources:` frontmatter（章节级资源声明），legacy 无
    (legacy 模板无 `resources:` frontmatter → 解析 [] → 不注入)。
    """

    version: Literal["v2", "legacy"] = "v2"

    @classmethod
    def conf_name(cls) -> str:
        return "course_meta_template"


class FileEditError(Exception):
    """文件编辑校验失败。message 面向 AI，channel 层直接转 Observe 报错。"""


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


# ── 写通道：预检（course 领域规则，非通用；逐字编辑机制已下放通用 editor channel）──────

def precheck_content(filename: str, content: str) -> None:
    """写前预检：落盘前在内存里校验，不过则抛 FileEditError（拒写）。

    规则（作者面硬约定）：
    - 内容以 ``---`` 行开头 ⇒ 必须是合法 frontmatter（成对 ``---``、YAML 可解析）；
      否则内容完全自由。
    - ``COURSE.md`` 附加：description 非空（course 列表/标题的展示字段；建课时可留空回退 course 名）。

    坏 YAML 若落盘会让 refresh() 扫描降级跳过该文件（course "消失"），
    故必须在门口拦，磁盘永远不出现扫不动的文件。
    """
    stripped = content.strip()
    fm: dict[str, Any] = {}
    if stripped.startswith("---"):
        try:
            post = frontmatter.loads(content)
            fm = dict(post.metadata) if post.metadata else {}
        except Exception as e:
            raise FileEditError(f"frontmatter 解析失败：{e}") from e
    if filename == COURSE_META_FILENAME and not str(fm.get("description") or "").strip():
        raise FileEditError(
            "COURSE.md 的 frontmatter 必须含非空 description"
            "（course 列表与标题展示全靠它承重）。"
        )


# ── Domain Models ──────────────────────────────────────────────────────────


class CourseMeta(BaseModel):
    """COURSE.md 完整承载：YAML frontmatter 元信息 + markdown 正文。

    frontmatter 字段（来自 COURSE.md 的 YAML 头）：
    - name:         course 名（回退为磁盘目录名）
    - description:  course 简介（course 列表/标题展示字段；建课时可留空）
    - total_duration: course 时长标注（如 "45min"），只作展示

    正文字段：
    - body:         剥离 frontmatter 后的 markdown 正文（AIOS 知识背景/大纲/表演提示）

    model_config["extra"] = "allow"：frontmatter 可含额外自由字段（如 tags/author），
    Pydantic 不丢弃、不报错，校验与序列化时保留。
    """

    name: str = Field(default="")
    description: str = Field(default="")
    total_duration: str = Field(default="")
    body: str = Field(default="")
    model_config = {"extra": "allow"}


class ChapterMeta(BaseModel):
    """章节模型：id 由文件名决定，元信息来自 frontmatter + body 正文。

    id:
        章节标识符，取文件名 stem（如 01-detail），不读 frontmatter。
    title / description:
        来自 frontmatter，均有文件名回退，零 frontmatter 章节也能入册。
    status:
        章节状态：draft（空章节）/ in-progress（有内容未确认）/ completed（确认落盘）。
        来自 frontmatter；缺失时默认为 in-progress（向前兼容老 course）。
    resources:
        本章资源依赖声明（frontmatter `resources:` 列表，为空即 `[]`）。
    body:
        剥离 frontmatter 后的 markdown 正文。

    model_config["extra"] = "allow"：frontmatter 可含额外自由字段，不丢弃不报错。
    """

    id: str = Field(default="")
    title: str = Field(default="")
    description: str = Field(default="")
    status: str = Field(default="")
    resources: list[str] = Field(default_factory=list)
    body: str = Field(default="")
    model_config = {"extra": "allow"}


# ── Resource Info ──────────────────────────────────────────────────────────


class CourseResourceInfo(ResourceInfo):
    """moshi-course 资源元信息。

    一条 CourseResourceInfo 代表一门完整 course ： course 承载 COURSE.md 全量，
    chapters 承载所有章节全量。
    """

    host: str = Field(default="workspace-courses")
    path: str = Field(default="")
    description: str = Field(default="")

    course: CourseMeta = Field(default_factory=CourseMeta)
    chapters: list[ChapterMeta] = Field(default_factory=list)

    def get_chapter(self, id: str) -> ChapterMeta | None:
        """按 ID 取章节，无匹配返回 None。"""
        return next((ch for ch in self.chapters if ch.id == id), None)

    @classmethod
    def scheme(cls) -> str:
        return "moshi-course"

    @classmethod
    def scheme_description(cls) -> str:
        return "Moshi 导演模式 course 资源 — 章节化演示 course，含 course 级元信息和章节级 course 正文"


# ── Item ──────────────────────────────────────────────────────────────────


class CourseResourceItem(ResourceItem[CourseResourceInfo, str]):
    """course 资源项。meta 立即可用，get() 返回文件内容（章节 markdown 或 course body）。

    put 场景下由调用方构造：meta.path 定位目标，content 为待写磁盘原文。
    """

    def __init__(self, meta: CourseResourceInfo, content: str = "") -> None:
        self._meta = meta
        self._content = content

    @classmethod
    def meta_type(cls) -> type[CourseResourceInfo]:
        return CourseResourceInfo

    @property
    def info(self) -> CourseResourceInfo:
        return self._meta

    async def get(self) -> str:
        return self._content


# ── Storage ───────────────────────────────────────────────────────────────


class CourseResourceStorage(ResourceStorage[CourseResourceInfo, str]):
    """moshi-course 资源存储。

    构造时注入 course_storage: Storage（寻址走 MOSS workspace 契约）。
    Storage 无目录遍历 API，故构造处一次性 .abspath() 转 pathlib 作 scan 根。
    scan() 扫描根下所有 course 目录，结果全量缓存在内存（course 数据量小，百 KB 级）。
    """

    def __init__(
        self,
        course_storage: Storage,
        host: str = "workspace-courses",
        template_storage: Storage | None = None,
        template_version: str = "v2",
    ) -> None:
        self._host = host
        self._course_storage = course_storage
        self._template_storage = template_storage
        self._template_version = template_version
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
            f"moshi-course://{self._host} — Moshi course 资源",
            "",
            "路径格式:",
            "  {course}/_meta          course 级元信息（描述、表演纪律、知识背景）",
            "  {course}/0X-chapter.md  章节 course（含 frontmatter 元信息 + markdown course 正文）",
            "",
            f"已扫描 course ({len(self._course_names())} 个):",
        ]
        for name in self._course_names():
            info = next((m for m in self._metas if m.course.name == name), None)
            count = len(info.chapters) if info else 0
            lines.append(f"  {name}: {count} 章")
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
            if q in m.description.lower() or q in m.course.name.lower():
                result.append(m)
                if limit >= 0 and len(result) >= limit:
                    break
        return result

    async def get(self, path: str) -> CourseResourceItem | None:
        self._ensure_scanned()
        meta = self._by_path.get(path)
        if meta is None:
            return None
        file_path = self._file_paths.get(path)
        if not file_path or not file_path.exists():
            return None
        content = file_path.read_text(encoding="utf-8")
        return CourseResourceItem(meta, content)

    async def put(self, item: ResourceItem[CourseResourceInfo, str]) -> str:
        """资源级写入口 = course 主体增删（upsert 单文件）。

        从 item.info.path 解码 (course, filename)，item.get() 取磁盘原文，
        走 precheck_content → 落盘 → refresh，返回 locator。course 目录不存在则新建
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
        """资源级删除 = course 主体删除。

        删 {course}/_meta → 连同整个 course 目录移除（course 主体消亡）；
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

    def create_course(self, name: str, description: str = "") -> None:
        """脚手架建课：目录 + COURSE.md → refresh。

        - description 可选，留空回退为 course 名（course 身份 = 目录名，不依赖 description 反查）；
        - 模板不写草稿标记——机制不强制，AI 想标自己写；
        - 章节通过 create_chapter 另行创建。
        """
        if not name.strip():
            raise FileEditError("course 名不能为空。")
        if "/" in name or "\\" in name or ".." in name:
            raise FileEditError(f"course 名非法：'{name}'（不得含路径分隔符/..）")
        desc = description.strip() or name

        self._ensure_scanned()
        names = self._course_names()
        if name in names or (self._root / name).exists():
            raise FileEditError(
                f"course 「{name}」已存在（现有：{'、'.join(names)}）。改稿请 load_course。"
            )

        course_dir = self._root / name
        course_dir.mkdir(parents=True)
        template_name = (
            "course_meta.v2.md" if self._template_version == "v2" else "course_meta.md"
        )
        (course_dir / COURSE_META_FILENAME).write_text(
            self._load_template(template_name).format(
                name=name, description=desc, total_duration=""
            ), encoding="utf-8"
        )
        self.refresh()

    def create_chapter(self, course_name: str, name: str, description: str = "") -> None:
        """在指定 course 下新建章节文件（脚手架模板占位）→ refresh。

        order 自增，文件名自动编为 0{order}-{name}.md。
        AI 只需给语义名（如 "detail"、"overview"），不用数序号。

        Args:
            course_name: course 目录名。
            name: 章节语义名（不含序号，如 "detail"）。带 ".md" 后缀时自动剥除。
            description: 章节简介（写入 frontmatter description）。
        """
        name = name[:-3] if name.endswith(".md") else name
        course_dir = self._root / course_name
        if not course_dir.is_dir():
            raise FileEditError(f"course '{course_name}' 不存在。请先 create_course。")
        existing = list(course_dir.glob(f"[0-9]*-{name}.md"))
        if existing:
            raise FileEditError(f"章节 '{name}' 已存在（{existing[0].name}），请直接编辑该章节文件而非重复创建。")
        next_order = len(list(course_dir.glob("0*.md"))) + 1
        filename = f"0{next_order}-{name}.md"
        target = course_dir / filename
        template_name = (
            "course_chapter.v2.md" if self._template_version == "v2" else "course_chapter.md"
        )
        target.write_text(
            self._load_template(template_name).format(
                title=name, description=description
            ),
            encoding="utf-8",
        )
        self.refresh()

    def course_dir(self, name: str) -> Path:
        return self._root / name

    def read_course(self, name: str) -> CourseResourceInfo | None:
        """从磁盘重读单个 course（不写缓存索引）。

        K8：moshi 每轮 context 重读当前 course，保证外部 file_editor 编辑后
        overview/detail 是磁盘最新投影。course 目录不存在或解析失败返回 None。
        """
        course_dir = self._root / name
        meta_file = course_dir / COURSE_META_FILENAME
        if not course_dir.is_dir() or not meta_file.exists():
            return None
        try:
            return self._parse_course(course_dir, meta_file)
        except Exception:
            logging.getLogger("moshi.course_storage").exception(
                "重读 course 失败: %s", name
            )
            return None

    # ── scan ─────────────────────────────────────────────────────────

    def scan(self) -> None:
        """扫描根目录下所有 course 目录，构建 meta 索引。"""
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
            # per-course 容错：单个 course 写坏（如 COURSE.md 坏 YAML）只跳过该 course，不崩全局扫描
            try:
                self._scan_course(course_dir, meta_file)
            except Exception:
                logging.getLogger("moshi.course_storage").exception(
                    "跳过无法扫描的 course 目录: %s", course_dir.name
                )

        self._scanned = True

    def refresh(self) -> None:
        """重新扫描（scan 的别名）。"""
        self.scan()

    def _ensure_scanned(self) -> None:
        if not self._scanned:
            self.scan()

    def _parse_course(self, course_dir: Path, meta_file: Path) -> CourseResourceInfo:
        """纯解析单个 course（frontmatter + 章节），不写缓存索引。

        供 _scan_course（scan 缓存路径）与 read_course（每轮最新投影）共用，
        保证两条读取路径的解析结果一致。
        """
        course_name = course_dir.name
        raw = meta_file.read_text()
        post = frontmatter.loads(raw)
        fm: dict = dict(post.metadata) if post.metadata else {}
        body = post.content.strip() if post.content else ""

        name = fm.get("name") or course_name
        description = fm.get("description") or ""
        total_duration = str(fm.get("total_duration") or "")

        # 扫描章节文件（按文件名排序，0*.md）
        chapter_metas: list[ChapterMeta] = []
        for pos, ch_file in enumerate(sorted(course_dir.glob("0*.md")), start=1):
            # per-file 容错：单个章节坏数据只跳过该文件，不拖垮整个 course
            try:
                ch_raw = ch_file.read_text()
                ch_post = frontmatter.loads(ch_raw)
                ch_fm: dict = dict(ch_post.metadata) if ch_post.metadata else {}
                ch_body = ch_post.content.strip() if ch_post.content else ""
            except Exception:
                logging.getLogger("moshi.course_storage").warning(
                    "跳过无法解析的章节文件: %s", ch_file, exc_info=True
                )
                continue
            # id 即文件名 stem（不由 frontmatter 声明）；title 文件名回退
            ch_id = ch_file.stem
            ch_title = ch_fm.get("title") or ch_file.stem
            ch_description = ch_fm.get("description") or ""
            ch_status = ch_fm.get("status") or "in-progress"
            # 本章资源声明：防御式提取——非 list → []；列表项只收非空字符串
            # （空项 `- `/`- # 注释` 解析为 None，须滤掉，不能产出 "None" locator）
            ch_raw_resources = ch_fm.get("resources")
            if isinstance(ch_raw_resources, list):
                ch_resources = [
                    r for r in ch_raw_resources if isinstance(r, str) and r.strip()
                ]
            else:
                ch_resources = []

            chapter_metas.append(ChapterMeta(
                id=ch_id,
                title=ch_title,
                description=ch_description,
                status=ch_status,
                resources=ch_resources,
                body=ch_body,
            ))

        # course 级 meta（章节已按文件名排序，消费方可直接遍历）
        meta_path = f"{course_name}/_meta"
        return CourseResourceInfo(
            host=self._host,
            path=meta_path,
            description=description,
            course=CourseMeta(
                name=name,
                description=description,
                total_duration=total_duration,
                body=body,
            ),
            chapters=chapter_metas,
        )

    def _scan_course(self, course_dir: Path, meta_file: Path) -> None:
        """扫描单个 course 目录（解析 + 写缓存索引）。"""
        course_info = self._parse_course(course_dir, meta_file)
        course_name = course_info.course.name
        dir_name = course_dir.name
        # 为 get(chapter_path) 兼容：注册轻量条目到 _by_path 和 _file_paths
        for pos, ch in enumerate(course_info.chapters, start=1):
            ch_path = f"{dir_name}/{ch.id}.md"
            self._by_path[ch_path] = CourseResourceInfo(
                host=self._host,
                path=ch_path,
                description=f"第{pos}章「{ch.title}」",
                course=CourseMeta(name=course_name),
            )
            self._file_paths[ch_path] = course_dir / f"{ch.id}.md"
        meta_path = f"{dir_name}/_meta"
        self._metas.append(course_info)
        self._by_path[meta_path] = course_info
        self._file_paths[meta_path] = meta_file

    def _course_names(self) -> list[str]:
        """返回已扫描的 course 名列表（去重，保持顺序）。"""
        seen = set()
        names = []
        for m in self._metas:
            n = m.course.name
            if n and n not in seen:
                seen.add(n)
                names.append(n)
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
        return "Moshi 导演模式 course 资源存储 — 章节化演示 course 的扫描与管理"
