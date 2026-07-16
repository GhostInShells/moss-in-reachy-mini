"""CourseResourceStorage — moshi-course 资源存储后端（host + app 共享）.

基于 ghoshell_moss.contracts.resource 抽象实现。
scheme = "moshi-course", host = "workspace-courses".
path 编码: "{course_name}/_meta" (课程级) 或 "{course_name}/{chapter_file}" (章节级).

底层数据落在 workspace assets 的 moshi_courses/ 下：每个课程一个目录，
.meta.md 定义课程，0*.md 章节文件各自携带 YAML frontmatter。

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

__all__ = [
    "CourseResourceInfo",
    "CourseResourceItem",
    "CourseResourceStorage",
    "CourseResourceStorageMeta",
    "CourseWriteError",
    "parse_search_replace_block",
    "precheck_content",
    "section_titles",
    "match_sections",
]


# ── helpers ───────────────────────────────────────────────────────────────

def _split_frontmatter(text: str) -> tuple[dict, str]:
    """分离 YAML frontmatter 和 markdown body。"""
    text = text.strip()
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    return yaml.safe_load(parts[1]) or {}, parts[2].strip()


def _decode_path(path: str) -> tuple[str, str]:
    """把资源 path 解码为 (course_name, filename)。

    path 编码 `{course}/_meta` → 物理文件 `.meta.md`；
    `{course}/{chapter_file}` → 物理文件 `{chapter_file}`。
    非法（空段/多段）返回 ("", "")。
    """
    course_name, _, tail = path.partition("/")
    if not course_name or not tail or "/" in tail:
        return "", ""
    filename = ".meta.md" if tail == "_meta" else tail
    return course_name, filename


# ── 写通道：预检、异常与显示助手 ──────────────────────────────────────────

class CourseWriteError(Exception):
    """课程写通道校验失败。message 面向 AI，channel 层直接转 Observe 报错。"""


def precheck_content(filename: str, content: str) -> None:
    """写前预检：落盘前在内存里校验，不过则抛 CourseWriteError（拒写）。

    规则（作者面硬约定）：
    - 内容以 ``---`` 行开头 ⇒ 必须是合法 frontmatter（成对 ``---``、YAML 可解析）；
      否则内容完全自由。
    - ``.meta.md`` 附加：description 非空（课程列表/标题/反查的唯一承重字段）。

    坏 YAML 若落盘会让 refresh() 扫描降级跳过该文件（课程"消失"），
    故必须在门口拦，磁盘永远不出现扫不动的文件。
    """
    stripped = content.strip()
    fm: dict = {}
    if stripped.startswith("---"):
        parts = stripped.split("---", 2)
        if len(parts) < 3:
            raise CourseWriteError(
                "内容以 --- 行开头但 frontmatter 未闭合（缺第二个 --- 行）。"
                "补全 frontmatter，或不要以 --- 行开头。"
            )
        try:
            fm = yaml.safe_load(parts[1]) or {}
        except yaml.YAMLError as e:
            mark = getattr(e, "problem_mark", None)
            loc = f"frontmatter 第 {mark.line + 1} 行" if mark else "frontmatter"
            raise CourseWriteError(f"{loc} YAML 解析失败：{e}") from e
        if not isinstance(fm, dict):
            raise CourseWriteError("frontmatter 必须是 YAML 映射（key: value 形式）。")
    if filename == ".meta.md" and not str(fm.get("description") or "").strip():
        raise CourseWriteError(
            ".meta.md 的 frontmatter 必须含非空 description"
            "（课程列表、标题与反查全靠它承重）。"
        )


def section_titles(text: str) -> list[str]:
    """提取 ``## `` 节标题。

    纯显示助手：只服务自校环报告与 edit 报错坐标，不进索引、不产生 id，
    零标题的文件完全合法（此时返回空列表，报告退化为只报课程有效）。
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
    标记不成对 / SEARCH 空 / 正文含标记均抛 CourseWriteError 并附可操作指引。
    """
    if not text:
        raise CourseWriteError("SEARCH/REPLACE 块为空。")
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
                raise CourseWriteError(
                    "SEARCH/REPLACE 块含多个 <<<<<<< SEARCH 标记，请只保留一个。"
                )
            search_at = i
        elif s == _DIVIDER:
            if divider_at is not None:
                raise CourseWriteError(
                    "SEARCH/REPLACE 块含多个 ======= 分隔线，请只保留一个。"
                )
            divider_at = i
        elif s == _REPLACE_MARKER:
            if replace_at is not None:
                raise CourseWriteError(
                    "SEARCH/REPLACE 块含多个 >>>>>>> REPLACE 标记，请只保留一个。"
                )
            replace_at = i

    if search_at is None:
        raise CourseWriteError(
            "SEARCH/REPLACE 块缺少开标记 <<<<<<< SEARCH。"
            "格式：<<<<<<< SEARCH\\n原文\\n=======\\n新文\\n>>>>>>> REPLACE"
        )
    if divider_at is None:
        raise CourseWriteError(
            "SEARCH/REPLACE 块缺少分隔线 =======。"
            "格式：<<<<<<< SEARCH\\n原文\\n=======\\n新文\\n>>>>>>> REPLACE"
        )
    if replace_at is None:
        raise CourseWriteError(
            "SEARCH/REPLACE 块缺少闭标记 >>>>>>> REPLACE。"
            "格式：<<<<<<< SEARCH\\n原文\\n=======\\n新文\\n>>>>>>> REPLACE"
        )
    if not (search_at < divider_at < replace_at):
        raise CourseWriteError(
            "SEARCH/REPLACE 块标记顺序错误，应为"
            " <<<<<<< SEARCH → ======= → >>>>>>> REPLACE。"
        )

    old_text = "\n".join(lines[search_at + 1 : divider_at])
    new_text = "\n".join(lines[divider_at + 1 : replace_at])
    if not old_text:
        raise CourseWriteError(
            "SEARCH/REPLACE 块的 SEARCH 段为空——没有锚点，无法校验替换意图。"
            "请在 <<<<<<< SEARCH 和 ======= 之间填入要替换的原文（逐字复制）。"
        )
    return old_text, new_text


# 脚手架模板（create_course 由机制渲染，AI 的创作从"填模板"开始）
_META_TEMPLATE = """\
---
description: {description}
---

## 大纲

（与人商定后 write 本文件：一段一行，只写故事走向，不写逐拍细节）

## 素材索引

（素材语义索引：`locator — 一句话语义`，讲课时联想渲染的依据）

## 表演提示

（课程特有的配速细节、素材容错；谁讲/何时停归状态纪律管，不写在这里）
"""

_CHAPTER_TEMPLATE = """\
# {name}

（剧本详文。大纲定稿后 write 本文件为节骨架：每个大纲行一个 `## 大纲行标题` +
（待填），再逐节 edit 换详文。本文件无 frontmatter，正文格式自由。）

## 示例节标题

（待填）
"""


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
        """返回文件磁盘原文（章节 md 或 .meta.md），无文件路径时回退课程 knowledge。"""
        return getattr(self, "_content", self._meta.knowledge)


# ── Storage ───────────────────────────────────────────────────────────────


class CourseResourceStorage(ResourceStorage[CourseResourceInfo, str]):
    """moshi-course 资源存储。

    构造时注入 course_storage: Storage（寻址走 MOSS workspace 契约）。
    Storage 无目录遍历 API，故构造处一次性 .abspath() 转 pathlib 作 scan 根。
    scan() 扫描根下所有课程目录，结果全量缓存在内存（课程数据量小，百 KB 级）。
    """

    def __init__(self, course_storage: Storage, host: str = "workspace-courses") -> None:
        self._host = host
        self._course_storage = course_storage
        # Storage 无遍历 API：寻址收口在此，一次转 pathlib 作所有磁盘操作的根
        self._root: Path = course_storage.abspath()
        self._metas: list[CourseResourceInfo] = []
        self._by_path: dict[str, CourseResourceInfo] = {}
        self._file_paths: dict[str, Path] = {}  # path → 文件路径，供 item.get() 用
        self._scanned = False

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
            raise CourseWriteError(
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
        if filename == ".meta.md":
            shutil.rmtree(course_dir)
            self.refresh()
            return True
        target = course_dir / filename
        if not target.is_file():
            return False
        target.unlink()
        self.refresh()
        return True

    # ── 写通道（moshi 备课态专用，channel 命令做门面）─────────────────
    #
    # bespoke 局部编辑门面：改课程内具体文件，与资源级 put/delete（课程主体增删）
    # 是两个层次。后续将抽成通用「文件修改 channel」，届时这些方法退场。

    def _resolve_file(
        self, course_name: str, filename: str, must_exist: bool
    ) -> Path:
        """校验并解析课程文件路径。校验不过抛 CourseWriteError。

        - 拒路径穿越：course_name/filename 含 ``/`` 或 ``..`` 即报错；
        - filename 白名单：``.meta.md`` 或 ``0*.md``——写扫描通配罩不住的
          文件名 = 静默消失的新形态，在门口拦。
        """
        for label, val in (("course_name", course_name), ("filename", filename)):
            if not val or "/" in val or "\\" in val or ".." in val:
                raise CourseWriteError(f"{label} 非法：'{val}'（不得为空或含路径分隔符/..）")
        if filename != ".meta.md" and not (
            filename.startswith("0") and filename.endswith(".md")
        ):
            raise CourseWriteError(
                f"文件名 '{filename}' 不在白名单（.meta.md 或 0*.md）——"
                "扫描通配罩不住的文件写进去会静默消失。"
            )
        course_dir = self._root / course_name
        if not course_dir.is_dir():
            names = "、".join(self._course_names()) or "（无）"
            raise CourseWriteError(
                f"课程「{course_name}」不存在。现有课程：{names}。新课请先 create_course。"
            )
        path = course_dir / filename
        if must_exist and not path.is_file():
            raise CourseWriteError(f"文件 {course_name}/{filename} 不存在。")
        return path

    def read_file(self, course_name: str, filename: str) -> str:
        """读课程文件磁盘原文（edit 的匹配基准面）。"""
        return self._resolve_file(course_name, filename, must_exist=True).read_text(
            encoding="utf-8"
        )

    def write_file(self, course_name: str, filename: str, content: str) -> None:
        """写课程文件：写前预检 → 落盘 → refresh（更新 available 索引）。

        预检不过抛 CourseWriteError，磁盘不动。channel 层负责条件 reload
        与 Observe 报告（自校环的后半段）。
        """
        path = self._resolve_file(course_name, filename, must_exist=False)
        precheck_content(filename, content)
        path.write_text(content, encoding="utf-8")
        self.refresh()

    def create_course(self, name: str, description: str = "") -> None:
        """脚手架建课：目录 + .meta.md + 01-all.md（格式示范级占位）→ refresh。

        - 课程身份是目录名（name），name 查重，撞车抛 CourseWriteError；
        - description 可选——建课时课还没内容，简介本就写不出来，备课中再补；
          留空回退为课程名（.meta.md 的 description 不允许为空）；
        - 01-all.md 与 .meta.md 同生 ⇒ ordered_ids 永不为空。
        """
        if not name.strip():
            raise CourseWriteError("课程名不能为空。")
        if "/" in name or "\\" in name or ".." in name:
            raise CourseWriteError(f"课程名非法：'{name}'（不得含路径分隔符/..）")
        desc = description.strip() or name.strip()

        self._ensure_scanned()
        names = self._course_names()
        if name in names or (self._root / name).exists():
            raise CourseWriteError(
                f"课程「{name}」已存在（现有：{'、'.join(names)}）。改稿请 load_course。"
            )

        course_dir = self._root / name
        course_dir.mkdir(parents=True)
        (course_dir / ".meta.md").write_text(
            _META_TEMPLATE.format(description=desc), encoding="utf-8"
        )
        (course_dir / "01-all.md").write_text(
            _CHAPTER_TEMPLATE.format(name=name), encoding="utf-8"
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
            meta_file = course_dir / ".meta.md"
            if not meta_file.exists():
                continue
            # per-course 容错：单个课程写坏（如 .meta.md 坏 YAML）只跳过该课，不崩全局扫描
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
        # 注册 .meta.md 文件路径：get(_meta).get() 返回磁盘原文（备课态原文视图消费）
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
