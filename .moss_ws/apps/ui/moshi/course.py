"""课程数据结构与加载逻辑。

数据模型（纯 dataclass，无外部依赖）：
- CourseMeta: 启动扫描时的轻量元信息
- Chapter: 单个章节的完整数据
- Course: 完整课程，含所有章节

加载方式：
- load_course(): 从 ResourceStorage 加载完整课程数据（标准路径）
"""

import yaml
from dataclasses import dataclass


@dataclass
class Chapter:
    """单个章节数据。章级元数据（主题/布局/时长）不进机制——语义在 body 里。"""
    id: str
    order: int
    title: str
    content: str   # chapter md body（已剥离 YAML frontmatter）
    path: str = ""  # storage 资源路径（如 静夜思/01-all.md），供磁盘重读定位


@dataclass
class CourseMeta:
    """启动时扫描的轻量元信息，不加载章节内容。"""
    chapter_count: int
    duration: str
    description: str = ""


@dataclass
class Course:
    """完整课程数据。name 是课程目录名——唯一身份，也是展示名。"""
    name: str
    knowledge: str         # COURSE.md body（AIOS 知识背景）
    chapters: dict[str, Chapter]
    ordered_ids: list[str]


def _split_frontmatter(text: str) -> tuple[dict, str]:
    """分离 YAML frontmatter 和 markdown body。"""
    text = text.strip()
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    try:
        result = yaml.safe_load(parts[1])
    except yaml.YAMLError:
        return {}, text
    if not isinstance(result, dict):
        return {}, text
    return result, parts[2].strip()


# ── 标准资源加载（从 ResourceStorage，完整 Course）──────────────────────────

async def load_course(storage, name: str) -> Course:
    """从资源存储加载完整课程数据。

    storage 需提供 list_infos() 和 get(path) 方法（即 ResourceStorage 接口）。
    标准路径：通过 CourseResourceStorage 获取，而非直接读文件。

    返回包含所有章节内容、表演纪律、知识背景的 Course 对象。
    """
    # 1. 获取所有资源元信息
    all_infos = await storage.list_infos()

    # 2. 筛选该课程的所有 infos（课程级 + 章节级）
    course_infos = [i for i in all_infos if i.course_name == name]
    if not course_infos:
        raise ValueError(f"课程 '{name}' 不存在")

    # 3. 分离课程级 meta（chapter_id 为空）和章节级 infos
    course_meta = None
    chapter_infos = []
    for info in course_infos:
        if info.chapter_id:
            chapter_infos.append(info)
        else:
            course_meta = info

    if course_meta is None:
        raise ValueError(f"课程 '{name}' 缺少课程元信息（COURSE.md）")

    # 4. 按 order 排序章节
    chapter_infos.sort(key=lambda i: i.order)

    # 5. 构建 Chapter 对象（从 storage 获取完整内容）
    chapters: dict[str, Chapter] = {}
    for info in chapter_infos:
        # 通过 storage 标准接口获取章节文件内容
        item = await storage.get(info.path)
        raw_content = await item.get() if item else ""

        # 剥离 YAML frontmatter，保留 markdown body
        _, body = _split_frontmatter(raw_content)

        chapters[info.chapter_id] = Chapter(
            id=info.chapter_id,
            order=info.order,
            title=info.title,
            content=body.strip(),
            path=info.path,
        )

    # 6. 组装 Course（表演纪律不再加载：新格式进 COURSE.md body「## 表演提示」，
    #    随 knowledge 常驻；遗留课 frontmatter performance.* 机制不读）
    ordered = sorted(chapters.values(), key=lambda c: c.order)

    return Course(
        name=name,
        knowledge=course_meta.knowledge,
        chapters=chapters,
        ordered_ids=[c.id for c in ordered],
    )
