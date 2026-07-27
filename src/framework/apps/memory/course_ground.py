"""Moshi course Ground lifecycle for the Reachy Mini compatibility period.

The course directory is a project Ground: ``COURSE.md`` and chapter files are
the durable project material, while ``.moshi-current.md`` is the small mutable
focus document that tells the model which state/chapter is active.

TODO(moss-main-rejoin): 这是 Reachy Mini 临时使用的生命周期粘合层。Reachy
回合 MOSShell main 后，应改用主线 Project Ground/channel 装配；替换时必须保持
现有课程 ``GROUND.md`` 有效，并迁移运行时焦点文件，不能删除课程已有的 Ground 约定。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .upstream_compat.ground import DefaultGroundSet

_GROUND_FILE = "GROUND.md"
_FOCUS_FILE = ".moshi-current.md"


class MoshiCourseGround:
    """Own exactly one active course Ground for a Moshi channel instance."""

    def __init__(self, courses_root: str | Path) -> None:
        self._courses_root = Path(courses_root).resolve()
        self._grounds = DefaultGroundSet(workspace_root=self._courses_root)
        self._ground = None
        self._course_name = ""

    @property
    def course_name(self) -> str:
        return self._course_name

    async def activate(
        self,
        course_name: str,
        *,
        state: str,
        chapter_id: str,
        chapter_title: str = "",
    ) -> None:
        """Open one course and publish its current focus atomically."""

        course_dir = (self._courses_root / course_name).resolve()
        try:
            course_dir.relative_to(self._courses_root)
        except ValueError as exc:
            raise ValueError(f"course path escapes course root: {course_name!r}") from exc
        if not course_dir.is_dir():
            raise FileNotFoundError(course_dir)

        if self._ground is not None and self._course_name != course_name:
            await self.close()
        self._ensure_ground_document(course_dir, course_name)
        self._course_name = course_name
        self._write_focus(
            course_dir,
            state=state,
            chapter_id=chapter_id,
            chapter_title=chapter_title,
        )
        if self._ground is None:
            self._ground = await self._grounds.open(
                course_dir,
                label=f"moshi-course-{course_name}",
            )

    async def update_focus(
        self,
        *,
        state: str,
        chapter_id: str,
        chapter_title: str = "",
    ) -> None:
        if self._ground is None:
            return
        self._write_focus(
            self._ground.root,
            state=state,
            chapter_id=chapter_id,
            chapter_title=chapter_title,
        )

    async def frame(self) -> str:
        if self._ground is None:
            return ""
        return await self._ground.context()

    async def chain_text(self) -> str:
        if self._ground is None:
            return ""
        return await self._ground.chain_text()

    async def close(self) -> None:
        if self._ground is None:
            return
        label = self._ground.label
        await self._grounds.close(label)
        self._ground = None
        self._course_name = ""

    @staticmethod
    def _write_atomic(path: Path, content: str) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)

    def _ensure_ground_document(self, course_dir: Path, course_name: str) -> None:
        path = course_dir / _GROUND_FILE
        if path.exists():
            return
        # file pin 暴露有界正文；glob 只暴露完整章节清单，避免每一帧都加载
        # 所有章节正文。
        document = f"""\
---
$id: {json.dumps(f"reachy://moshi/course/{course_name}", ensure_ascii=False)}
label: {json.dumps(f"moshi-course-{course_name}", ensure_ascii=False)}
pins:
  - verb: file
    label: course_manifest
    arguments:
      path: "$GROUND/COURSE.md"
      budget: 5000
    description: "Course identity, overview, and durable authoring context"
  - verb: glob
    label: chapter_inventory
    arguments:
      pattern: "$GROUND/0*.md"
      limit: 100
    description: "Ordered course chapter files"
  - verb: file
    label: current_focus
    arguments:
      path: "$GROUND/{_FOCUS_FILE}"
      budget: 1200
    description: "Current Moshi state and chapter focus"
---

# Moshi course ground

This field is the current working surface for one course. The course files are
the source of truth; the focus document is runtime state and may be redrawn.
"""
        self._write_atomic(path, document)

    def _write_focus(
        self,
        course_dir: Path,
        *,
        state: str,
        chapter_id: str,
        chapter_title: str,
    ) -> None:
        def bounded(value: str) -> str:
            return " ".join(value.split())[:300]

        content = (
            "# Current Moshi course focus\n\n"
            f"- Course: {bounded(self._course_name) or '(opening)'}\n"
            f"- State: {bounded(state) or 'default'}\n"
            f"- Chapter ID: {bounded(chapter_id) or '(none)'}\n"
            f"- Chapter title: {bounded(chapter_title) or '(none)'}\n"
        )
        self._write_atomic(course_dir / _FOCUS_FILE, content)
