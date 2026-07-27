"""工具箱抽屉 — tools/*_importer 三件套的原生集成。

右侧滑出的材质面板（Apple sheet 隐喻），默认收起，由 ShellButtons 的
+ 钮唤出。三个导入工具共用一个 ImporterPane 表单：
目录 / host / 进度 / 状态。

导入逻辑与 tools/audio_importer、image_importer、video_importer 的
main.py 保持一致（同样的 storage 类 + 去重规则），在 moshi 进程内
后台线程执行，进度经 Qt signal 回主线程。
"""

import asyncio
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import (
    QEasingCurve, QObject, QPoint, QPropertyAnimation, Qt, QTimer, Signal,
)
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QProgressBar, QPushButton, QScrollArea, QStackedWidget,
    QVBoxLayout, QWidget,
)

from framework.resources.local_audio import (
    _AUDIO_EXTENSIONS, LocalAudioInfo, LocalAudioItem, LocalAudioStorage,
)
from framework.resources.local_video import (
    _VIDEO_EXTENSIONS, LocalVideoInfo, LocalVideoItem, LocalVideoStorage,
)
from ghoshell_moss.core.resources.local_image import (
    LocalImageInfo, LocalImageItem, LocalImageStorage,
)

from . import theme

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".ico"}

ProgressFn = Callable[[int, int, str, str], None]


def scan_files(directory: Path, extensions) -> list[Path]:
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    ]
    return sorted(files)


async def _import_items(storage, paths: list[Path], make_item,
                        on_progress: ProgressFn) -> dict:
    """与 tools/*_importer 相同的导入循环：按 file_name 去重 + storage.put。"""
    stats = {"imported": 0, "skipped": 0, "errors": 0}
    all_infos = await storage.list_infos(limit=-1)
    existing = {m.file_name for m in all_infos}

    for i, path in enumerate(paths):
        name = path.name
        if name in existing:
            stats["skipped"] += 1
            on_progress(i, len(paths), name, "跳过（已存在）")
            continue
        try:
            locator = await storage.put(make_item(path))
            existing.add(name)
            stats["imported"] += 1
            on_progress(i, len(paths), name, f"ok → {locator}")
        except Exception as exc:
            stats["errors"] += 1
            on_progress(i, len(paths), name, f"错误: {exc}")
    return stats


def _desc(path: Path) -> str:
    return path.stem.replace("_", " ").replace("-", " ")


def _info_entry(info) -> tuple[str, str, str]:
    """资源列表行数据：(path 键, 展示名, 描述)。path 是 storage.delete 的键。"""
    path = getattr(info, "path", "") or getattr(info, "file_name", "")
    name = getattr(info, "file_name", "") or path
    desc = (getattr(info, "description", "") or "").strip()
    return path, name, desc


def _audio_storage(assets_root: Path, host: str) -> LocalAudioStorage:
    return LocalAudioStorage(assets_root / "audios", host=host)


def _image_storage(assets_root: Path, host: str) -> LocalImageStorage:
    return LocalImageStorage(assets_root / "pil-images", host=host)


def _video_storage(assets_root: Path, host: str) -> LocalVideoStorage:
    return LocalVideoStorage(assets_root / "videos", host=host)


async def _import_audio(assets_root: Path, directory: Path, host: str,
                        on_progress: ProgressFn) -> dict:
    storage = _audio_storage(assets_root, host)
    paths = scan_files(directory, _AUDIO_EXTENSIONS)

    def make(p: Path):
        return LocalAudioItem(LocalAudioInfo(path=p.name, description=_desc(p)), p)

    return await _import_items(storage, paths, make, on_progress)


async def _import_image(assets_root: Path, directory: Path, host: str,
                        on_progress: ProgressFn) -> dict:
    storage = _image_storage(assets_root, host)
    paths = scan_files(directory, _IMAGE_EXTENSIONS)

    def make(p: Path):
        meta = LocalImageInfo(path=p.name, file_name=p.name,
                              description=_desc(p), tags=[])
        return LocalImageItem(meta, str(p))

    return await _import_items(storage, paths, make, on_progress)


async def _import_video(assets_root: Path, directory: Path, host: str,
                        on_progress: ProgressFn) -> dict:
    storage = _video_storage(assets_root, host)
    paths = scan_files(directory, _VIDEO_EXTENSIONS)

    def make(p: Path):
        return LocalVideoItem(LocalVideoInfo(path=p.name, description=_desc(p)), p)

    return await _import_items(storage, paths, make, on_progress)


StorageFactory = Callable[[Path, str], object]


@dataclass(frozen=True)
class ToolSpec:
    id: str
    title: str
    hint: str
    extensions: frozenset
    importer: Callable[[Path, Path, str, ProgressFn], Awaitable[dict]]
    storage: StorageFactory


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        id="audio", title="音频", hint="MP3 / WAV / FLAC / OGG / M4A …",
        extensions=frozenset(_AUDIO_EXTENSIONS), importer=_import_audio,
        storage=_audio_storage,
    ),
    ToolSpec(
        id="image", title="图片", hint="PNG / JPG / WEBP / GIF …",
        extensions=frozenset(_IMAGE_EXTENSIONS), importer=_import_image,
        storage=_image_storage,
    ),
    ToolSpec(
        id="video", title="视频", hint="MP4 / MOV / WEBM / MKV …",
        extensions=frozenset(_VIDEO_EXTENSIONS), importer=_import_video,
        storage=_video_storage,
    ),
)


class _ImportWorker(QObject):
    """后台线程跑 async 导入，进度/结果经 signal 回主线程。"""

    progress = Signal(int, int, str, str)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, spec: ToolSpec, assets_root: Path, directory: Path,
                 host: str, parent: QObject | None = None):
        super().__init__(parent)
        self._spec = spec
        self._assets_root = assets_root
        self._directory = directory
        self._host = host

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            stats = asyncio.run(
                self._spec.importer(
                    self._assets_root, self._directory, self._host,
                    self.progress.emit,
                )
            )
            self.done.emit(stats)
        except Exception as exc:
            self.failed.emit(str(exc))


class _ListWorker(QObject):
    """后台线程拉取 storage.list_infos，行文案经 signal 回主线程。"""

    done = Signal(list)
    failed = Signal(str)

    def __init__(self, storage, parent: QObject | None = None):
        super().__init__(parent)
        self._storage = storage

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            infos = asyncio.run(self._storage.list_infos(limit=-1))
            self.done.emit([_info_entry(m) for m in infos])
        except Exception as exc:
            self.failed.emit(str(exc))


class _DeleteWorker(QObject):
    """后台线程跑 storage.delete，结果经 signal 回主线程。"""

    done = Signal(str, bool)
    failed = Signal(str)

    def __init__(self, storage, path: str, parent: QObject | None = None):
        super().__init__(parent)
        self._storage = storage
        self._path = path

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            found = asyncio.run(self._storage.delete(self._path))
            self.done.emit(self._path, found)
        except Exception as exc:
            self.failed.emit(str(exc))


class _BundleWorker(QObject):
    """后台线程跑 course_bundle 导出/导入，结果经 signal 回主线程。"""

    done = Signal(str)   # 成功消息
    failed = Signal(str) # 错误消息

    def __init__(self, coro, parent: QObject | None = None):
        super().__init__(parent)
        self._coro = coro

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            result = asyncio.run(self._coro)
            self.done.emit(str(result))
        except Exception as exc:
            self.failed.emit(str(exc))


_INPUT_QSS = (
    "QLineEdit { background: rgba(255, 255, 255, 0.06); border: none;"
    f"  border-radius: 6px; padding: 6px 8px; color: {theme.TEXT_HI};"
    "  font-size: 12px; }"
)
_GHOST_BTN_QSS = (
    "QPushButton { background: rgba(255, 255, 255, 0.06); border: none;"
    f"  border-radius: 6px; padding: 6px 12px; color: {theme.TEXT_MID};"
    "  font-size: 12px; }"
    "QPushButton:hover { background: rgba(255, 255, 255, 0.12);"
    f"  color: {theme.TEXT_HI}; }}"
    f"QPushButton:disabled {{ color: {theme.TEXT_LO}; }}"
)
_SCROLL_QSS = (
    "QScrollArea { background: transparent; border: none; }"
    "QScrollBar:vertical { width: 5px; background: transparent; margin: 0; }"
    "QScrollBar::handle:vertical { background: rgba(255, 255, 255, 0.14);"
    "  border-radius: 2px; min-height: 24px; }"
    "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
    "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {"
    "  background: transparent; }"
)


class _ResourceRow(QFrame):
    """资源列表单行卡片：名称 + 描述，右侧两击确认的删除按钮。"""

    delete_requested = Signal(str)

    def __init__(self, path: str, name: str, desc: str,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._path = path
        self._armed = False
        self.setObjectName("resourceRow")
        self.setStyleSheet(
            "QFrame#resourceRow { background: rgba(255, 255, 255, 0.03);"
            f"  border: none; border-radius: {theme.RADIUS_SM}px; }}"
            "QFrame#resourceRow:hover { background: rgba(255, 255, 255, 0.07); }"
        )

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 7, 7, 7)
        row.setSpacing(8)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        name_label = QLabel(name)
        name_label.setStyleSheet(
            f"color: {theme.TEXT_HI}; font-size: 12px;"
            "background: transparent; border: none;"
        )
        text_col.addWidget(name_label)
        if desc:
            desc_label = QLabel(desc)
            desc_label.setStyleSheet(
                f"color: {theme.TEXT_LO}; font-size: 10px;"
                "background: transparent; border: none;"
            )
            text_col.addWidget(desc_label)
        row.addLayout(text_col, stretch=1)

        self._del_btn = QPushButton("✕")
        self._del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._del_btn.setFixedHeight(22)
        self._del_btn.setMinimumWidth(22)
        self._del_btn.clicked.connect(self._on_delete_clicked)
        self._disarm()
        row.addWidget(self._del_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

    def _on_delete_clicked(self) -> None:
        if self._armed:
            self.delete_requested.emit(self._path)
            return
        self._armed = True
        self._del_btn.setText("确认")
        self._del_btn.setStyleSheet(
            "QPushButton { background: rgba(255, 69, 58, 0.16); border: none;"
            f"  border-radius: 6px; padding: 0 8px; color: {theme.BAD};"
            "  font-size: 11px; font-weight: 600; }"
        )
        QTimer.singleShot(2500, self._disarm)

    def _disarm(self) -> None:
        self._armed = False
        self._del_btn.setText("✕")
        self._del_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none;"
            f"  border-radius: 6px; color: {theme.TEXT_LO}; font-size: 11px; }}"
            f"QPushButton:hover {{ color: {theme.BAD}; }}"
        )


class ImporterPane(QWidget):
    """单个导入工具的表单：目录 / host / 导入 / 进度 / 状态 / 当前资源列表。"""

    def __init__(self, spec: ToolSpec, parent: QWidget | None = None):
        super().__init__(parent)
        self.spec = spec
        self.assets_root: Path | None = None
        self._worker: _ImportWorker | None = None
        self._list_worker: _ListWorker | None = None
        self._delete_worker: _DeleteWorker | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        self._dir_edit = QLineEdit()
        self._dir_edit.setPlaceholderText("选择包含素材的目录…")
        self._dir_edit.setStyleSheet(_INPUT_QSS)
        self._dir_edit.editingFinished.connect(self._rescan)
        dir_row.addWidget(self._dir_edit, stretch=1)
        browse = QPushButton("浏览")
        browse.setCursor(Qt.CursorShape.PointingHandCursor)
        browse.setStyleSheet(_GHOST_BTN_QSS)
        browse.clicked.connect(self._browse)
        dir_row.addWidget(browse)
        layout.addLayout(dir_row)

        host_row = QHBoxLayout()
        host_row.setSpacing(8)
        host_label = QLabel("host")
        host_label.setStyleSheet(theme.mono_qss(size=10, color=theme.TEXT_LO))
        host_row.addWidget(host_label)
        self._host_edit = QLineEdit("workspace-assets")
        self._host_edit.setStyleSheet(_INPUT_QSS)
        host_row.addWidget(self._host_edit, stretch=1)
        layout.addLayout(host_row)

        self._count = QLabel(spec.hint)
        self._count.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_LO))
        layout.addWidget(self._count)

        self._run_btn = QPushButton("导入")
        self._run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._run_btn.setStyleSheet(
            f"QPushButton {{ background: {theme.ACCENT_BLUE}; border: none;"
            "  border-radius: 6px; padding: 7px 0; color: white;"
            "  font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #2795FF; }"
            "QPushButton:disabled { background: rgba(255, 255, 255, 0.08);"
            f"  color: {theme.TEXT_LO}; }}"
        )
        self._run_btn.clicked.connect(self._start_import)
        layout.addWidget(self._run_btn)

        self._progress = QProgressBar()
        self._progress.setFixedHeight(4)
        self._progress.setTextVisible(False)
        self._progress.setStyleSheet(
            "QProgressBar { background: rgba(255, 255, 255, 0.08);"
            "  border: none; border-radius: 2px; }"
            f"QProgressBar::chunk {{ background: {theme.ACCENT_BLUE};"
            "  border-radius: 2px; }"
        )
        layout.addWidget(self._progress)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_MID))
        layout.addWidget(self._status)

        self._res_header = QLabel("当前资源")
        self._res_header.setStyleSheet(theme.mono_qss(size=10, color=theme.TEXT_LO))
        layout.addWidget(self._res_header)

        self._res_scroll = QScrollArea()
        self._res_scroll.setWidgetResizable(True)
        self._res_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._res_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._res_scroll.setStyleSheet(_SCROLL_QSS)
        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self._res_col = QVBoxLayout(container)
        self._res_col.setContentsMargins(0, 0, 4, 0)
        self._res_col.setSpacing(6)
        self._res_col.addStretch()
        self._res_scroll.setWidget(container)
        layout.addWidget(self._res_scroll, stretch=1)

    def refresh_resources(self) -> None:
        if self.assets_root is None:
            self._res_header.setText("当前资源 · workspace 未就绪")
            return
        host = self._host_edit.text().strip() or "workspace-assets"
        storage = self.spec.storage(self.assets_root, host)
        self._list_worker = _ListWorker(storage, parent=self)
        self._list_worker.done.connect(self._on_resources)
        self._list_worker.failed.connect(self._on_resources_failed)
        self._list_worker.start()

    def _clear_rows(self) -> None:
        while self._res_col.count() > 1:  # 尾部 stretch 保留
            item = self._res_col.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _add_placeholder(self, text: str) -> None:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_LO))
        self._res_col.insertWidget(0, label)

    def _on_resources(self, entries: list) -> None:
        self._res_header.setText(f"当前资源 · {len(entries)}")
        self._clear_rows()
        if not entries:
            self._add_placeholder(f"还没有{self.spec.title}资源")
            return
        for i, (path, name, desc) in enumerate(entries):
            row = _ResourceRow(path, name, desc)
            row.delete_requested.connect(self._start_delete)
            self._res_col.insertWidget(i, row)

    def _on_resources_failed(self, message: str) -> None:
        self._res_header.setText("当前资源 · 读取失败")
        self._clear_rows()
        self._add_placeholder(message)

    def _start_delete(self, path: str) -> None:
        if self.assets_root is None:
            return
        host = self._host_edit.text().strip() or "workspace-assets"
        storage = self.spec.storage(self.assets_root, host)
        self._delete_worker = _DeleteWorker(storage, path, parent=self)
        self._delete_worker.done.connect(self._on_deleted)
        self._delete_worker.failed.connect(self._on_delete_failed)
        self._delete_worker.start()

    def _on_deleted(self, path: str, found: bool) -> None:
        self._status.setText(f"已删除 {path}" if found else f"未找到 {path}")
        self.refresh_resources()

    def _on_delete_failed(self, message: str) -> None:
        self._status.setText(f"删除失败：{message}")

    def _browse(self) -> None:
        path = QFileDialog.getExistingDirectory(self, f"选择{self.spec.title}目录")
        if path:
            self._dir_edit.setText(path)
            self._rescan()

    def _rescan(self) -> None:
        directory = Path(self._dir_edit.text().strip()).expanduser()
        if not directory.is_dir():
            self._count.setText(self.spec.hint)
            return
        n = len(scan_files(directory, self.spec.extensions))
        self._count.setText(f"发现 {n} 个{self.spec.title}文件")

    def _start_import(self) -> None:
        if self.assets_root is None:
            self._status.setText("workspace 尚未就绪，稍后再试")
            return
        directory = Path(self._dir_edit.text().strip()).expanduser()
        if not directory.is_dir():
            self._status.setText("先选择一个有效目录")
            return
        paths = scan_files(directory, self.spec.extensions)
        if not paths:
            self._status.setText(f"目录里没有支持的{self.spec.title}文件")
            return

        self._run_btn.setEnabled(False)
        self._progress.setMaximum(len(paths))
        self._progress.setValue(0)
        self._status.setText("开始导入…")

        self._worker = _ImportWorker(
            self.spec, self.assets_root, directory,
            self._host_edit.text().strip() or "workspace-assets",
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, i: int, total: int, name: str, status: str) -> None:
        self._progress.setValue(i + 1)
        self._status.setText(f"[{i + 1}/{total}] {name}: {status}")

    def _on_done(self, stats: dict) -> None:
        self._run_btn.setEnabled(True)
        self._status.setText(
            f"完成：导入 {stats['imported']}，跳过 {stats['skipped']}，"
            f"错误 {stats['errors']}"
        )
        self.refresh_resources()

    def _on_failed(self, message: str) -> None:
        self._run_btn.setEnabled(True)
        self._progress.setValue(0)
        self._status.setText(f"导入失败：{message}")


class BundlePane(QWidget):
    """课程打包面板：导出课程为 .moss-course.zip / 导入 zip 到本地。

    依赖通过 set_deps() 注入（CourseResourceStorage + ResourceRegistry + assets_dir），
    与 ImporterPane.set_assets_root() 同模式。
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._storage = None
        self._registry = None
        self._assets_dir: Path | None = None
        self._courses: dict[str, str] = {}  # name → description
        self._selected_course: str = ""
        self._worker: _BundleWorker | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # ── 导出区 ──
        self._export_header = QLabel("导出课程")
        self._export_header.setStyleSheet(theme.mono_qss(size=10, color=theme.TEXT_LO))
        layout.addWidget(self._export_header)

        self._course_scroll = QScrollArea()
        self._course_scroll.setWidgetResizable(True)
        self._course_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._course_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._course_scroll.setStyleSheet(_SCROLL_QSS)
        self._course_scroll.setMaximumHeight(120)
        course_container = QWidget()
        course_container.setStyleSheet("background: transparent;")
        self._course_col = QVBoxLayout(course_container)
        self._course_col.setContentsMargins(0, 0, 4, 0)
        self._course_col.setSpacing(4)
        self._course_col.addStretch()
        self._course_scroll.setWidget(course_container)
        layout.addWidget(self._course_scroll)

        self._export_dir_edit = QLineEdit()
        self._export_dir_edit.setPlaceholderText("选择导出目录…")
        self._export_dir_edit.setReadOnly(True)
        self._export_dir_edit.setStyleSheet(_INPUT_QSS)
        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        dir_row.addWidget(self._export_dir_edit, stretch=1)
        export_browse = QPushButton("浏览")
        export_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        export_browse.setStyleSheet(_GHOST_BTN_QSS)
        export_browse.clicked.connect(self._browse_export_dir)
        dir_row.addWidget(export_browse)
        layout.addLayout(dir_row)

        self._export_btn = QPushButton("导出")
        self._export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._export_btn.setEnabled(False)
        self._export_btn.setStyleSheet(
            f"QPushButton {{ background: {theme.ACCENT_BLUE}; border: none;"
            "  border-radius: 6px; padding: 7px 0; color: white;"
            "  font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #2795FF; }"
            "QPushButton:disabled { background: rgba(255, 255, 255, 0.08);"
            f"  color: {theme.TEXT_LO}; }}"
        )
        self._export_btn.clicked.connect(self._start_export)
        layout.addWidget(self._export_btn)

        self._export_status = QLabel("")
        self._export_status.setWordWrap(True)
        self._export_status.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_MID))
        layout.addWidget(self._export_status)

        # ── 分隔 ──
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"QFrame {{ border: none; background: {theme.HAIRLINE}; max-height: 1px; }}")
        layout.addWidget(sep)

        # ── 导入区 ──
        self._import_header = QLabel("导入课程")
        self._import_header.setStyleSheet(theme.mono_qss(size=10, color=theme.TEXT_LO))
        layout.addWidget(self._import_header)

        zip_row = QHBoxLayout()
        zip_row.setSpacing(8)
        self._zip_edit = QLineEdit()
        self._zip_edit.setPlaceholderText("选择 .moss-course.zip 文件…")
        self._zip_edit.setReadOnly(True)
        self._zip_edit.setStyleSheet(_INPUT_QSS)
        zip_row.addWidget(self._zip_edit, stretch=1)
        import_browse = QPushButton("浏览")
        import_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        import_browse.setStyleSheet(_GHOST_BTN_QSS)
        import_browse.clicked.connect(self._browse_zip)
        zip_row.addWidget(import_browse)
        layout.addLayout(zip_row)

        self._force_cb = QCheckBox("覆盖已有课程（force）")
        self._force_cb.setStyleSheet(
            f"color: {theme.TEXT_MID}; font-size: 11px;"
            "background: transparent; spacing: 6px;"
        )
        layout.addWidget(self._force_cb)

        self._import_btn = QPushButton("导入")
        self._import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._import_btn.setEnabled(False)
        self._import_btn.setStyleSheet(
            f"QPushButton {{ background: {theme.ACCENT_BLUE}; border: none;"
            "  border-radius: 6px; padding: 7px 0; color: white;"
            "  font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background: #2795FF; }"
            "QPushButton:disabled { background: rgba(255, 255, 255, 0.08);"
            f"  color: {theme.TEXT_LO}; }}"
        )
        self._import_btn.clicked.connect(self._start_import)
        layout.addWidget(self._import_btn)

        self._import_status = QLabel("")
        self._import_status.setWordWrap(True)
        self._import_status.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_MID))
        layout.addWidget(self._import_status)

        layout.addStretch()

    # ── 依赖注入 ──

    def set_deps(self, course_storage, registry, assets_dir: Path) -> None:
        self._storage = course_storage
        self._registry = registry
        self._assets_dir = assets_dir
        self._refresh_courses()

    def _refresh_courses(self) -> None:
        if self._storage is None:
            return
        storage = self._storage

        class _ListWorker(QObject):
            done = Signal(list)
            failed = Signal(str)

            def start(inner_self) -> None:
                threading.Thread(target=inner_self._run, daemon=True).start()

            def _run(inner_self) -> None:
                try:
                    infos = asyncio.run(storage.list_infos())
                    inner_self.done.emit(infos)
                except Exception as exc:
                    inner_self.failed.emit(str(exc))

        worker = _ListWorker(parent=self)
        worker.done.connect(self._on_courses_loaded)
        worker.failed.connect(self._on_courses_failed)
        worker.start()

    # ── 课程列表 ──

    def _clear_course_rows(self) -> None:
        while self._course_col.count() > 1:
            item = self._course_col.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _on_courses_loaded(self, infos: list) -> None:
        self._courses.clear()
        self._clear_course_rows()

        course_metas = [
            m for m in infos
            if m.course_name and not m.chapter_id
        ]
        course_metas.sort(key=lambda m: m.course_name)

        if not course_metas:
            placeholder = QLabel("还没有课程")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_LO))
            self._course_col.insertWidget(0, placeholder)
            return

        for i, meta in enumerate(course_metas):
            self._courses[meta.course_name] = meta.description or ""
            btn = QPushButton(meta.course_name)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background: rgba(255, 255, 255, 0.03); border: none;"
                f"  border-radius: {theme.RADIUS_SM}px; padding: 8px 10px;"
                f"  color: {theme.TEXT_MID}; font-size: 12px; text-align: left; }}"
                "QPushButton:hover { background: rgba(255, 255, 255, 0.07);"
                f"  color: {theme.TEXT_HI}; }}"
                "QPushButton:checked { background: rgba(10, 132, 255, 0.12);"
                f"  color: {theme.ACCENT_BLUE}; }}"
            )
            btn.clicked.connect(
                lambda checked, n=meta.course_name: self._select_course(n)
            )
            self._course_col.insertWidget(i, btn)

    def _on_courses_failed(self, message: str) -> None:
        self._courses.clear()
        self._clear_course_rows()
        placeholder = QLabel(f"加载失败：{message}")
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder.setStyleSheet(theme.body_qss(size=11, color=theme.TEXT_LO))
        self._course_col.insertWidget(0, placeholder)

    def _select_course(self, name: str) -> None:
        if self._selected_course == name:
            return
        self._selected_course = name
        self._export_btn.setEnabled(True)
        # 取消其他按钮的 checked 状态
        for i in range(self._course_col.count() - 1):
            widget = self._course_col.itemAt(i).widget()
            if isinstance(widget, QPushButton):
                widget.setChecked(widget.text() == name)

    # ── 导出 ──

    def _browse_export_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if path:
            self._export_dir_edit.setText(path)

    def _start_export(self) -> None:
        if self._storage is None or self._registry is None:
            self._export_status.setText("依赖未就绪，稍后再试")
            return
        if not self._selected_course:
            self._export_status.setText("先选择一个课程")
            return
        target_dir = self._export_dir_edit.text().strip()
        if not target_dir:
            self._export_status.setText("先选择导出目录")
            return
        target = Path(target_dir).expanduser() / f"{self._selected_course}.moss-course.zip"
        self._export_btn.setEnabled(False)
        self._export_status.setText("导出中…")

        async def _export():
            from framework.resources.course_bundle import export_course
            result = await export_course(
                self._storage, self._registry,
                self._selected_course, target,
            )
            return f"导出完成：{result}"

        self._worker = _BundleWorker(_export(), parent=self)
        self._worker.done.connect(self._on_export_done)
        self._worker.failed.connect(self._on_export_failed)
        self._worker.start()

    def _on_export_done(self, message: str) -> None:
        self._export_btn.setEnabled(True)
        self._export_status.setText(message)

    def _on_export_failed(self, message: str) -> None:
        self._export_btn.setEnabled(True)
        self._export_status.setText(f"导出失败：{message}")

    # ── 导入 ──

    def _browse_zip(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择课程包", "",
            "Course Bundle (*.moss-course.zip);;All Files (*)",
        )
        if path:
            self._zip_edit.setText(path)
            self._import_btn.setEnabled(True)

    def _start_import(self) -> None:
        if self._storage is None or self._assets_dir is None:
            self._import_status.setText("依赖未就绪，稍后再试")
            return
        zip_path = Path(self._zip_edit.text().strip()).expanduser()
        if not zip_path.is_file():
            self._import_status.setText("先选择一个有效的 zip 文件")
            return
        force = self._force_cb.isChecked()
        self._import_btn.setEnabled(False)
        self._import_status.setText("导入中…")

        async def _import():
            from framework.resources.course_bundle import import_course
            name = await import_course(
                self._storage, self._assets_dir,
                zip_path, force=force,
            )
            return f"导入完成：{name}"

        self._worker = _BundleWorker(_import(), parent=self)
        self._worker.done.connect(self._on_import_done)
        self._worker.failed.connect(self._on_import_failed)
        self._worker.start()

    def _on_import_done(self, message: str) -> None:
        self._import_btn.setEnabled(True)
        self._import_status.setText(message)
        self._refresh_courses()

    def _on_import_failed(self, message: str) -> None:
        self._import_btn.setEnabled(True)
        self._import_status.setText(f"导入失败：{message}")


class ToolboxDrawer(QFrame):
    """右侧滑出的工具箱抽屉。默认收起（停在舞台右缘外）。

    定位由 StageContainer.resizeEvent 调 update_geometry 完成。
    """

    WIDTH = 340

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("toolboxDrawer")
        self.setStyleSheet(
            "QFrame#toolboxDrawer {"
            f"  background: {theme.MATERIAL};"
            f"  border: 1px solid {theme.HAIRLINE};"
            f"  border-radius: {theme.RADIUS}px;"
            "}"
        )
        self._open = False
        self._anim = QPropertyAnimation(self, b"pos", self)
        self._anim.setDuration(180)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("工具箱")
        title.setStyleSheet(
            f"color: {theme.TEXT_HI}; font-size: 13px; font-weight: 600;"
            "background: transparent; border: none;"
        )
        header.addWidget(title)
        header.addStretch()
        close_btn = QPushButton("✕")
        close_btn.setFixedSize(20, 20)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none;"
            f"  color: {theme.TEXT_LO}; font-size: 12px; }}"
            f"QPushButton:hover {{ color: {theme.TEXT_HI}; }}"
        )
        close_btn.clicked.connect(self.close_drawer)
        header.addWidget(close_btn)
        layout.addLayout(header)

        seg = QHBoxLayout()
        seg.setSpacing(6)
        self._seg_group = QButtonGroup(self)
        self._stack = QStackedWidget()

        # 课程打包 (index 0)
        self._bundle_pane = BundlePane()
        self._stack.addWidget(self._bundle_pane)
        bundle_btn = QPushButton("课程")
        bundle_btn.setCheckable(True)
        bundle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        bundle_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none;"
            f"  border-radius: 6px; padding: 5px 0; color: {theme.TEXT_MID};"
            "  font-size: 12px; }"
            "QPushButton:checked { background: rgba(255, 255, 255, 0.10);"
            f"  color: {theme.TEXT_HI}; }}"
        )
        self._seg_group.addButton(bundle_btn, 0)
        seg.addWidget(bundle_btn, stretch=1)

        for i, spec in enumerate(TOOLS):
            btn = QPushButton(spec.title)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background: transparent; border: none;"
                f"  border-radius: 6px; padding: 5px 0; color: {theme.TEXT_MID};"
                "  font-size: 12px; }"
                "QPushButton:checked { background: rgba(255, 255, 255, 0.10);"
                f"  color: {theme.TEXT_HI}; }}"
            )
            self._seg_group.addButton(btn, i + 1)
            seg.addWidget(btn, stretch=1)
            self._stack.addWidget(ImporterPane(spec))
        self._seg_group.idClicked.connect(self._on_tab_clicked)
        self._seg_group.button(0).setChecked(True)
        layout.addLayout(seg)
        layout.addWidget(self._stack, stretch=1)

    def set_assets_root(self, assets_root: Path) -> None:
        """注入 workspace assets 根目录（来自 matrix.workspace.assets()）。"""
        for i in range(self._stack.count()):
            pane = self._stack.widget(i)
            if isinstance(pane, ImporterPane):
                pane.assets_root = assets_root
        if self._open:
            self._refresh_current_pane()

    def set_bundle_deps(self, course_storage, registry, assets_dir: Path) -> None:
        """注入课程打包依赖。"""
        self._bundle_pane.set_deps(course_storage, registry, assets_dir)

    def _on_tab_clicked(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        self._refresh_current_pane()

    def _refresh_current_pane(self) -> None:
        pane = self._stack.currentWidget()
        if isinstance(pane, ImporterPane):
            pane.refresh_resources()
        elif isinstance(pane, BundlePane):
            pane._refresh_courses()

    # ---- 开合 ----

    @property
    def is_open(self) -> bool:
        return self._open

    def update_geometry(self, stage_w: int, stage_h: int) -> None:
        inset = theme.PIP_INSET
        self.resize(self.WIDTH, stage_h - inset * 2)
        x = self._open_x(stage_w) if self._open else stage_w
        self.move(x, inset)

    def _open_x(self, stage_w: int) -> int:
        return stage_w - self.WIDTH - theme.PIP_INSET

    def toggle(self) -> None:
        if self._open:
            self.close_drawer()
        else:
            self.open_drawer()

    def open_drawer(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self._open = True
        self.raise_()
        self._slide_to(QPoint(self._open_x(parent.width()), theme.PIP_INSET))
        self._refresh_current_pane()

    def close_drawer(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self._open = False
        self._slide_to(QPoint(parent.width(), theme.PIP_INSET))

    def _slide_to(self, target: QPoint) -> None:
        self._anim.stop()
        self._anim.setStartValue(self.pos())
        self._anim.setEndValue(target)
        self._anim.start()
