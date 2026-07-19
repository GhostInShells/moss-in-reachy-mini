"""通用编辑器 channel —— 任何 MOSS mode/app 都能 import_channels 挂载的可复用编辑器。

设计（pin 模型）：哪些文件可编辑的约束 **完全闭合在本 channel 内部**。channel 维护一个
``pinned`` 注册表，只有 pin 进来的文件才能读/写/改。上游（如某个 app 的状态钩子）通过
``pin`` / ``unpin`` 命令声明可编辑范围——甚至可以走「不过大脑」的 command signal 直接
发 ``<editor:pin .../>``，编辑边界的进出全在信号里闭合，channel 不依赖任何跨进程回调。

- ``EditableFile``：单个可编辑文件的抽象基类（name + read + write），实现方继承。
- ``FileResolver``：``name -> EditableFile`` 的解析抽象。``WorkspaceFileResolver`` 把 name
  当作某个根目录下的相对路径解析，并做路径穿越防护。
- ``build_editor_channel``：工厂，产出带 pin/unpin/read_file/create_file/write_file/edit_file
  命令 +（可选）可编辑文件清单 context_messages 的 channel（正文按需 read_file，不常驻）。

写路径（create/write/edit）回报协议：**成功静默**（返回 None，不产生 Observe、不打断
CTML 脚本），失败才 Observe 报错；post_write 回调返回非空报告时例外——app 主动要说话，
仍走 Observe。read_file / pin 家族始终 Observe（读取与范围声明的结果本身就是要观察的）。

编辑机制（SEARCH/REPLACE 解析、0/多命中节坐标定位）全来自 text_edit，零领域语义。
"""

import inspect
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Awaitable, Callable

from ghoshell_moss import Message, Text
from ghoshell_moss.core.blueprint.channel_builder import Channel, Observe, new_channel

from framework.channels.text_edit import (
    FileEditError,
    match_sections,
    parse_search_replace_block,
)

__all__ = [
    "EditableFile",
    "FileResolver",
    "WorkspaceFileResolver",
    "PostWrite",
    "build_editor_channel",
]


class EditableFile(ABC):
    """暴露给编辑 channel 的单个文件。实现方继承并实现 read/write，不强依赖存储后端。

    ``name`` 是定位文件的逻辑名（如 "moshi_courses/x/01-all.md"）；read/write 走后端字节。
    实现方可在 ``write`` 里自行做校验（不强制），失败抛 ``FileEditError`` 则 channel 转
    Observe 报错。
    """

    name: str

    @abstractmethod
    def read(self) -> str:
        """返回文件当前磁盘原文。"""
        ...

    @abstractmethod
    def write(self, content: str) -> None:
        """整写文件内容。"""
        ...


class FileResolver(ABC):
    """把逻辑 name 解析成 ``EditableFile``。pin/create_file 用它把外部 name 变成可读写句柄。"""

    @abstractmethod
    def resolve(self, name: str, *, create: bool = False) -> EditableFile:
        """解析 name → EditableFile。非法/越界/（create=False 时）不存在均抛 FileEditError。"""
        ...

    @abstractmethod
    def list_dir(self, name: str) -> list[str]:
        """列出目录 name 下所有文件的逻辑名（相对根，含子目录内文件）。

        非目录/越界抛 FileEditError。pin_dir 的可编辑清单靠它枚举目录内可编辑文件。
        """
        ...


class _DiskEditableFile(EditableFile):
    """走真磁盘的 EditableFile。``create=True`` 时 write 自动建父目录。"""

    def __init__(self, path: Path, name: str, *, create: bool = False) -> None:
        self._path = path
        self.name = name
        self._create = create

    def read(self) -> str:
        return self._path.read_text(encoding="utf-8")

    def write(self, content: str) -> None:
        if self._create:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(content, encoding="utf-8")


class WorkspaceFileResolver(FileResolver):
    """把 name 当作 ``root`` 下的相对路径解析，做路径穿越防护（拒绝 .. 与绝对路径）。

    root 允许 late-bind：mode 注册时先建空壳 resolver，bootstrap 期再 ``set_root``。
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self._root = Path(root).resolve() if root is not None else None

    def set_root(self, root: Path | str) -> None:
        self._root = Path(root).resolve()

    def resolve(self, name: str, *, create: bool = False) -> EditableFile:
        if self._root is None:
            raise FileEditError("文件根未初始化（resolver 未 set_root）。")
        if not name or not name.strip():
            raise FileEditError("文件名不能为空。")
        name = name.strip()
        candidate = Path(name)
        if candidate.is_absolute():
            raise FileEditError(f"文件名不得为绝对路径：'{name}'。")
        target = (self._root / candidate).resolve()
        try:
            target.relative_to(self._root)
        except ValueError:
            raise FileEditError(f"文件名越界（超出可编辑根）：'{name}'。")
        if not create and not target.is_file():
            raise FileEditError(f"文件不存在：'{name}'。")
        return _DiskEditableFile(target, name, create=create)

    def list_dir(self, name: str) -> list[str]:
        if self._root is None:
            raise FileEditError("文件根未初始化（resolver 未 set_root）。")
        rel = (name or "").strip().strip("/")
        candidate = Path(rel) if rel else Path(".")
        if candidate.is_absolute():
            raise FileEditError(f"目录名不得为绝对路径：'{name}'。")
        target = (self._root / candidate).resolve()
        try:
            target.relative_to(self._root)
        except ValueError:
            raise FileEditError(f"目录名越界（超出可编辑根）：'{name}'。")
        if not target.is_dir():
            raise FileEditError(f"目录不存在：'{name}'。")
        names = []
        for p in sorted(target.rglob("*")):
            if p.is_file():
                names.append(p.relative_to(self._root).as_posix())
        return names


PostWrite = Callable[[str], Awaitable[str] | str]


def build_editor_channel(
    resolver: FileResolver,
    *,
    name: str = "editor",
    description: str = (
        "文件编辑器：pin 单文件 / pin_dir 整目录声明可编辑范围，随后 read_file 取原文、"
        "整写(write_file)、局部改(edit_file)。create_file 从零建文件并自动 pin。"
        "仅可编辑范围内文件可改，可编辑清单见 context（正文按需 read_file）。"
        "写入/编辑/建文件成功时静默（无回报即已落盘），只有失败才有 Observe 报错。"
    ),
    post_write: PostWrite | None = None,
    inject_source: bool = True,
) -> Channel:
    """构建通用编辑器 channel（pin 模型）。

    :param resolver: 把逻辑 name 解析成可读写文件的解析器。
    :param post_write: 可选写后回调，收刚写的文件 name，返回报告串（app 用它做
        rescan/reload、领域结构报告等）。可 async。返回非空报告时该次写入仍走 Observe
        （报告回灌 ghost）；返回空串则维持成功静默。
    :param inject_source: 为 True 时 context_messages 注入可编辑文件清单（仅文件名，
        不含正文——正文靠 read_file 按需拉取，避免上下文膨胀）。
    """

    channel = new_channel(name=name, description=description)
    # 显式 pin 的单文件：name → 句柄。
    pinned_files: dict[str, EditableFile] = {}
    # pin 的目录：dir_name → 该目录下被排除的文件 basename 集（不可改、不注入原文）。
    pinned_dirs: dict[str, set[str]] = {}

    def _dir_of(file_name: str) -> str | None:
        """file_name 落在哪个已 pin 目录下（返回该目录名），否则 None。取最长匹配。"""
        best = None
        for d in pinned_dirs:
            prefix = d.rstrip("/") + "/"
            if file_name.startswith(prefix):
                if best is None or len(d) > len(best):
                    best = d
        return best

    def _excluded(file_name: str, dir_name: str) -> bool:
        return Path(file_name).name in pinned_dirs[dir_name]

    def _editable(file_name: str) -> EditableFile | None:
        """name 可编辑则返回句柄，否则 None。显式单文件 pin 优先；再看是否落在 pin 目录内（且未被 exclude）。"""
        f = pinned_files.get(file_name)
        if f is not None:
            return f
        d = _dir_of(file_name)
        if d is not None and not _excluded(file_name, d):
            try:
                return resolver.resolve(file_name)
            except FileEditError:
                return None
        return None

    def _pinned_opts() -> str:
        parts = list(pinned_files.keys()) + [f"{d}/*" for d in pinned_dirs]
        return "、".join(parts) or "（无）"

    async def _run_post_write(file_name: str) -> str:
        if post_write is None:
            return ""
        result = post_write(file_name)
        if inspect.isawaitable(result):
            result = await result
        return result or ""

    @channel.build.command()
    async def pin(name: str) -> Observe:
        """把单个文件 pin 进可编辑集，之后才能 write_file/edit_file。name 为文件逻辑名。"""
        try:
            f = resolver.resolve(name)
        except FileEditError as e:
            return Observe.new(f"未 pin：{e}")
        pinned_files[f.name] = f
        return Observe.new(f"已 pin {f.name}。当前可编辑：{_pinned_opts()}。")

    @channel.build.command()
    async def pin_dir(name: str, *, exclude: str = "") -> Observe:
        """把整个目录 pin 进可编辑集——目录内所有文件（含新建）都可 read/write/edit。
        exclude 为逗号分隔的文件名（basename），这些文件被完全排除：不可改、不进可编辑清单。
        name 为目录逻辑名（如 moshi_courses/<course>）。"""
        try:
            files = resolver.list_dir(name)
        except FileEditError as e:
            return Observe.new(f"未 pin 目录：{e}")
        dir_name = name.strip().strip("/")
        excludes = {e.strip() for e in exclude.split(",") if e.strip()}
        pinned_dirs[dir_name] = excludes
        shown = len([f for f in files if Path(f).name not in excludes])
        ex = f"，排除 {len(excludes)} 个" if excludes else ""
        return Observe.new(
            f"已 pin 目录 {dir_name}（{shown} 个可编辑文件{ex}）。当前可编辑：{_pinned_opts()}。"
        )

    @channel.build.command()
    async def unpin(name: str = "") -> Observe:
        """取消 pin。name 命中单文件或目录则移除该项；name 为空清空全部可编辑范围。"""
        if not name:
            pinned_files.clear()
            pinned_dirs.clear()
            return Observe.new("已清空可编辑集。")
        key = name.strip().strip("/")
        removed = False
        if name in pinned_files:
            pinned_files.pop(name, None)
            removed = True
        if key in pinned_dirs:
            pinned_dirs.pop(key, None)
            removed = True
        tail = "" if removed else "（未命中任何 pin 项）"
        return Observe.new(f"已 unpin {name}{tail}。当前可编辑：{_pinned_opts()}。")

    @channel.build.command()
    async def read_file(name: str) -> Observe:
        """读取可编辑文件的磁盘原文（改前先读——edit 的 SEARCH 段须与此逐字对齐）。
        name 为文件逻辑名，须在可编辑集内（先 pin / pin_dir）。"""
        f = _editable(name)
        if f is None:
            return Observe.new(
                f"未读取：{name} 不在可编辑集（先 pin / pin_dir）。当前可编辑：{_pinned_opts()}。"
            )
        try:
            raw = f.read()
        except (FileEditError, FileNotFoundError, OSError) as e:
            return Observe.new(f"未读取：{e}")
        return Observe.new(f"───── {name} ─────\n{raw}")

    @channel.build.command()
    async def create_file(name: str, *, text__: str = "") -> Observe | None:
        """从零创建文件（text__ 为初始全文，默认空），建后自动 pin 自己。name 为文件逻辑名。
        成功静默——没有回报就是已落盘并 pin，勿等确认；失败才报错。"""
        try:
            f = resolver.resolve(name, create=True)
            f.write(text__)
        except FileEditError as e:
            return Observe.new(f"未建文件：{e}")
        pinned_files[f.name] = f
        report = await _run_post_write(f.name)
        if report:
            return Observe.new(f"已建文件 {f.name}。{report}")
        return None

    @channel.build.command()
    async def write_file(name: str, *, text__: str = "") -> Observe | None:
        """整写文件，text__ 为磁盘全文（一个字节不差）。文件不存在或大半推翻用 write；改一处用 edit。
        成功静默——没有回报就是已落盘，勿等确认；失败才报错。"""
        f = _editable(name)
        if f is None:
            return Observe.new(
                f"未写入：{name} 不在可编辑集（先 pin / pin_dir）。当前可编辑：{_pinned_opts()}。"
            )
        try:
            f.write(text__)
        except FileEditError as e:
            return Observe.new(f"未写入：{e}")
        report = await _run_post_write(name)
        if report:
            return Observe.new(f"已写入 {name}（覆盖）。{report}")
        return None

    @channel.build.command()
    async def edit_file(name: str, *, text__: str = "") -> Observe | None:
        """局部修改文件。text__ 内为 SEARCH/REPLACE 块（一次一处，不做批量）。
        成功静默——没有回报就是已改好，勿等确认；失败（0/多命中、格式错）才报错。
        SEARCH/REPLACE 标记含 <，必须用 CDATA 包裹：:

          <![CDATA[
          <<<<<<< SEARCH
          原文（用 read_file 取磁盘原文后逐字复制，含空行与标点）
          =======
          新文（逐字）
          >>>>>>> REPLACE
          ]]>

        插入 = SEARCH 段为锚点、REPLACE 段 = 锚点 + 新内容；删除 = REPLACE 段为空。
        标记不成对 / SEARCH 空 / 正文含标记均显式报错并附修复指引，不会静默损坏。
        若 SEARCH 段在多节出现，多带前后各一行使其唯一。
        """
        if not text__:
            return Observe.new("未修改：text__ 不能为空。")
        f = _editable(name)
        if f is None:
            return Observe.new(
                f"未修改：{name} 不在可编辑集（先 pin / pin_dir）。当前可编辑：{_pinned_opts()}。"
            )
        try:
            old_text, new_text = parse_search_replace_block(text__)
        except FileEditError as e:
            return Observe.new(f"SEARCH/REPLACE 格式错误：{e}")
        try:
            text = f.read()
        except (FileEditError, FileNotFoundError, OSError) as e:
            return Observe.new(f"未修改：{e}")
        hits = match_sections(text, old_text)
        if not hits:
            return Observe.new(
                f"old_text 在 {name} 中找到 0 处。请先 read_file 取原文"
                "逐字复制（注意空行、全角/半角标点），勿凭记忆转述。"
            )
        if len(hits) > 1:
            loc = "、".join(f"## {t}" if t != "文首" else t for t in hits)
            return Observe.new(
                f"old_text 出现 {len(hits)} 处（位于：{loc}）。"
                "请扩大引用范围（多带前后各一行）使其唯一。"
            )
        try:
            f.write(text.replace(old_text, new_text, 1))
        except FileEditError as e:
            return Observe.new(f"未修改：{e}")
        report = await _run_post_write(name)
        if report:
            where = f"（## {hits[0]}）" if hits[0] != "文首" else ""
            return Observe.new(f"已改 1 处{where}。{report}")
        return None

    if inject_source:

        @channel.build.context_messages
        async def source_view() -> list[Message]:
            """可编辑清单（仅文件名，不含正文）：pinned 文件 + pinned 目录内（未排除）文件。

            只给态势感知「哪些文件可改」，不常驻全文——正文靠 read_file 按需拉取
            （避免上下文膨胀，也不与上游业务的正文投影重复）。可编辑集为空则不注入。
            """
            names: set[str] = set(pinned_files.keys())
            for dir_name, excludes in pinned_dirs.items():
                try:
                    members = resolver.list_dir(dir_name)
                except FileEditError:
                    continue
                for m in members:
                    if Path(m).name in excludes:
                        continue
                    names.add(m)
            if not names:
                return []
            listing = "\n".join(f"  {n}" for n in sorted(names))
            body = (
                "【可编辑文件】改前先 read_file 取原文（edit 的 SEARCH 须逐字对齐）：\n"
                + listing
            )
            return [
                Message.new(name="__editor_source__").with_content(Text(text=body))
            ]

    return channel
