"""文件夹快照与增量 diff —— 纯函数，零 Reflex 依赖。

home 布局的文件夹窗数据源：layout_poller 周期调用 scan_folder 重扫路径，
diff_folder 与上一轮比对，把「文件夹操作行为」翻译成条目状态供 CSS 可视化：
- added    新出现的条目（绿辉光渐入）
- modified mtime/size 变化的条目（轻脉冲）
- removed  消失的条目（幽灵行：删除线淡出，保留一轮后丢弃）
状态衰减在服务端完成：上一轮 added/modified 若本轮无新变化则归 normal，
客户端只做一次性 CSS 动画，不承担任何状态机。
"""

import os

from pydantic import BaseModel

MAX_ENTRIES = 200

_SIZE_UNITS = ["B", "KB", "MB", "GB", "TB"]


class FolderEntry(BaseModel):
    """一行目录条目。status 驱动前端的行为可视化动画。"""

    name: str
    is_dir: bool = False
    size: str = ""  # 人类可读（目录留空）
    mtime: float = 0.0  # 变更检测用，不渲染
    status: str = "normal"  # normal | added | removed | modified


class FolderView(BaseModel):
    """一个文件夹窗的完整视图（单层）。"""

    path: str
    entries: list[FolderEntry] = []
    missing: bool = False  # 路径不存在 / 不可读


def format_size(n: int) -> str:
    """字节数 → 人类可读（1.2 KB / 34 MB）。"""
    size = float(n)
    for unit in _SIZE_UNITS:
        if size < 1024 or unit == _SIZE_UNITS[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{int(n)} B"  # pragma: no cover — 循环内必然返回


def scan_folder(path: str) -> FolderView:
    """单层扫描：目录优先 + 名称排序；单条目出错跳过；不跟符号链接。

    路径做 ~ 展开(模型侧约定用 ~/... 指代用户目录,平台无关);
    view.path 保留原样,展开只发生在真正扫盘时。
    """
    try:
        it = os.scandir(os.path.expanduser(path))
    except OSError:
        return FolderView(path=path, missing=True)
    entries = []
    with it:
        for de in it:
            try:
                is_dir = de.is_dir(follow_symlinks=False)
                st = de.stat(follow_symlinks=False)
            except OSError:
                continue
            entries.append(FolderEntry(
                name=de.name,
                is_dir=is_dir,
                size="" if is_dir else format_size(st.st_size),
                mtime=st.st_mtime,
            ))
    entries.sort(key=lambda e: (not e.is_dir, e.name))
    return FolderView(path=path, entries=entries[:MAX_ENTRIES])


def diff_folder(prev: FolderView | None, curr: FolderView) -> FolderView:
    """按名字对齐新旧快照，标注条目状态并做一轮衰减。

    - prev 为 None（首扫）：全 normal，不放入场动画。
    - 新名字 → added；mtime/size 变 → modified；
      上一轮 added/modified 本轮未变 → normal（衰减）。
    - prev 有 curr 无 → 注入 removed 幽灵条目（保持原排序位置附近，
      简单起见追加后统一重排）；上一轮已是 removed → 丢弃（只活一轮）。
    """
    if prev is None or prev.missing:
        return curr
    if curr.missing:
        return curr
    prev_map = {e.name: e for e in prev.entries}
    entries = []
    for e in curr.entries:
        old = prev_map.pop(e.name, None)
        if old is None:
            entries.append(e.model_copy(update={"status": "added"}))
        elif old.mtime != e.mtime or old.size != e.size:
            entries.append(e.model_copy(update={"status": "modified"}))
        else:
            entries.append(e)  # scan 产出即 normal，天然完成衰减
    for old in prev_map.values():
        if old.status == "removed":
            continue  # 幽灵只活一轮
        entries.append(old.model_copy(update={"status": "removed"}))
    entries.sort(key=lambda e: (not e.is_dir, e.name))
    return FolderView(path=curr.path, entries=entries[:MAX_ENTRIES])
