"""Layout state snapshot — 每个 layout 独立管理，支持持久化和版本控制。

事件应用后从运行时 substate 全量投影所有字段值（refresh_from），
写入内存快照并可选持久化到 JSON 文件。快照 = 状态的只读投影，
一致性由构造保证，不依赖写方申报。
"""

import json
import logging
import typing
from pathlib import Path

import reflex as rx
from PIL import Image

from viewkit.events import url_to_locator

logger = logging.getLogger(__name__)

SNAPSHOT_VERSION = 1


class LayoutSnapshot:
    """单个 layout 的状态快照管理器。"""

    def __init__(self, name: str, state_class: type[rx.State], storage_dir: Path) -> None:
        self._name = name
        self._state_class = state_class
        self._storage_path = storage_dir / name / "snapshot.json"
        self._data: dict[str, object] = {}
        self._init_defaults()

    # ---- public ----

    def refresh_from(self, layout_state: rx.State) -> None:
        """从运行时 substate 全量投影所有字段值。

        每次事件应用后调用一把——快照永远是状态的只读投影，
        layout 联动（apply_event 覆写 / on_poll）随便改 self，
        无需申报改了哪些字段。
        """
        for name, type_hint in self._state_class.__annotations__.items():
            val = getattr(layout_state, name, None)
            self._data[name] = self._summarize(val, type_hint)

    def get(self) -> dict[str, object]:
        return self._data

    def save(self) -> None:
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": SNAPSHOT_VERSION, "data": self._data}
        self._storage_path.write_text(
            json.dumps(payload, ensure_ascii=False, default=str)
        )

    # ---- internal ----

    def _init_defaults(self) -> None:
        for name, type_hint in self._state_class.__annotations__.items():
            self._data[name] = _default_for(type_hint)

    @staticmethod
    def _summarize(val: object, type_hint: type) -> object:
        """将运行时值压缩为 token 友好的摘要。

        阶段规则：
        - None             → 按类型给默认哨兵值
        - str 子类定位符   → URL 反解回 locator，按 scheme 出 <Image/Video locator=.../>
        - str              → 截断 200 字符
        - list[str]        → 前 5 项，每项 ≤60 字符，总量 ≤300 字符
        - list[Image]      → 前 5 项，每项 <Image locator=.../>
        - list[str 子类定位符] → 前 5 项，每项 <Image/Video locator=.../>
        - 其他 list        → 仅报长度
        - Image.Image      → <Image locator=.../>
        - 其他             → str() 后截断 200 字符
        """
        if val is None:
            return _default_for(type_hint)
        if isinstance(val, str):
            if val and _is_locator_hint(type_hint):
                return _locator_ref(val)
            return val[:200] + "..." if len(val) > 200 else val
        if isinstance(val, list):
            return _summarize_list(val, type_hint)
        if isinstance(val, Image.Image):
            return _image_ref(val)
        return str(val)[:200]


def _is_locator_hint(type_hint: object) -> bool:
    """字段是否标注为 str 子类定位符（如 VideoLocator）。含 Optional/Union 包裹。"""
    hints = typing.get_args(type_hint) or (type_hint,)
    return any(
        isinstance(h, type) and issubclass(h, str) and h is not str for h in hints
    )


def _image_ref(img: Image.Image) -> str:
    """图片摘要：locator 由 append/set 命令写入 info，是图片入 state 的唯一通道。"""
    return f"<Image locator={img.info['locator']}/>"


def _locator_ref(url: str) -> str:
    """str 子类定位符字段的摘要：URL 反解回 locator，按 scheme 选标签。"""
    locator = url_to_locator(url)
    tag = "Image" if locator.startswith("pil-image://") else "Video"
    return f"<{tag} locator={locator}/>"


def _summarize_list(val: list, type_hint: type) -> object:
    """根据元素类型选择列表摘要策略。"""
    args = typing.get_args(type_hint)
    elem_type = args[0] if args else None
    if elem_type is Image.Image:
        return _summarize_str_list([_image_ref(i) for i in val])
    if elem_type is str:
        return _summarize_str_list(val)
    if isinstance(elem_type, type) and issubclass(elem_type, str):
        return _summarize_str_list([_locator_ref(s) for s in val])
    # dict / BaseModel / 其他复杂类型：逐项带下标展示
    if not val:
        return "(empty)"
    lines: list[str] = []
    for i, item in enumerate(val[:5]):
        s = _collapse_ws(str(item))
        if len(s) > 120:
            s = s[:120] + "..."
        lines.append(f"[{i}] {s}")
    result = "\n".join(lines)
    if len(val) > 5:
        result += f"\n... (+{len(val) - 5} more)"
    return result


def _collapse_ws(s: str) -> str:
    """折叠所有空白字符(含换行)为单空格,去除首尾空白。"""
    return " ".join(s.split())


def _summarize_str_list(val: list[str]) -> str:
    """list[str]：逐项单行带下标,换行折叠,最多 5 项,每项 ≤100 字符。"""
    if not val:
        return "(empty)"
    lines: list[str] = []
    for i, item in enumerate(val[:5]):
        s = _collapse_ws(str(item))
        if len(s) > 100:
            s = s[:100] + "..."
        lines.append(f"[{i}] {s}")
    result = "\n".join(lines)
    if len(val) > 5:
        result += f"\n... (+{len(val) - 5} more)"
    if len(result) > 600:
        result = result[:600] + "..."
    return result


def _default_for(type_hint: type) -> object:
    """类型对应的默认哨兵值（refresh 前使用）。"""
    origin = typing.get_origin(type_hint)
    if origin is list:
        return "(empty)"
    if type_hint is str:
        return ""
    if type_hint is Image.Image:
        return "<no image>"
    return "(unknown)"
