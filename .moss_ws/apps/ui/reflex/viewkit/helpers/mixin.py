"""Layout 协议 mixin —— 所有 layout 的公共契约。

每个 layout 继承 LayoutMixin 获得：
- name()：短名（switch_layout / 目录清单用），子类必须实现；
- apply_event()：通用事件 reducer，按字段注解把总线事件应用到自身。
  需要跨字段联动的 layout（如 home 的「内容冒头」）覆写它，
  super().apply_event(event) 之后直接改 self 即可——快照是事后
  全量投影（LayoutSnapshot.refresh_from），无需申报改了哪些字段；
- on_poll()：周期钩子（layout_poller 定期调用），默认 no-op。
  用于事件流之外的时间驱动更新（如 home 的文件夹重扫）。
"""

import abc
import json
import logging
import typing

import pydantic
from PIL import Image

from viewkit.events import (
    AppendEvent,
    ClearEvent,
    EventModel,
    PopEvent,
    RemoveEvent,
    ReplaceEvent,
    SetEvent,
    StreamEvent,
    UpdateEvent,
)

logger = logging.getLogger(__name__)


class LayoutMixin(abc.ABC):

    @abc.abstractmethod
    def name(self) -> str:
        pass

    def apply_event(self, event: EventModel) -> None:
        """通用 reducer：按 __annotations__ 的字段类型应用事件。

        在 moss_listener 的 async with self 内被调用，self 即 layout 的
        运行时 substate。未知字段 / 类型不匹配一律静默 no-op。

        注意:background task 里 self 是 StateProxy(wrapt.ObjectProxy),
        type(self) 会拿到 proxy 类而非 layout 类,注解表查空 → 全部 no-op。
        必须用 self.__class__ —— wrapt 转发它返回被包裹对象的真实类。

        注解沿 MRO 合并查找:mixin 字段(如 home 的 orb_mood)不进子类
        __annotations__,但运行时事件(Topic 接线)需要经由本 reducer 写入。
        命令面/快照仍只扫子类注解,mixin 字段对模型依旧不可见。
        """
        field = event.field
        type_hint = None
        for klass in self.__class__.__mro__:
            type_hint = getattr(klass, "__annotations__", {}).get(field)
            if type_hint is not None:
                break
        if type_hint is None:
            return
        origin = typing.get_origin(type_hint)
        args = typing.get_args(type_hint)
        elem_type = args[0] if args else None

        if isinstance(event, ClearEvent):
            if isinstance(type_hint, type) and issubclass(type_hint, str):
                setattr(self, field, "")
            elif origin is list:
                getattr(self, field).clear()
            elif type_hint is Image.Image:
                setattr(self, field, None)
            elif isinstance(type_hint, type) and issubclass(type_hint, pydantic.BaseModel):
                setattr(self, field, type_hint())
            else:
                setattr(self, field, "")

        elif isinstance(event, StreamEvent):
            if isinstance(type_hint, type) and issubclass(type_hint, str):
                setattr(self, field, getattr(self, field) + event.chunk)
            elif origin is list and isinstance(elem_type, type) and issubclass(elem_type, str):
                lst = getattr(self, field)
                if lst:
                    lst[-1] += event.chunk

        elif isinstance(event, SetEvent):
            setattr(self, field, event.data)

        elif isinstance(event, AppendEvent):
            if origin is list:
                lst = getattr(self, field)
                if isinstance(elem_type, type) and issubclass(elem_type, pydantic.BaseModel):
                    parsed = elem_type.model_validate_json(event.data) if isinstance(event.data, str) else event.data
                    lst.append(parsed)
                elif elem_type is dict:
                    parsed = json.loads(event.data) if isinstance(event.data, str) else event.data
                    lst.append(parsed)
                else:
                    lst.append(event.data)

        elif isinstance(event, UpdateEvent):
            if origin is list:
                lst = getattr(self, field)
                if isinstance(elem_type, type) and issubclass(elem_type, pydantic.BaseModel):
                    parsed = elem_type.model_validate_json(event.data) if isinstance(event.data, str) else event.data
                elif elem_type is dict:
                    parsed = json.loads(event.data) if isinstance(event.data, str) else event.data
                else:
                    parsed = event.data
                if event.index >= len(lst):
                    lst.append(parsed)
                else:
                    lst[event.index] = parsed

        elif isinstance(event, PopEvent):
            if origin is list:
                lst = getattr(self, field)
                if lst:
                    lst.pop()

        elif isinstance(event, RemoveEvent):
            if origin is list:
                lst = getattr(self, field)
                if 0 <= event.index < len(lst):
                    del lst[event.index]

        elif isinstance(event, ReplaceEvent):
            if origin is list:
                lst = getattr(self, field)
                try:
                    i = lst.index(event.old)
                except ValueError:
                    return
                lst[i] = event.new

    def on_poll(self) -> None:
        """周期钩子：layout_poller 每个周期调用一次，默认 no-op。

        与 apply_event 同在 async with self 内，直接改 self 即可，
        变更由事后 refresh_from 投影进快照。"""


# 兼容旧名（历史/并行代码可能仍 import NameMixin）
NameMixin = LayoutMixin
