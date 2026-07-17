import asyncio
from dataclasses import dataclass, field as dc_field
from typing import Any, ClassVar

from ghoshell_common.helpers import uuid

RESOURCE_BASE = "http://127.0.0.1:20880/resources"


def url_to_locator(url: str) -> str:
    """资源 URL 反解回 locator（locator→URL 的逆），非资源 URL 原样返回。

    http://127.0.0.1:20880/resources/local-video/host/path → local-video://host/path
    """
    prefix = RESOURCE_BASE + "/"
    if url.startswith(prefix):
        scheme, _, rest = url[len(prefix):].partition("/")
        if rest:
            return f"{scheme}://{rest}"
    return url


class VideoLocator(str):
    """视频资源定位符。继承 str，可被 Reflex/pydantic 透明序列化。
    布局中用 list[VideoLocator] 标注，build() 据此生成 locator→URL 命令。"""
    pass


class ImageLocator(str):
    """图片资源定位符。state 里存资源 URL，浏览器自行拉取并缓存——
    避免 PIL 图片 base64 进 websocket 状态增量（大图会拖垮整条链路）。
    布局中用 list[ImageLocator] 标注，build() 据此生成 locator→URL 命令。"""
    pass


@dataclass(kw_only=True)
class EventModel:
    event_type: ClassVar[str] = ""

    event_id: str = dc_field(default_factory=uuid)
    future: asyncio.Future | None = dc_field(default=None, repr=False)


@dataclass(kw_only=True)
class LayoutEvent(EventModel):
    event_type: ClassVar[str] = "set_layout"

    layout: str = ""


@dataclass(kw_only=True)
class StreamEvent(EventModel):
    event_type: ClassVar[str] = "stream"

    field: str = ""
    chunk: str = ""


@dataclass(kw_only=True)
class SetEvent(EventModel):
    event_type: ClassVar[str] = "set"

    field: str = ""
    data: Any = None


@dataclass(kw_only=True)
class AppendEvent(EventModel):
    event_type: ClassVar[str] = "append"

    field: str = ""
    data: Any = None


@dataclass(kw_only=True)
class UpdateEvent(EventModel):
    event_type: ClassVar[str] = "update"

    field: str = ""
    index: int = 0
    data: Any = None


@dataclass(kw_only=True)
class RemoveEvent(EventModel):
    event_type: ClassVar[str] = "remove"

    field: str = ""
    index: int = 0


@dataclass(kw_only=True)
class ReplaceEvent(EventModel):
    """值寻址替换：在 list 字段中找到等于 old 的元素替换为 new，找不到则 no-op。

    面向异步后置校验（探测完成时列表可能已被增删，按值定位不受索引漂移影响）。
    """

    event_type: ClassVar[str] = "replace"

    field: str = ""
    old: Any = None
    new: Any = None


@dataclass(kw_only=True)
class PopEvent(EventModel):
    event_type: ClassVar[str] = "pop"

    field: str = ""


@dataclass(kw_only=True)
class ClearEvent(EventModel):
    event_type: ClassVar[str] = "clear"

    field: str = ""
