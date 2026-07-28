import asyncio
import json
import types
import typing

import pydantic
import reflex as rx
from PIL import Image
from ghoshell_moss import CommandError, CommandErrorCode, new_channel_state
from ghoshell_moss.contracts import ResourceRegistry
from ghoshell_moss.core import PyCommand, ChannelCtx

from viewkit.events import StreamEvent, ClearEvent, AppendEvent, PopEvent, UpdateEvent, SetEvent, LayoutEvent, EventModel, VideoLocator, ImageLocator, RemoveEvent, RESOURCE_BASE

_CMD_TIMEOUT = 5.0  # 非流式命令等待 UI 处理的超时秒数


def _locator_to_url(locator: str) -> str:
    """locator → HTTP URL: local-video://host/path → http://127.0.0.1:20880/resources/local-video/host/path"""
    if "://" not in locator:
        raise CommandError(code=CommandErrorCode.FAILED, message=f"Invalid locator: {locator}")
    scheme, rest = locator.split("://", 1)
    return f"{RESOURCE_BASE}/{scheme}/{rest}"


async def _await_event(queue: asyncio.Queue, event: EventModel, timeout: float = _CMD_TIMEOUT) -> None:
    """塞 future 进事件，入队后同步等待 UI 侧 resolve/reject。"""
    fut = asyncio.get_event_loop().create_future()
    event.future = fut
    await queue.put(event)
    try:
        await asyncio.wait_for(fut, timeout=timeout)
    except TimeoutError:
        raise CommandError(
            code=CommandErrorCode.FAILED,
            message="UI 处理超时",
        )
    except Exception as e:
        raise CommandError(
            code=CommandErrorCode.FAILED,
            message=f"UI 处理失败: {e}",
        ) from e


def build(state_name, state_class: type[rx.State], queue: asyncio.Queue, description: str = ""):
    commands = []
    annotations = state_class.__annotations__
    for name, type_ in annotations.items():
        ori_type = typing.get_origin(type_)
        # 解包 Optional[T] / T | None → T，确保 Union 类型能命中后续匹配
        if ori_type is types.UnionType:
            args = [a for a in typing.get_args(type_) if a is not type(None)]
            if len(args) == 1:
                type_ = args[0]
                ori_type = typing.get_origin(type_)
        if ori_type is list and typing.get_args(type_)[0] is VideoLocator:
            commands.extend(
                generate_video_list_command(name, state_class, queue)
            )
        elif ori_type is list and typing.get_args(type_)[0] is ImageLocator:
            commands.extend(
                generate_image_list_command(name, state_class, queue)
            )
        elif type_ is VideoLocator:
            commands.extend(
                generate_video_command(name, state_class, queue)
            )
        elif str in [type_, ori_type]:
            commands.extend(
                generate_stream_command(name, state_class, queue)
            )
        elif list in [type_, ori_type]:
            elem_type = typing.get_args(type_)[0]
            commands.extend(
                generate_list_command(name, state_class, elem_type, queue)
            )
        elif issubclass(type_, pydantic.BaseModel):
            commands.extend(
                generate_pydantic_model_command(name, state_class, type_, queue)
            )
        elif Image.Image in [type_, ori_type]:
            commands.extend(
                generate_image_command(name, state_class, queue)
            )

    # description = layout summary(层级0 名录):<states> 每行 `- name: summary`,
    # 作为唯一的带简介 layout 名录 + 当前指针。层级1 正文走 current-layout。
    state = new_channel_state(name=state_name, description=description)

    async def state_startup():
        await queue.put(LayoutEvent(layout=state_name))

    state.startup(state_startup)
    for command in commands:
        state.add_command(command)
    return state


def generate_stream_command(name: str, state_class: type[rx.State], queue: asyncio.Queue):
    # 1. 定义函数体逻辑
    async def stream(state: state_class, t: str):  # type: ignore[valid-type]
        # 动态给 state 的属性赋值
        setattr(state, name, getattr(state, name) + t)

    async def clear(state: state_class):  # type: ignore[valid-type]
        setattr(state, name, "")

    async def set_(state: state_class, t: str):  # type: ignore[valid-type]
        setattr(state, name, t)

    # 2. 动态修改函数名（符合 stream_{title} 格式）
    stream.__name__ = stream.__qualname__  = f"stream_{name}"
    clear.__name__ = clear.__qualname__ = f"clear_{name}"
    set_.__name__ = set_.__qualname__ = f"set_{name}"

    # 3. 用 rx.event 装饰并返回
    stream_decorated = rx.event(stream)
    clear_decorated = rx.event(clear)
    set_decorated = rx.event(set_)
    setattr(state_class,  f"stream_{name}", stream_decorated)
    setattr(state_class, f"clear_{name}", clear_decorated)
    setattr(state_class, f"set_{name}", set_decorated)

    async def stream_command(chunks__):
        async for chunk in chunks__:
            await queue.put(StreamEvent(field=name, chunk=chunk))

    async def clear_command():
        await _await_event(queue, ClearEvent(field=name))

    async def set_command(t: str):
        await _await_event(queue, SetEvent(field=name, data=t))

    return [
        PyCommand(
            func=stream_command,
            name=f"stream_{name}",
            doc=f"流式渲染{name}字段",
        ),
        PyCommand(
            func=clear_command,
            name=f"clear_{name}",
            doc=f"清空{name}字段",
        ),
        PyCommand(
            func=set_command,
            name=f"set_{name}",
            doc=f"直接设置{name}字段值",
        ),
    ]


def generate_list_command(name: str, state_class: type[rx.State], field_type, queue: asyncio.Queue):
    async def append(state: state_class, t: field_type):  # type: ignore[valid-type]
        if issubclass(field_type, pydantic.BaseModel):
            t = field_type.model_validate_json(t)
        if issubclass(field_type, dict):
            t = json.loads(t)
        getattr(state, name).append(t)

    async def pop(state: state_class):  # type: ignore[valid-type]
        ll = getattr(state, name)
        if len(ll) == 0:
            return
        getattr(state, name).pop()

    async def clear(state: state_class):  # type: ignore[valid-type]
        getattr(state, name).clear()

    async def stream_append(state: state_class, t: str): # type: ignore[valid-type]
        l = getattr(state, name)
        l[-1] += t

    async def update(state: state_class, index: int, t: field_type):  # type: ignore[valid-type]
        if issubclass(field_type, pydantic.BaseModel):
            t = field_type.model_validate_json(t)
        if issubclass(field_type, dict):
            t = json.loads(t)
        l = getattr(state, name)
        if index >= len(l):
            l.append(t)
        else:
            l[index] = t

    async def remove(state: state_class, index: int):  # type: ignore[valid-type]
        l = getattr(state, name)
        if 0 <= index < len(l):
            del l[index]

    # 2. 动态修改函数名（符合 stream_{title} 格式）
    append.__name__ = append.__qualname__  = f"append_{name}"
    pop.__name__ = pop.__qualname__  = f"pop_{name}"
    clear.__name__ = clear.__qualname__ = f"clear_{name}"
    stream_append.__name__ = stream_append.__qualname__ = f"stream_{name}"
    update.__name__ = update.__qualname__ = f"update_{name}"
    remove.__name__ = remove.__qualname__ = f"remove_{name}"

    append_decorated = rx.event(append)
    pop_decorated = rx.event(pop)
    clear_decorated = rx.event(clear)
    stream_last_decorated = rx.event(stream_append)
    update_decorated = rx.event(update)
    remove_decorated = rx.event(remove)

    setattr(state_class, f"append_{name}", append_decorated)
    setattr(state_class, f"pop_{name}", pop_decorated)
    setattr(state_class, f"clear_{name}", clear_decorated)
    setattr(state_class, f"remove_{name}", remove_decorated)

    if field_type == str:
        setattr(state_class, f"stream_{name}", stream_last_decorated)

    # update 对 str 列表也支持（原地编辑文本窗口，避免弹新窗）
    if issubclass(field_type, (pydantic.BaseModel, dict, str)):
        setattr(state_class, f"update_{name}", update_decorated)

    async def append_command(text__):
        # 数据结构校验
        try:
            json.loads(text__)
        except json.decoder.JSONDecodeError as e:
            raise CommandError(
                code=CommandErrorCode.FAILED,
                message=e.msg,
            )
        await _await_event(queue, AppendEvent(field=name, data=text__))

    async def pop_command():
        await _await_event(queue, PopEvent(field=name))

    async def clear_command():
        await _await_event(queue, ClearEvent(field=name))

    async def remove_command(index: int):
        await _await_event(queue, RemoveEvent(field=name, index=index))

    async def update_command(index: int, text__):
        try:
            json.loads(text__)
        except json.decoder.JSONDecodeError as e:
            raise CommandError(
                code=CommandErrorCode.FAILED,
                message=e.msg,
            )
        await _await_event(queue, UpdateEvent(field=name, index=index, data=text__))

    async def stream_command(chunks__):
        # 先创建一个最新的元素
        await queue.put(AppendEvent(field=name, data=""))

        # 流式追加内容到最新的元素
        async for chunk in chunks__:
            await queue.put(StreamEvent(field=name, chunk=chunk))

    async def append_image_command(locator: str):
        registry = ChannelCtx.container().force_fetch(ResourceRegistry)
        item = await registry.get(locator)
        if not item:
            raise CommandError(
                code=CommandErrorCode.FAILED,
                message=f"{locator} not found",
            )
        image = await item.get()
        if not isinstance(image, Image.Image):
            raise CommandError(
                code=CommandErrorCode.FAILED,
                message=f"{locator} is not an image",
            )
        # 保留来源身份：快照层据此在 current-state 中展示 locator 而非裸长度
        image.info["locator"] = locator

        await _await_event(queue, AppendEvent(field=name, data=image))

    commands = [
        PyCommand(
            func=pop_command,
            name=f"pop_{name}",
            doc=f"弹出{name}列表最后一个元素",
        ),
        PyCommand(
            func=clear_command,
            name=f"clear_{name}",
            doc=f"清空{name}列表",
        ),
        PyCommand(
            func=remove_command,
            name=f"remove_{name}",
            doc=f"删除{name}列表中指定索引的元素",
        ),
    ]

    if field_type == str:
        async def append_str_command(t: str):
            await _await_event(queue, AppendEvent(field=name, data=t))

        commands.append(PyCommand(
            func=append_str_command,
            name=f"append_{name}",
            doc=f"追加一个元素到{name}列表。仅适合单行短内容；多行长内容/含XML特殊字符请用 stream_{name}",
        ))
        commands.append(PyCommand(
            func=stream_command,
            name=f"stream_{name}",
            doc=f"追加一个元素到{name}并流式渲染。多行长内容/含XML特殊字符时使用此命令，内容放 CDATA 内；单行短内容用 append_{name} 即可",
        ))

        async def update_str_command(index: int, chunks__):
            # 累积 CDATA 内容（保留换行），再一次性 UpdateEvent
            content = ""
            async for chunk in chunks__:
                content += chunk
            await _await_event(queue, UpdateEvent(field=name, index=index, data=content))

        commands.append(PyCommand(
            func=update_str_command,
            name=f"update_{name}",
            doc=f"原地更新{name}列表中指定索引的元素内容，不会新增窗口。内容通过 CDATA 传入以保留换行",
        ))
    if issubclass(field_type, pydantic.BaseModel):
        commands.extend([
            PyCommand(
                func=update_command,
                name=f"update_{name}",
                doc=f"更新{name}列表中指定索引的元素，字段格式为{field_type.model_json_schema()}",
            ),
            PyCommand(
                func=append_command,
                name=f"append_{name}",
                doc=f"追加元素到{name}列表，字段格式为{field_type.model_json_schema()}",
            ),
        ])
    if field_type == dict:
        commands.extend([
            PyCommand(
                func=update_command,
                name=f"update_{name}",
                doc=f"更新{name}列表中指定索引的元素",
            ),
            PyCommand(
                func=append_command,
                name=f"append_{name}",
                doc=f"追加元素到{name}列表",
            ),
        ])
    if field_type == Image.Image:
        commands.extend([
            PyCommand(
                func=append_image_command,
                name=f"append_{name}",
                doc=f"追加渲染一张图片到{name}列表，参数 locator 为资源定位符，必须作为 XML 属性传入。例如 <append_{name} locator=\"pil-image://path\" />"
            )
        ])

    return commands


def generate_pydantic_model_command(name: str, state_class: type[rx.State], field_type: type[pydantic.BaseModel], queue: asyncio.Queue):
    # 1. 定义函数体逻辑
    async def set_(state: state_class, t: str):  # type: ignore[valid-type]
        # 动态给 state 的属性赋值
        model = field_type.model_validate_json(t)
        setattr(state, name, model)

    async def clear(state: state_class):  # type: ignore[valid-type]
        setattr(state, name, field_type())

    # 2. 动态修改函数名（符合 stream_{title} 格式）
    set_.__name__ = set_.__qualname__  = f"set_{name}"
    clear.__name__ = clear.__qualname__ = f"clear_{name}"

    # 3. 用 rx.event 装饰并返回
    set_decorated = rx.event(set_)
    clear_decorated = rx.event(clear)
    setattr(state_class,  f"set_{name}", set_decorated)
    setattr(state_class, f"clear_{name}", clear_decorated)

    async def set_command(t: str):
        model = field_type.model_validate_json(t)
        await _await_event(queue, SetEvent(field=name, data=model))

    async def clear_command():
        await _await_event(queue, ClearEvent(field=name))

    return [
        PyCommand(
            func=set_command,
            name=f"set_{name}",
            doc=f"设置{name}字段，字段格式为{field_type.model_json_schema()}",
        ),
        PyCommand(
            func=clear_command,
            name=f"clear_{name}",
            doc=f"清空{name}字段"
        )
    ]


def generate_image_command(name: str, state_class: type[rx.State], queue: asyncio.Queue):
    async def set_(state: state_class, t: Image.Image):  # type: ignore[valid-type]
        setattr(state, name, t)

    async def clear(state: state_class):  # type: ignore[valid-type]
        setattr(state, name, None)

    set_.__name__ = set_.__qualname__ = f"set_{name}"
    clear.__name__ = clear.__qualname__ = f"clear_{name}"

    set_decorated = rx.event(set_)
    clear_decorated = rx.event(clear)
    setattr(state_class, f"set_{name}", set_decorated)
    setattr(state_class, f"clear_{name}", clear_decorated)

    async def set_command(locator: str):
        registry = ChannelCtx.container().force_fetch(ResourceRegistry)
        item = await registry.get(locator)
        if not item:
            raise CommandError(
                code=CommandErrorCode.FAILED,
                message=f"{locator} not found",
            )
        image = await item.get()
        if not isinstance(image, Image.Image):
            raise CommandError(
                code=CommandErrorCode.FAILED,
                message=f"{locator} is not an image",
            )
        # 保留来源身份：快照层据此在 current-state 中展示 locator 而非裸长度
        image.info["locator"] = locator

        await _await_event(queue, SetEvent(field=name, data=image))

    async def clear_command():
        await _await_event(queue, ClearEvent(field=name))

    return [
        PyCommand(
            func=set_command,
            name=f"set_{name}",
            doc=f"渲染一张图片到{name}字段，参数 locator 为资源定位符，必须作为 XML 属性传入。例如 <set_{name} locator=\"pil-image://path\" />",
        ),
        PyCommand(
            func=clear_command,
            name=f"clear_{name}",
            doc=f"清空{name}字段"
        )
    ]


def generate_video_command(name: str, state_class: type[rx.State], queue: asyncio.Queue):
    async def set_(state: state_class, t: str):  # type: ignore[valid-type]
        setattr(state, name, t)

    async def clear(state: state_class):  # type: ignore[valid-type]
        setattr(state, name, "")

    set_.__name__ = set_.__qualname__ = f"set_{name}"
    clear.__name__ = clear.__qualname__ = f"clear_{name}"

    set_decorated = rx.event(set_)
    clear_decorated = rx.event(clear)
    setattr(state_class, f"set_{name}", set_decorated)
    setattr(state_class, f"clear_{name}", clear_decorated)

    async def set_command(locator: str):
        url = _locator_to_url(locator)
        await _await_event(queue, SetEvent(field=name, data=url))

    async def clear_command():
        await _await_event(queue, ClearEvent(field=name))

    return [
        PyCommand(
            func=set_command,
            name=f"set_{name}",
            doc=f"设置{name}视频，参数 locator 为资源定位符。例如 <set_{name} locator=\"local-video://host/path\" />",
        ),
        PyCommand(
            func=clear_command,
            name=f"clear_{name}",
            doc=f"清空{name}字段",
        )
    ]


def generate_video_list_command(name: str, state_class: type[rx.State], queue: asyncio.Queue):
    async def append(state: state_class, t: str):  # type: ignore[valid-type]
        getattr(state, name).append(t)

    async def pop(state: state_class):  # type: ignore[valid-type]
        ll = getattr(state, name)
        if ll:
            ll.pop()

    async def clear(state: state_class):  # type: ignore[valid-type]
        getattr(state, name).clear()

    async def remove(state: state_class, index: int):  # type: ignore[valid-type]
        ll = getattr(state, name)
        if 0 <= index < len(ll):
            del ll[index]

    append.__name__ = append.__qualname__ = f"append_{name}"
    pop.__name__ = pop.__qualname__ = f"pop_{name}"
    clear.__name__ = clear.__qualname__ = f"clear_{name}"
    remove.__name__ = remove.__qualname__ = f"remove_{name}"

    append_decorated = rx.event(append)
    pop_decorated = rx.event(pop)
    clear_decorated = rx.event(clear)
    remove_decorated = rx.event(remove)
    setattr(state_class, f"append_{name}", append_decorated)
    setattr(state_class, f"pop_{name}", pop_decorated)
    setattr(state_class, f"clear_{name}", clear_decorated)
    setattr(state_class, f"remove_{name}", remove_decorated)

    async def append_command(locator: str):
        url = _locator_to_url(locator)
        await _await_event(queue, AppendEvent(field=name, data=url))

    async def pop_command():
        await _await_event(queue, PopEvent(field=name))

    async def clear_command():
        await _await_event(queue, ClearEvent(field=name))

    async def remove_command(index: int):
        await _await_event(queue, RemoveEvent(field=name, index=index))

    return [
        PyCommand(
            func=append_command,
            name=f"append_{name}",
            doc=f"追加视频到{name}列表，参数 locator 为资源定位符。例如 <append_{name} locator=\"local-video://host/path\" />",
        ),
        PyCommand(
            func=pop_command,
            name=f"pop_{name}",
            doc=f"弹出{name}列表最后一个元素",
        ),
        PyCommand(
            func=clear_command,
            name=f"clear_{name}",
            doc=f"清空{name}列表",
        ),
        PyCommand(
            func=remove_command,
            name=f"remove_{name}",
            doc=f"删除{name}列表中指定索引的元素",
        ),
    ]


def generate_image_list_command(name: str, state_class: type[rx.State], queue: asyncio.Queue):
    """list[ImageLocator] 字段:state 只存资源 URL,图片本体由浏览器向
    resource server 拉取。PIL 图片进 state 会被 Reflex base64 序列化塞进
    websocket 增量,大图(数 MB)直接拖垮传输——locator 校验仍走 registry,
    但绝不加载像素数据。"""

    async def append(state: state_class, t: str):  # type: ignore[valid-type]
        getattr(state, name).append(t)

    async def pop(state: state_class):  # type: ignore[valid-type]
        ll = getattr(state, name)
        if ll:
            ll.pop()

    async def clear(state: state_class):  # type: ignore[valid-type]
        getattr(state, name).clear()

    async def remove(state: state_class, index: int):  # type: ignore[valid-type]
        ll = getattr(state, name)
        if 0 <= index < len(ll):
            del ll[index]

    append.__name__ = append.__qualname__ = f"append_{name}"
    pop.__name__ = pop.__qualname__ = f"pop_{name}"
    clear.__name__ = clear.__qualname__ = f"clear_{name}"
    remove.__name__ = remove.__qualname__ = f"remove_{name}"

    setattr(state_class, f"append_{name}", rx.event(append))
    setattr(state_class, f"pop_{name}", rx.event(pop))
    setattr(state_class, f"clear_{name}", rx.event(clear))
    setattr(state_class, f"remove_{name}", rx.event(remove))

    async def append_command(locator: str):
        registry = ChannelCtx.container().force_fetch(ResourceRegistry)
        item = await registry.get(locator)
        if not item:
            raise CommandError(
                code=CommandErrorCode.FAILED,
                message=f"{locator} not found",
            )
        url = _locator_to_url(locator)
        await _await_event(queue, AppendEvent(field=name, data=url))

    async def pop_command():
        await _await_event(queue, PopEvent(field=name))

    async def clear_command():
        await _await_event(queue, ClearEvent(field=name))

    async def remove_command(index: int):
        await _await_event(queue, RemoveEvent(field=name, index=index))

    return [
        PyCommand(
            func=append_command,
            name=f"append_{name}",
            doc=f"追加渲染一张图片到{name}列表，参数 locator 为资源定位符，必须作为 XML 属性传入。例如 <append_{name} locator=\"pil-image://host/path\" />",
        ),
        PyCommand(
            func=pop_command,
            name=f"pop_{name}",
            doc=f"弹出{name}列表最后一个元素",
        ),
        PyCommand(
            func=clear_command,
            name=f"clear_{name}",
            doc=f"清空{name}列表",
        ),
        PyCommand(
            func=remove_command,
            name=f"remove_{name}",
            doc=f"删除{name}列表中指定索引的元素",
        ),
    ]
