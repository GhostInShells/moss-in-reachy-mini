"""通用文件编辑 channel —— 任何 MOSS app 都能 import_channels 挂载的可复用编辑器。

设计边界（用户明确）：**不做强约束**。channel 不做 glob 白名单硬拦、不强制写前校验。
app 只声明「暴露哪些文件」——一份由 provider 现取的清单，清单本身就是边界：
AI 只能读/写/改清单里的文件，provider 返回什么就只能碰什么。app 特有的写后动作
（rescan/reload、领域校验报告）通过可选 ``post_write`` 回调留给 app，channel 不介入。

- ``EditableFile``：app 暴露单个文件的抽象基类（name + read + write），app 继承实现，
  不强依赖 Storage。
- ``FileProvider``：``() -> Sequence[EditableFile]``，每轮现取，反映最新清单。
- ``build_file_edit_channel``：工厂，产出带 write_file / edit_file 命令 +（可选）
  全量原文视图 context_messages 的 channel。

编辑机制（SEARCH/REPLACE 解析、0/多命中定位、节结构报告）全来自 text_edit，零领域语义。
"""

import inspect
from abc import ABC, abstractmethod
from typing import Awaitable, Callable, Sequence

from ghoshell_moss import Message, Text
from ghoshell_moss.core.blueprint.channel_builder import Channel, Observe, new_channel

from framework.channels.text_edit import (
    FileEditError,
    match_sections,
    parse_search_replace_block,
    section_titles,
)

__all__ = [
    "EditableFile",
    "FileProvider",
    "PostWrite",
    "build_file_edit_channel",
]


class EditableFile(ABC):
    """app 暴露给编辑 channel 的单个文件。app 继承并实现 read/write，不强依赖存储后端。

    ``name`` 是 AI 定位文件的逻辑名（如 "01-all.md"）；read/write 直接走后端字节。
    app 可在 ``write`` 里自行做任意校验（不强制），校验失败抛 ``FileEditError``
    则 channel 转 Observe 报错。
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


FileProvider = Callable[[], Sequence[EditableFile]]
PostWrite = Callable[[str], Awaitable[str] | str]


def build_file_edit_channel(
    provider: FileProvider,
    *,
    name: str = "file_edit",
    description: str = (
        "文件编辑器：读取/整写/局部改 app 暴露的文件。write_file 整写，"
        "edit_file 用 SEARCH/REPLACE 块局部改。可编辑文件的原文见 context。"
    ),
    post_write: PostWrite | None = None,
    inject_source: bool = True,
) -> Channel:
    """构建通用文件编辑 channel。

    :param provider: 现取「暴露哪些文件」的回调。返回的 EditableFile 清单就是边界，
        清单外的 name 一律报错。
    :param post_write: 可选写后回调，收刚写的文件 name，返回追加进 Observe 的报告串
        （app 用它做 rescan/reload、领域结构报告等）。可 async。
    :param inject_source: 为 True 时 context_messages 注入清单内每个文件的全量原文
        （所见即所改，edit 的 SEARCH 才能逐字对齐）。
    """

    channel = new_channel(name=name, description=description)

    def _find(file_name: str) -> EditableFile:
        files = provider()
        for f in files:
            if f.name == file_name:
                return f
        opts = "、".join(f.name for f in files) or "（无）"
        raise FileEditError(
            f"文件「{file_name}」不在可编辑清单中。可编辑：{opts}。"
        )

    async def _run_post_write(file_name: str) -> str:
        if post_write is None:
            return ""
        result = post_write(file_name)
        if inspect.isawaitable(result):
            result = await result
        return result or ""

    @channel.build.command()
    async def write_file(name: str, *, text__: str = "") -> Observe:
        """整写文件，text__ 为磁盘全文（一个字节不差）。文件不存在或大半推翻用 write；改一处用 edit。"""
        try:
            f = _find(name)
        except FileEditError as e:
            return Observe.new(f"未写入：{e}")
        existed = True
        try:
            f.read()
        except (FileEditError, FileNotFoundError, OSError):
            existed = False
        try:
            f.write(text__)
        except FileEditError as e:
            return Observe.new(f"未写入：{e}")
        head = f"已写入 {name}（{'覆盖' if existed else '新建'}）。"
        report = await _run_post_write(name)
        if not report:
            titles = section_titles(text__)
            struct = "，节结构：" + " → ".join(titles) if titles else ""
            report = f"落盘成功{struct}。"
        return Observe.new(f"{head}{report}")

    @channel.build.command()
    async def edit_file(name: str, *, text__: str = "") -> Observe:
        """局部修改文件。text__ 内为 SEARCH/REPLACE 块（一次一处，不做批量）。
        SEARCH/REPLACE 标记含 <，必须用 CDATA 包裹：:

          <![CDATA[
          <<<<<<< SEARCH
          原文（从 context 原文视图逐字复制，含空行与标点）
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
        try:
            old_text, new_text = parse_search_replace_block(text__)
        except FileEditError as e:
            return Observe.new(f"SEARCH/REPLACE 格式错误：{e}")
        try:
            f = _find(name)
            text = f.read()
        except (FileEditError, FileNotFoundError, OSError) as e:
            return Observe.new(f"未修改：{e}")
        hits = match_sections(text, old_text)
        if not hits:
            return Observe.new(
                f"old_text 在 {name} 中找到 0 处。请对照 context 中的原文视图"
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
        where = f"（## {hits[0]}）" if hits[0] != "文首" else ""
        head = f"已改 1 处{where}。"
        report = await _run_post_write(name)
        return Observe.new(f"{head}{report}" if report else head)

    if inject_source:

        @channel.build.context_messages
        async def source_view() -> list[Message]:
            """全量原文视图：清单内每个文件的磁盘原文（所见即所改）。

            edit 的 old_text 必须与磁盘字节逐字一致，故注入原文而非渲染视图；
            改文件后下一轮重取自动反映新内容。
            """
            files = provider()
            if not files:
                return []
            blocks = []
            for f in files:
                try:
                    raw = f.read()
                except (FileEditError, FileNotFoundError, OSError):
                    raw = "（读取失败）"
                blocks.append(f"───── {f.name} ─────\n{raw}")
            body = "【原文视图】可编辑文件的磁盘原文（所见即所改）：\n\n" + "\n\n".join(
                blocks
            )
            return [
                Message.new(name="__file_edit_source__").with_content(Text(text=body))
            ]

    return channel
