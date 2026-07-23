"""IdentityChannel:身份认知的 channel 体现。

- ``pin``: 把一个人钉进关注池
- ``bind_face``: 给一张陌生脸绑定姓名（替代旧 vision:remember）
- ``unbind_face``: 解除人脸绑定
- ``list_persons``: 列出所有认识的人
- ``note``: 记一条认知
- ``relate``: 记一条关系
- ``rename``: 改名字
- ``unenroll``: 软删一个人
- ``context_messages``: pin 池的唯一对外体现
"""

import logging
from typing import Optional

from ghoshell_container import IoCContainer
from ghoshell_moss import Message, PyChannel, Text
from ghoshell_moss.contracts import LoggerItf

from framework.identity.person_binder import PersonBinder
from framework.identity.service import IdentityService


class IdentityChannel:
    def __init__(
        self,
        identity: IdentityService,
        person_binder: Optional[PersonBinder] = None,
        logger: LoggerItf = None,
    ):
        self.identity = identity
        self.binder = person_binder
        self.logger = logger or logging.getLogger("Identity")

    # -- pin --

    async def pin(self, name: str):
        """把一个人钉进"当前关注"池。"""
        if not name or not name.strip():
            return
        pid = self.identity.find_by_name(name.strip())
        if pid is None:
            self.logger.debug("pin: '%s' 不在认识的人里,忽略", name)
            return
        self.identity.pin(pid)
        self.logger.info("pin: %s (person_id=%s)", name, pid)

    # -- face binding (new, replaces vision:remember) --

    async def bind_face(self, face_id: str, name: str):
        """给一张陌生脸绑定姓名。face_id 来自视觉感知中的陌生人标签。

        :param face_id: 视觉感知返回的匿名 face_id（如 face_0003）
        :param name: 这个人的真实姓名
        """
        if not face_id or not face_id.strip():
            raise ValueError("face_id 不能为空")
        if not name or not name.strip():
            raise ValueError("记住一个人需要真实姓名")

        if self.binder is None:
            raise RuntimeError("PersonBinder 未配置，无法绑定人脸")

        pid = self.binder.bind(face_id.strip(), name.strip())

        # 通知 app 侧 gallery：这张脸现在是 bound 的
        # （通过 Cache 机制，PersonBinderClient.refresh() 会感知到变化）
        self.identity.pin(pid)
        self.logger.info("bind_face: face_id=%s → person_id=%s name=%s", face_id, pid, name)
        return f"好的，记住了 {name}（face_id={face_id} → {pid}）"

    async def unbind_face(self, face_id: str):
        """解除人脸绑定（person 保留，不再认这张脸）。

        :param face_id: 要解除绑定的 face_id
        """
        if not face_id or not face_id.strip():
            raise ValueError("face_id 不能为空")
        if self.binder is None:
            raise RuntimeError("PersonBinder 未配置")
        ok = self.binder.unbind(face_id.strip())
        if ok:
            return f"已解除 face_id={face_id} 的绑定"
        return f"face_id={face_id} 没有绑定记录"

    async def list_persons(self):
        """列出所有认识的人。"""
        persons = self.identity.list_enabled()
        if not persons:
            return "还没有认识任何人"
        lines = [f"{name} (pid={pid})" for pid, name in persons]
        lines.append(f"\n共 {len(persons)} 人")
        return "\n".join(lines)

    # -- cognition (migrated from vision component) --

    async def note(self, name: str, fact: str):
        """记录关于某个已认识的人的认知。

        :param name: 已认识的人的名字
        :param fact: 要记住的一条认知
        """
        pid = self.identity.find_by_name(name.strip())
        if pid is None:
            raise ValueError(f"'{name}'还不在认识的人里，先用 bind_face 录入")
        if not fact or not fact.strip():
            raise ValueError("要记的认知不能为空")
        self.identity.remember_fact(pid, fact.strip())
        return f"好的，记住了关于 {name} 的事"

    async def relate(self, name: str, other_name: str, relation: str):
        """记录两个已认识的人之间的关系（单向：name 是 other_name 的 relation）。

        :param name: 关系主语
        :param other_name: 关系宾语
        :param relation: 关系描述，如 同事/朋友/老师/丈夫
        """
        pid = self.identity.find_by_name(name.strip())
        if pid is None:
            raise ValueError(f"'{name}'还不在认识的人里")
        other = self.identity.find_by_name(other_name.strip())
        if other is None:
            raise ValueError(f"'{other_name}'还不在认识的人里")
        if not relation or not relation.strip():
            raise ValueError("关系描述不能为空")
        self.identity.add_relation(pid, other, relation.strip())
        return f"好的，记下了 {name} 是 {other_name} 的{relation}"

    async def rename(self, old_name: str, new_name: str):
        """修改已注册用户的称呼。

        :param old_name: 当前名字
        :param new_name: 新称呼
        """
        pid = self.identity.find_by_name(old_name.strip())
        if pid is None:
            raise ValueError(f"'{old_name}'不在人脸库中，无法改名")
        self.identity.rename(pid, new_name.strip())
        return f"已将 {old_name} 改名为 {new_name}"

    async def unenroll(self, name: str):
        """软删一个人（可恢复）。

        :param name: 要删除的人的名字
        """
        pid = self.identity.find_by_name(name.strip())
        if pid is None:
            raise ValueError(f"'{name}'不在人脸库中")
        self.identity.set_enabled(pid, False)
        return f"已移除 {name}（可恢复）"

    # -- context --

    async def context_messages(self):
        lines = self.identity.pinned_context()
        return [
            Message.new(name="__identity_pinned__").with_content(Text(text=line))
            for line in lines
        ]

    def as_channel(self, channel: PyChannel = None):
        if channel is None:
            channel = PyChannel(
                name="identity",
                description="记住并关注对话中的人:bind_face 录入人脸,pin 钉进上下文",
                blocking=True,
            )
        channel.build.command()(self.pin)
        channel.build.command()(self.bind_face)
        channel.build.command()(self.unbind_face)
        channel.build.command()(self.list_persons)
        channel.build.command()(self.note)
        channel.build.command()(self.relate)
        channel.build.command()(self.rename)
        channel.build.command()(self.unenroll)
        channel.build.context_messages(self.context_messages)
        return channel


def _bootstrap_identity(channel: PyChannel, container: IoCContainer) -> None:
    identity = container.force_fetch(IdentityService)
    logger = container.force_fetch(LoggerItf)
    # PersonBinder 可选：host cell 启动时如果没配 PersonBinder(IoC 里没有),则只提供
    # pin/note/relate/rename/unenroll，face binding 命令会报友好错误。
    try:
        binder = container.force_fetch(PersonBinder)
    except Exception:
        binder = None
    IdentityChannel(identity, person_binder=binder, logger=logger).as_channel(channel)


# 模块级空壳 + bootstrap
identity_chan = PyChannel(
    name="identity",
    description="记住并关注对话中的人:bind_face 录入人脸,pin 钉进上下文",
    blocking=True,
)
identity_chan.on_bootstrap(_bootstrap_identity)
