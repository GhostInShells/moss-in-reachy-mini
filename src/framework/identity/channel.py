"""IdentityChannel:pin 池对外的 channel 体现。

- ``pin`` command:把一个人钉进关注池(收 name → find_by_name → service.pin)。
- ``context_messages``:pin 池的唯一对外体现,dump 在池且在线的人的认知。

机体无关:只依赖 IdentityService,不碰任何感知源 / 机体 channel。换机体原样搬走。
async 只是壳——纯内存逻辑在同步的 IdentityService 里(见 service.py pin 池注释)。
"""

import logging

from ghoshell_container import IoCContainer
from ghoshell_moss import Message, PyChannel, Text
from ghoshell_moss.contracts import LoggerItf

from framework.identity.service import IdentityService


class IdentityChannel:
    def __init__(self, identity: IdentityService, logger: LoggerItf = None):
        self.identity = identity
        self.logger = logger or logging.getLogger("Identity")

    async def pin(self, name: str):
        """把一个人钉进"当前关注"池,下轮起 Lynn 的上下文带上此人的认知。

        当对话聚焦到某个已认识的人(正在跟他说话、提到他)时调用,让 Lynn 记得他是谁、
        之前聊过什么。池子先入先出,自动汰换旧的,无需手动取消。

        :param name: 已认识(已录入)的人的名字。认不出则静默忽略,不打断对话。
        """
        if not name or not name.strip():
            return
        pid = self.identity.find_by_name(name.strip())
        if pid is None:
            self.logger.debug("pin: '%s' 不在认识的人里,忽略", name)
            return
        self.identity.pin(pid)
        self.logger.info("pin: %s (person_id=%s)", name, pid)

    async def context_messages(self):
        lines = self.identity.pinned_context()
        return [
            Message.new(name="__identity_pinned__").with_content(Text(text=line))
            for line in lines
        ]

    def as_channel(self, channel: PyChannel = None):
        """把 pin command + context_messages 挂到 channel 上。

        传入已有 channel(host 侧的模块级对象)则原地构建,不传则新建一个 —— 与
        ``MossInReachyMini.as_channel`` 同套路,让 host 能先 import 空壳、bootstrap 再填。
        """
        if channel is None:
            channel = PyChannel(
                name="identity",
                description="记住并关注对话中的人:pin 把某人钉进上下文,让 Lynn 带着对他的认知交流",
                blocking=True,
            )
        channel.build.command()(self.pin)
        channel.build.context_messages(self.context_messages)
        return channel


def _bootstrap_identity(channel: PyChannel, container: IoCContainer) -> None:
    """挂 main 的 identity channel 的构建钩子。

    从 IoC 拿共享的 ``IdentityService`` 单例(与视觉 perceiver 同一实例),把 pin command +
    context_messages 原地建到 channel 上。自带 bootstrap —— 不靠别的 channel 隔空来填。
    """
    identity = container.force_fetch(IdentityService)
    logger = container.force_fetch(LoggerItf)
    IdentityChannel(identity, logger=logger).as_channel(channel)


# 模块级空壳 + 自己的 bootstrap(同 reachy_mini_chan 的路子):import 期只有名字/描述,
# 运行期由 _bootstrap_identity 填命令。各处 main 直接 import_channels(identity_chan) 即可。
identity_chan = PyChannel(
    name="identity",
    description="记住并关注对话中的人:pin 把某人钉进上下文,让 Lynn 带着对他的认知交流",
    blocking=True,
)
identity_chan.on_bootstrap(_bootstrap_identity)
