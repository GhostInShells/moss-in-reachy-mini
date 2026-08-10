"""Bumi 躯体控制器 — StatefulChannel 装配。

设计原则(对齐 reachy_mini 架构 + F1 的"失能调试优先"):

- 根 channel `bumi` 提供**任何状态都可用**的遥测命令:
  `health / mode / joints / imu / battery`。
- 动作命令按需加入: 使能/动作一律先封装"边沿触发 + 模式确认"安全逻辑
  再进 channel(见 FEATURE.md 安全红线)。
- 默认状态 `disabled`(失能态)由 bootstrap 切入,是最安全的基础调试态;
  后续 workmode 状态机(阶段 4)在这里扩展。
"""

from __future__ import annotations

import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import Message, PyChannel, Text
from ghoshell_moss.core.concepts.channel import ChannelCtx

from sdk import BumiSdkClient, mode_name
from state import DisabledState


class BumiController:
    """Bumi 躯体控制器 — 遥测起步 + 状态机装配。"""

    def __init__(
        self,
        sdk: BumiSdkClient,
        logger: LoggerItf | logging.Logger | None = None,
    ):
        self._sdk = sdk
        self.logger = logger or logging.getLogger("bumi.controller")
        self._disabled = DisabledState()

    # -- 遥测命令(根级,任何状态可用) -----------------------------------------

    async def health(self) -> dict:
        mode = self._sdk.mode()
        return {
            "connected": self._sdk.connected,
            "mode": mode,
            "mode_name": mode_name(mode),
            "note": (
                "SDK 未连接(app 以调试态运行,遥测为空)"
                if not self._sdk.connected
                else f"当前 workmode={mode}({mode_name(mode)}),失能调试态"
            ),
        }

    async def mode(self) -> dict:
        mode = self._sdk.mode()
        return {"mode": mode, "mode_name": mode_name(mode)}

    async def joints(self) -> dict:
        joints = self._sdk.joint_state()
        return {
            "connected": self._sdk.connected,
            "count": len(joints) if joints else 0,
            "joints": joints or [],
            "note": (
                ""
                if joints
                else "关节数据未就绪(形状未校准或 SDK 未连接),见 src/sdk.py _normalize_joints"
            ),
        }

    async def imu(self) -> dict:
        data = self._sdk.imu()
        return {"connected": self._sdk.connected, "imu": data}

    async def battery(self) -> dict:
        data = self._sdk.bms()
        return {"connected": self._sdk.connected, "bms": data}

    # -- context -------------------------------------------------------------

    async def context_messages(self) -> list[Message]:
        mode = self._sdk.mode()
        text = (
            f"Bumi 躯体控制根 channel。当前 workmode={mode}({mode_name(mode)})。\n"
            "可用遥测命令: health / mode / joints / imu / battery。\n"
            "动作命令(使能/行走/示教)按需开发,当前以失能调试起步。"
        )
        return [Message.new(name="__bumi_state__").with_content(Text(text=text))]

    # -- channel assembly ----------------------------------------------------

    def as_channel(self, channel: PyChannel | None = None) -> PyChannel:
        if channel is None:
            channel = PyChannel(
                name="bumi",
                description="Bumi 人形机器人躯体控制根 channel(遥测起步,动作按需加入)",
                blocking=True,
            )

        channel.build.command(name="health", doc="Bumi 健康快照: SDK 连接 + 当前 workmode + 模式名")(self.health)
        channel.build.command(name="mode", doc="当前 workmode 值 + 模式名(失能=30/保护=26)")(self.mode)
        channel.build.command(name="joints", doc="21 关节状态列表(id/pos/vel/effort)")(self.joints)
        channel.build.command(name="imu", doc="IMU 数据(方向/角速度/加速度)")(self.imu)
        channel.build.command(name="battery", doc="电池 BMS 数据(电压/电量/温度)")(self.battery)

        channel.build.context_messages(self.context_messages)
        channel.build.startup(self.bootstrap)
        channel.build.close(self.aclose)

        channel.with_state(self._disabled, is_default=True)

        return channel

    # -- lifecycle -----------------------------------------------------------

    async def bootstrap(self) -> None:
        self.logger.info("BumiController bootstrap: 切入 disabled(失能遥测)态")
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            try:
                await runtime.switch_state("disabled")
            except Exception as e:  # 状态未注册时(测试环境)不阻塞启动
                self.logger.warning("switch_state(disabled) 失败: %s", e)

    async def aclose(self) -> None:
        self.logger.info("BumiController close")
