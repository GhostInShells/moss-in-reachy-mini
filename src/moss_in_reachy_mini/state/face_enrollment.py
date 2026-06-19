import asyncio
import logging
from typing import Optional

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.blueprint.channel_builder import CommandUtil
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.concepts.command import PyCommand
from ghoshell_moss.core.blueprint.states_channel import StatefulChannelRuntime

from moss_in_reachy_mini.face_enrollment.service import FaceEnrollmentService
from moss_in_reachy_mini.state.abcd import BaseReachyState

_POSE_LABELS = {"front": "正面", "left": "左侧", "right": "右侧"}


class FaceEnrollmentState(BaseReachyState):
    NAME = "face_enrollment"
    DESCRIPTION = "人脸录入状态：AI自主决定采集策略，每次只能说一句话并执行一个命令，禁止批量命令，禁止使用vision:look。流程：capture_frame→train→verify→自动切回waken。"

    def __init__(self, service: FaceEnrollmentService, logger: LoggerItf = None):
        self._service = service
        self.logger = logger or logging.getLogger("FaceEnrollmentState")
        self._target_name: Optional[str] = None
        self._busy = False

        self._own_commands = {
            "capture_frame": PyCommand(
                self._on_capture_frame,
                name="capture_frame",
                doc="【人脸录入专用，严禁用 vision:look 代替】保存当前人脸图像用于后续训练。"
                    "调用前先告诉用户面对的方向。一次只采集一张，等结果返回后再继续。"
                    ":param pose: 角度标识，如 front、left、right 等，由你自行决定",
                blocking=True,
            ),
            "train": PyCommand(
                self._on_train,
                name="train",
                doc="用已采集的人脸数据训练识别模型。必须在所有角度的 capture_frame 都成功后调用。调用前告诉用户「正在学习你的样子」。训练完成前不可调用 verify。",
                blocking=True,
            ),
            "verify": PyCommand(
                self._on_verify,
                name="verify",
                doc="验证人脸识别模型是否训练成功。必须在 train() 成功后才能调用。调用前告诉用户「让我看看能不能认出你」。验证成功自动切回 waken，失败则需重新采集。",
                blocking=True,
            ),
            "cancel_enrollment": PyCommand(
                self._on_cancel,
                name="cancel_enrollment",
                doc="取消当前人脸录入流程。当用户说「取消」「算了」「不录了」时调用。调用后自动切回 waken。",
                blocking=True,
            ),
        }

    def set_name(self, name: str) -> None:
        self._target_name = name

    @property
    def current_name(self) -> str:
        return self._target_name or ""

    def own_commands(self) -> dict[str, PyCommand]:
        return self._own_commands

    async def get_context_messages(self):
        name = self._target_name or "用户"
        return [
            f"！！！正在为 {name} 录入人脸！！！",
            "",
            "【强制规则 — 违反将导致录入失败】",
            "1. 禁止调用 vision:look、vision 子通道的任何命令。采集人脸数据唯一途径是 capture_frame。",
            "2. 每轮只能说一句话 + 调用一个命令，必须等待 COMMAND-RESULT 返回后再继续下一步。",
            "   严禁在一个 <request/> 块中放多个命令。一次只发一个命令。",
            "3. 必须先 capture_frame 采集足够角度 → 再 train 训练 → 最后 verify 验证。缺任何一步都会失败。",
            "4. 采集过程中不要说「让我看看」「我看一下」——直接告诉用户怎么做，然后调用 capture_frame。",
            "",
            "【可用命令】",
            f"- capture_frame(pose)：采集并保存人脸数据。pose 为角度：front=正面、left=左侧、right=右侧",
            f"- train()：用已采集的数据训练识别模型。训练完成后才能 verify",
            f"- verify()：验证识别。成功后自动切回 waken。失败则需重新采集",
            f"- cancel_enrollment()：中止录入",
            "",
            "【建议流程】正面→左侧→右侧→训练→验证，每个角度成功后再下一个。",
        ]

    # -- command handlers -------------------------------------------------------

    async def _on_capture_frame(self, pose: str) -> str:
        if self._busy:
            return "上一个命令还未完成，请等待结果后再继续下一步"
        name = self._target_name
        if not name:
            return "错误：未设置用户名，请重新开始录入"
        self._busy = True
        try:
            ok = await self._service.capture_frame(name, pose)
            if ok:
                label = _POSE_LABELS.get(pose, pose)
                return CommandUtil.observe(
                    f"{label}采集成功。继续下一步：告诉用户换一个角度，调用 capture_frame 采集。"
                    f"如果三个角度（正面、左侧、右侧）都已采集完成，调用 train()。"
                )
            return CommandUtil.observe(
                f"{_POSE_LABELS.get(pose, pose)}采集失败：5秒内未检测到人脸。"
                f"可能用户走开了，也可能姿势不对。根据上下文判断原因并告诉用户，"
                f"然后重试 capture_frame(pose=\"{pose}\")。"
            )
        finally:
            self._busy = False

    async def _on_train(self) -> str:
        if self._busy:
            return "上一个命令还未完成，请等待结果后再继续下一步"
        name = self._target_name
        if not name:
            return "错误：未设置用户名"
        self._busy = True
        try:
            ok = self._service.train(name)
            if ok:
                return CommandUtil.observe(
                    "模型训练成功。下一步：告诉用户「让我看看能不能认出你」，然后调用 verify()。"
                )
            return CommandUtil.observe(
                "模型训练失败，告诉用户需要重新采集照片。"
            )
        finally:
            self._busy = False

    async def _on_verify(self) -> str:
        if self._busy:
            return "上一个命令还未完成，请等待结果后再继续下一步"
        name = self._target_name
        if not name:
            return "错误：未设置用户名"
        self._busy = True
        try:
            ok = await self._service.verify(name)
            if ok:
                runtime = ChannelCtx.runtime()
                if isinstance(runtime, StatefulChannelRuntime):
                    await runtime.switch_state("waken")
                elif runtime is not None:
                    await runtime.execute_command("switch_state", kwargs={"name": "waken"})
                return CommandUtil.observe(
                    f"验证成功，{name}的人脸录入完成！已自动返回唤醒状态，你可以正常对话了。"
                )
            return CommandUtil.observe(
                f"验证未通过，未能识别出{name}。告诉用户需要重新录入，从 capture_frame 开始。"
            )
        finally:
            self._busy = False

    async def _on_cancel(self) -> str:
        name = self._target_name or "用户"
        runtime = ChannelCtx.runtime()
        if isinstance(runtime, StatefulChannelRuntime):
            await runtime.switch_state("waken")
        elif runtime is not None:
            await runtime.execute_command("switch_state", kwargs={"name": "waken"})
        return CommandUtil.observe(f"已取消{name}的人脸录入，返回唤醒状态。")

    # -- lifecycle --------------------------------------------------------------

    async def on_startup(self):
        self._busy = False
        self._service.reset()

    async def on_close(self):
        self._target_name = None

    async def on_idle(self):
        try:
            await asyncio.sleep(120)
        except asyncio.CancelledError:
            return
        self.logger.warning("FaceEnrollmentState: idle timeout, switching to waken")
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            await runtime.execute_command("switch_state", kwargs={"name": "waken"})
