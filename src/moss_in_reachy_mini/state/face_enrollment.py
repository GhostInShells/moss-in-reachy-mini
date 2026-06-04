import asyncio
import logging
from typing import Optional

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.concepts.command import PyCommand

from moss_in_reachy_mini.face_enrollment.service import FaceEnrollmentService
from moss_in_reachy_mini.state.abcd import BaseReachyState

_POSE_LABELS = {"front": "正面", "left": "左侧", "right": "右侧"}


class FaceEnrollmentState(BaseReachyState):
    NAME = "face_enrollment"
    DESCRIPTION = "人脸录入状态：AI 自主决定采集策略，分步引导用户完成人脸录入、训练、验证。验证成功后自动切回唤醒状态。"

    def __init__(self, service: FaceEnrollmentService, logger: LoggerItf = None):
        self._service = service
        self.logger = logger or logging.getLogger("FaceEnrollmentState")
        self._target_name: Optional[str] = None
        self._busy = False

        self._own_commands = {
            "capture_frame": PyCommand(
                self._on_capture_frame,
                name="capture_frame",
                doc="采集当前的人脸图像。调用前必须告诉用户面对的方向。一次只采集一张，等结果返回后再继续。"
                    ":param pose: 角度标识，如 front、left、right 等，由你自行决定",
                blocking=True,
            ),
            "train": PyCommand(
                self._on_train,
                name="train",
                doc="训练人脸识别模型。必须在正面、左侧、右侧三个角度全部采集成功后调用。调用前告诉用户「正在学习你的样子」。",
                blocking=True,
            ),
            "verify": PyCommand(
                self._on_verify,
                name="verify",
                doc="验证人脸录入是否成功。必须在训练完成后调用。调用前告诉用户「让我看看能不能认出你」。验证成功后自动切回唤醒状态，无需手动切换。"
                     "如果验证未通过，告诉用户需要重新录入。",
                blocking=True,
            ),
            "cancel_enrollment": PyCommand(
                self._on_cancel,
                name="cancel_enrollment",
                doc="取消当前人脸录入流程。当用户说「取消」「算了」「不录了」时调用。调用后自动切回唤醒状态。",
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
            f"正在为 {name} 录入人脸。可用命令：",
            f"- capture_frame(pose)：采集一张人脸照片，pose 为角度描述（如 front、left、right 等，由你自行决定）",
            f"- train()：训练人脸识别模型",
            f"- verify()：验证识别是否成功，通过后自动切回唤醒状态",
            f"- cancel_enrollment()：中止录入，切回唤醒状态",
            "",
            "你需要自己决定采集多少个角度、什么角度、何时训练、何时验证。",
            "每次只向用户说一句话 + 执行一个命令，等待结果返回后再继续。",
            "如果命令返回失败，告诉用户并重试。",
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
                return f"{_POSE_LABELS.get(pose, pose)}采集成功"
            return f"{_POSE_LABELS.get(pose, pose)}采集失败，请让用户调整姿势后重试"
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
                return "模型训练成功"
            return "模型训练失败，可能需要重新采集照片"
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
                if runtime is not None:
                    await runtime.execute_command("switch_state", kwargs={"name": "waken"})
                return f"验证成功，{name}的人脸录入完成"
            return f"验证未通过，未能识别出{name}，建议重新录入"
        finally:
            self._busy = False

    async def _on_cancel(self) -> str:
        name = self._target_name or "用户"
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            await runtime.execute_command("switch_state", kwargs={"name": "waken"})
        return f"已取消{name}的人脸录入，返回唤醒状态"

    # -- lifecycle --------------------------------------------------------------

    async def on_startup(self):
        self._busy = False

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
