import asyncio
import logging
from typing import List

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import Message, Text
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.concepts.command import PyCommand

from moss_in_reachy_mini.face_enrollment.service import FaceEnrollmentService
from moss_in_reachy_mini.state.abcd import BaseReachyState

_POSES = ["front", "left", "right"]
_POSE_LABELS = {"front": "正面", "left": "左侧", "right": "右侧"}


class FaceEnrollmentState(BaseReachyState):
    NAME = "face_enrollment"
    DESCRIPTION = "人脸录入状态：分步采集正面/左侧/右侧图像、训练、验证。完成或取消后自动返回 waken。"

    def __init__(self, service: FaceEnrollmentService, logger: LoggerItf = None):
        self._service = service
        self.logger = logger or logging.getLogger("FaceEnrollmentState")

        self._current_name: str = ""
        self._captured_poses: list[str] = []
        self._trained: bool = False

        self._own_commands = {
            "capture_frame": PyCommand(
                self._capture_frame,
                name="capture_frame",
                blocking=True,
            ),
            "train": PyCommand(
                self._train,
                name="train",
                blocking=True,
            ),
            "verify": PyCommand(
                self._verify_and_exit,
                name="verify",
                blocking=True,
            ),
            "cancel_enrollment": PyCommand(
                self._cancel_and_exit,
                name="cancel_enrollment",
                blocking=True,
            ),
        }

    async def on_startup(self):
        self._current_name = ""
        self._captured_poses = []
        self._trained = False

    async def on_close(self):
        pass

    async def on_idle(self):
        self.logger.info("FaceEnrollmentState.on_idle: 120s timeout")
        try:
            await asyncio.sleep(120)
            self.logger.info("FaceEnrollmentState idle 120s, switching back to waken")
            await self._switch_to_waken()
        except asyncio.CancelledError:
            pass

    async def get_context_messages(self) -> List[Message]:
        step = self._next_step_hint()
        return [
            Message.new("face_enrollment_progress").with_content(
                Text(text=f"[人脸录入进度] {step}\n每轮只执行一个命令，等待结果后再进行下一步。")
            )
        ]

    def own_commands(self) -> dict[str, PyCommand]:
        return self._own_commands

    # -- command wrappers --

    async def _capture_frame(self, name: str, pose: str) -> str:
        success = await self._service.capture_frame(name, pose)
        if success:
            self._current_name = name
            if pose not in self._captured_poses:
                self._captured_poses.append(pose)
            return f"已采集 {name} 的 {_POSE_LABELS.get(pose, pose)} 图像"
        return "采集失败：未检测到人脸，请确认用户面部在摄像头视野中"

    def _train(self, name: str) -> str:
        success = self._service.train(name)
        if success:
            self._trained = True
            return f"{name} 的人脸模型训练完成"
        return f"训练失败：没有找到 {name} 的有效人脸图像"

    async def _verify_and_exit(self, name: str) -> str:
        recognized = await self._service.verify(name)
        await self._switch_to_waken()
        if recognized:
            return f"验证成功，已能识别 {name}"
        return f"验证失败，未能识别 {name}"

    async def _cancel_and_exit(self, name: str) -> str:
        self._service.clear_enrollment(name)
        await self._switch_to_waken()
        return f"已清理 {name} 的录入数据"

    # -- helpers --

    def _next_step_hint(self) -> str:
        remaining = [p for p in _POSES if p not in self._captured_poses]
        if remaining:
            next_pose = remaining[0]
            label = _POSE_LABELS[next_pose]
            done = "、".join(_POSE_LABELS[p] for p in self._captured_poses) if self._captured_poses else "无"
            name_hint = f'name="{self._current_name}"' if self._current_name else 'name=<用户姓名>'
            return (
                f"已采集: [{done}]。"
                f"引导用户摆 {label} 姿势，调用 capture_frame({name_hint}, pose=\"{next_pose}\")"
            )
        if not self._trained:
            return f"三个角度采集完成，调用 train(name=\"{self._current_name}\")"
        return f"训练完成，调用 verify(name=\"{self._current_name}\") 验证并结束录入"

    async def _switch_to_waken(self):
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            await runtime.execute_command("switch_state", kwargs={"name": "waken"})
        else:
            self.logger.warning("FaceEnrollmentState: ChannelCtx.runtime() is None, cannot switch to waken")
