import asyncio
import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.concepts.channel import ChannelCtx
from ghoshell_moss.core.concepts.command import PyCommand

from moss_in_reachy_mini.face_enrollment.service import FaceEnrollmentService
from moss_in_reachy_mini.state.abcd import BaseReachyState


class FaceEnrollmentState(BaseReachyState):
    NAME = "face_enrollment"
    DESCRIPTION = (
        "人脸录入状态：采集多角度人脸图像、训练识别模型、验证。完成或取消后自动返回 waken。\n"
        "【分轮规范】每个步骤必须单独一轮，不可在同一响应中批量发出多条命令：\n"
        "  轮1: 进入状态，告知用户开始，引导正面看镜头\n"
        "  轮2: capture_frame(pose=\"front\") → 等结果 → 告知用户慢慢转向左侧\n"
        "  轮3: capture_frame(pose=\"left\") → 等结果 → 告知用户慢慢转向右侧\n"
        "  轮4: capture_frame(pose=\"right\") → 等结果 → 告知用户保持不动，开始训练\n"
        "  轮5: train → 等结果 → verify，verify 完成后自动返回 waken"
    )

    def __init__(self, service: FaceEnrollmentService, logger: LoggerItf = None):
        self._service = service
        self.logger = logger or logging.getLogger("FaceEnrollmentState")

        self._own_commands = {
            "capture_frame": PyCommand(
                self._service.capture_frame,
                name="capture_frame",
                blocking=True,
            ),
            "train": PyCommand(
                self._service.train,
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
        pass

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

    def own_commands(self) -> dict[str, PyCommand]:
        return self._own_commands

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

    async def _switch_to_waken(self):
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            await runtime.execute_command("switch_state", kwargs={"name": "waken"})
        else:
            self.logger.warning("FaceEnrollmentState: ChannelCtx.runtime() is None, cannot switch to waken")
