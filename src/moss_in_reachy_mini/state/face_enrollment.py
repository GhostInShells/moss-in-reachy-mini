import asyncio
import logging

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import Message, Text
from ghoshell_moss.core.blueprint.channel_builder import CommandUtil
from ghoshell_moss.core.blueprint.mindflow import Priority, Signal
from ghoshell_moss.core.concepts.channel import ChannelCtx

from moss_in_reachy_mini.face_enrollment.service import FaceEnrollmentService
from moss_in_reachy_mini.state.abcd import BaseReachyState

_POSES = ["front", "left", "right"]
_POSE_LABELS = {"front": "正面", "left": "左侧", "right": "右侧"}


class FaceEnrollmentState(BaseReachyState):
    NAME = "face_enrollment"
    DESCRIPTION = "人脸录入状态：自动采集正面/左侧/右侧图像、训练、验证，全程无需 Ghost 介入。通过 start_face_enrollment 命令进入。"

    def __init__(self, service: FaceEnrollmentService, logger: LoggerItf = None):
        self._service = service
        self.logger = logger or logging.getLogger("FaceEnrollmentState")
        self._current_name: str = ""
        self._running: bool = False

    def set_name(self, name: str) -> None:
        self._current_name = name

    @property
    def is_running(self) -> bool:
        return self._running

    async def on_startup(self):
        # _current_name 由 start_face_enrollment 在 switch_state 之前设置，这里不重置
        self._running = False

    async def on_close(self):
        self._current_name = ""
        self._running = False

    async def on_idle(self):
        name = self._current_name
        if not name:
            self.logger.warning("FaceEnrollmentState: no name set, returning to waken")
            await self._switch_to_waken()
            return

        self._running = True
        try:
            await self._run_enrollment(name)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("FaceEnrollmentState: enrollment error")
            self._send_signal(f"{name} 的人脸录入出现错误，已取消")
        finally:
            self._running = False
            await self._switch_to_waken()

    async def _run_enrollment(self, name: str):
        for pose in _POSES:
            label = _POSE_LABELS[pose]

            await asyncio.sleep(2.5)  # 留给用户调整姿势

            success = False
            for _ in range(5):
                ok = await self._service.capture_frame(name, pose)
                if ok:
                    success = True
                    break
                await asyncio.sleep(1.0)

            if not success:
                self._send_signal(f"{name} 的人脸{label}采集失败，请重新尝试录入")
                return

        train_ok = self._service.train(name)
        if not train_ok:
            self._send_signal(f"{name} 的人脸模型训练失败，请重新尝试录入")
            return

        verified = await self._service.verify(name)
        if verified:
            self._send_signal(f"{name} 的人脸录入成功，现在我能认出你了！")
        else:
            self._send_signal(f"{name} 的人脸已录入，但验证未通过，可以稍后重新录入")

    def _send_signal(self, text: str) -> None:
        try:
            signal = Signal.new(
                "input",
                Message.new().with_content(Text(text=text)),
                priority=Priority.INFO,
                description="face_enrollment progress",
            )
            CommandUtil.send_signal(signal)
        except Exception:
            self.logger.exception("FaceEnrollmentState: failed to send signal: %s", text)

    async def _switch_to_waken(self):
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            await runtime.execute_command("switch_state", kwargs={"name": "waken"})
        else:
            self.logger.warning("FaceEnrollmentState: ChannelCtx.runtime() is None")
