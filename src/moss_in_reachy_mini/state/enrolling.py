import asyncio
import logging
from pathlib import Path
from typing import Optional

import cv2
from ghoshell_moss.contracts import Storage, LoggerItf
from ghoshell_moss.core.concepts.channel import ChannelCtx
from reachy_mini import ReachyMini

from moss_in_reachy_mini.camera.camera_worker import CameraWorker
from moss_in_reachy_mini.camera.face_recognizer import FaceRecognizer
from moss_in_reachy_mini.state.abcd import BaseReachyState


class EnrollingState(BaseReachyState):
    """人脸注册状态 — 自动化流程，不需要暴露命令给 LLM。"""

    NAME = "enrolling"
    DESCRIPTION = "人脸注册状态：自动引导用户完成人脸录入，完成后返回唤醒状态。"

    def __init__(
        self,
        mini: ReachyMini,
        camera_worker: CameraWorker,
        face_recognizer: FaceRecognizer,
        storage: Storage,
        stop_tracking_fn=None,
        head_reset_fn=None,
        start_tracking_fn=None,
        speak_fn=None,
        logger: LoggerItf = None,
    ):
        self._mini = mini
        self._camera_worker = camera_worker
        self._face_recognizer = face_recognizer
        self.logger = logger or logging.getLogger("EnrollingState")
        self._storage = storage
        self.target_name: Optional[str] = None

        self._stop_tracking = stop_tracking_fn
        self._head_reset = head_reset_fn
        self._start_tracking = start_tracking_fn
        self._speak_fn = speak_fn

        self._max_retries = 2
        self._pose_wait_seconds = 8
        self._face_detect_attempts = 5
        self._verify_attempts = 3
        self._registration_task: Optional[asyncio.Task] = None
        self._cancelled = False

    async def on_startup(self):
        self._cancelled = False
        self._mini.enable_motors()
        if self._stop_tracking:
            await self._stop_tracking()
        if self._head_reset:
            await self._head_reset(idle_mode="hold")
        # yield to event loop so the previous state's idle task can finish cancelling
        await asyncio.sleep(0.1)
        self._registration_task = asyncio.create_task(self._start_registration_process())

    async def on_close(self):
        self._cancelled = True
        if self._registration_task and not self._registration_task.done():
            self._registration_task.cancel()
            try:
                await asyncio.wait_for(self._registration_task, timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        self._registration_task = None

    async def on_idle(self):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            pass

    async def _start_registration_process(self):
        try:
            await self._do_registration()
        except asyncio.CancelledError:
            self.logger.info("Registration process cancelled")
            raise
        except Exception:
            self.logger.exception("Registration process failed with unexpected error")
            await self._speak("录入过程出现异常，返回唤醒模式。")
            await self._return_to_waken_state()
        finally:
            self.target_name = None

    async def _do_registration(self):
        if not self.target_name:
            await self._speak("抱歉，未获取到用户名称，返回唤醒模式。")
            await self._return_to_waken_state()
            return

        is_update = self.target_name in self._face_recognizer.known_faces
        if is_update:
            await self._speak(f"好的，{self.target_name}，开始更新你的人脸数据。")
        else:
            await self._speak(f"好的，开始为{self.target_name}录入人脸。")
        await asyncio.sleep(3)

        for attempt in range(1, self._max_retries + 1):
            success = await self._capture_user_images()
            if not success:
                if attempt < self._max_retries:
                    await self._speak("拍照失败，我们重新来一次。")
                    await asyncio.sleep(3)
                    continue
                await self._speak("多次拍照失败，返回唤醒模式。")
                await self._return_to_waken_state()
                return

            await self._speak("照片拍好了，正在学习你的样子。")
            await asyncio.sleep(2)

            success = await self._train_face()
            if not success:
                if attempt < self._max_retries:
                    await self._speak("学习失败，我们重新拍一次。")
                    await asyncio.sleep(3)
                    continue
                await self._speak("多次学习失败，返回唤醒模式。")
                await self._return_to_waken_state()
                return

            await self._speak("学习完成，让我看看能不能认出你。请面向我。")
            await asyncio.sleep(4)

            recognized = await self._verify_recognition()
            if recognized:
                if is_update:
                    await self._speak(f"好的，{self.target_name}，人脸数据已更新。")
                else:
                    await self._speak(f"太好了，{self.target_name}，我记住你了！")
                await self._return_to_waken_and_track()
                return

            if attempt < self._max_retries:
                await self._speak("还没认出来，我们重新录入一次。")
                await asyncio.sleep(3)
            else:
                await self._speak("多次验证未通过，返回唤醒模式。")

        await self._return_to_waken_state()

    async def _capture_user_images(self) -> bool:
        try:
            user_dir = Path(self._storage.abspath()) / self.target_name
            user_dir.mkdir(parents=True, exist_ok=True)

            steps = [
                ("请正面看着我。", "front.jpg"),
                ("请把头稍微转向左边。", "left_profile.jpg"),
                ("请把头稍微转向右边。", "right_profile.jpg"),
            ]

            for prompt, image_name in steps:
                await self._speak(prompt)
                await asyncio.sleep(self._pose_wait_seconds)

                frame = await self._wait_for_face()
                if frame is None:
                    await self._speak("没有检测到人脸，请确保面部在我的视野中。")
                    await asyncio.sleep(3)
                    frame = await self._wait_for_face()
                    if frame is None:
                        return False

                image_path = user_dir / image_name
                cv2.imwrite(str(image_path), frame)
                self.logger.info("Saved image: %s", image_path)

            return True
        except Exception:
            self.logger.exception("Failed to capture user images")
            return False

    async def _wait_for_face(self):
        for _ in range(self._face_detect_attempts):
            frame = self._camera_worker.get_latest_frame()
            if frame.raw_image is not None and len(frame.face_positons) > 0:
                return frame.raw_image
            await asyncio.sleep(0.5)
        return None

    async def _train_face(self) -> bool:
        try:
            from moss_in_reachy_mini.scripts.train_face import from_storage
            from_storage(self._face_recognizer, self._storage)
            self.logger.info("Face training completed successfully")
            return True
        except Exception:
            self.logger.exception("Face training failed")
            return False

    async def _verify_recognition(self) -> bool:
        for _ in range(self._verify_attempts):
            await asyncio.sleep(1)
            frame = self._camera_worker.get_latest_frame()
            if frame.raw_image is not None:
                positions = self._face_recognizer.get_face_positions(frame.raw_image)
                for position in positions:
                    if position.name == self.target_name:
                        return True
        return False

    async def _speak(self, text: str):
        if self._cancelled:
            return
        self.logger.info("Enrolling TTS: %s", text)
        if self._speak_fn is not None:
            try:
                await asyncio.wait_for(self._speak_fn(text), timeout=10.0)
            except asyncio.TimeoutError:
                self.logger.warning("Enrolling TTS timed out: %s", text)
            except Exception:
                self.logger.warning("Enrolling TTS failed: %s", text)

    async def _return_to_waken_state(self):
        if self._cancelled:
            return
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            await runtime.execute_command("switch_state", kwargs={"name": "waken"})

    async def _return_to_waken_and_track(self):
        if self._cancelled:
            return
        runtime = ChannelCtx.runtime()
        if runtime is not None:
            await runtime.execute_command("switch_state", kwargs={"name": "waken"})
        if self._start_tracking:
            await self._start_tracking(name=self.target_name)
