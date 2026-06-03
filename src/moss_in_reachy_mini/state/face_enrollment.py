import asyncio
import logging
from typing import Optional

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.blueprint.states_channel import StatefulChannelRuntime
from ghoshell_moss.core.concepts.channel import ChannelCtx

from moss_in_reachy_mini.face_enrollment.service import FaceEnrollmentService
from moss_in_reachy_mini.state.abcd import BaseReachyState

_POSES = [
    ("front", "正面", "请正面看着我。"),
    ("left", "左侧", "请把头稍微转向左边。"),
    ("right", "右侧", "请把头稍微转向右边。"),
]


class FaceEnrollmentState(BaseReachyState):
    NAME = "face_enrollment"
    DESCRIPTION = "人脸录入状态：自动引导用户完成人脸录入，完成后返回唤醒状态。通过 start_face_enrollment 命令进入。"

    def __init__(self, service: FaceEnrollmentService, logger: LoggerItf = None):
        self._service = service
        self.logger = logger or logging.getLogger("FaceEnrollmentState")
        self._target_name: Optional[str] = None
        self._registration_task: Optional[asyncio.Task] = None
        self._cancelled = False
        self._tts = None
        self._player = None

    @property
    def is_running(self) -> bool:
        return self._registration_task is not None and not self._registration_task.done()

    @property
    def current_name(self) -> str:
        return self._target_name or ""

    def set_name(self, name: str) -> None:
        self._target_name = name

    async def on_startup(self):
        self._cancelled = False
        self._tts, self._player = await self._init_tts()
        self._registration_task = asyncio.create_task(self._run_with_error_handling())

    async def on_close(self):
        self._cancelled = True
        if self._registration_task and not self._registration_task.done():
            self._registration_task.cancel()
            try:
                await self._registration_task
            except asyncio.CancelledError:
                pass
        self._registration_task = None
        self._target_name = None
        await self._close_tts()

    async def on_idle(self):
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            pass

    # -- TTS lifecycle --------------------------------------------------------

    async def _init_tts(self):
        try:
            from ghoshell_moss.contracts.speech import TTS, StreamAudioPlayer
            from ghoshell_moss.core.blueprint.channel_builder import CommandUtil
            tts = CommandUtil.get_contract(TTS)
            player = CommandUtil.get_contract(StreamAudioPlayer)
            if tts:
                await tts.start()
            if player:
                await player.start()
            return tts, player
        except Exception:
            self.logger.exception("FaceEnrollmentState: failed to init TTS")
            return None, None

    async def _close_tts(self):
        if self._tts:
            try:
                await self._tts.close()
            except Exception:
                pass
            self._tts = None
        if self._player:
            try:
                await self._player.close()
            except Exception:
                pass
            self._player = None

    # -- enrollment flow ------------------------------------------------------

    async def _run_with_error_handling(self):
        try:
            await self._do_enrollment()
        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("face enrollment error for %s", self._target_name)
            await self._speak("录入过程出现异常，返回唤醒模式。")
            await self._switch_to_waken()

    async def _do_enrollment(self):
        name = self._target_name
        if not name:
            self.logger.warning("FaceEnrollmentState: target_name is empty")
            await self._speak("未获取到用户名称，返回唤醒模式。")
            await self._switch_to_waken()
            return

        await self._speak(f"好的，开始为{name}录入人脸。")
        await asyncio.sleep(2)

        for pose, label, prompt in _POSES:
            await self._speak(prompt)
            await asyncio.sleep(3)

            success = False
            for _ in range(5):
                ok = await self._service.capture_frame(name, pose)
                if ok:
                    success = True
                    break
                await asyncio.sleep(1.0)

            if not success:
                await self._speak(f"{label}采集失败，请重新尝试。")
                await self._switch_to_waken()
                return

        await self._speak("照片拍好了，正在学习你的样子。")
        if not self._service.train(name):
            await self._speak("学习失败，请重新尝试。")
            await self._switch_to_waken()
            return

        await self._speak("学习完成，让我看看能不能认出你。请面向我。")
        await asyncio.sleep(3)

        verified = await self._service.verify(name)
        if verified:
            await self._speak(f"太好了，{name}，我记住你了！")
        else:
            await self._speak(f"{name}的人脸已录入，但验证未通过，可以稍后重新尝试。")

        await self._switch_to_waken()

    # -- helpers --------------------------------------------------------------

    async def _speak(self, text: str):
        if self._cancelled:
            return
        if not self._tts or not self._player:
            self.logger.info("TTS unavailable, skipping speech: %s", text)
            return
        try:
            from ghoshell_moss.contracts.speech import AudioFormat
            batch = self._tts.new_batch()
            batch.feed(text)
            batch.commit()
            await batch.start()
            async for item in batch.items():
                self._player.add(
                    item["audio"],
                    audio_type=AudioFormat(item["audio_format"]),
                    rate=item["sample_rate"],
                    channels=item["channels"],
                )
            await self._player.wait_play_done()
            await batch.close()
        except Exception:
            self.logger.exception("TTS failed: %s", text)

    async def _switch_to_waken(self):
        if self._cancelled:
            return
        runtime = ChannelCtx.runtime()
        if isinstance(runtime, StatefulChannelRuntime):
            await runtime.switch_state("waken")
