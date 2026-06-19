import asyncio
import logging
from pathlib import Path
from typing import List

from PIL import Image
from ghoshell_moss import Message, Base64Image, Text, PyChannel
from ghoshell_moss.contracts import Storage, LoggerItf
from ghoshell_moss.core.concepts.command import CommandTaskResult

from framework.vision.perceiver import Perceiver


class Vision:

    def __init__(
        self,
        perceiver: Perceiver,
        storage: Storage,
        appearance_img: Image.Image,
        logger: LoggerItf = None,
    ):
        self.perceiver = perceiver
        self.face_recognizer = perceiver.recognizer
        self.vision_storage = storage
        self.appearance_img = appearance_img
        self.logger = logger or logging.getLogger("Vision")

    async def look(self, about: str = '', fps: int = 1, n: int = 1):
        """
        主动获取机器人摄像头的视觉信息。

        支持连续拍摄多帧图片(建议fps*n不要超过3)，并将图片交给Agent处理

        :param about: 本次 look 操作的原因或备注信息，默认为空字符串
        :param fps: 每秒采集的帧数，默认为 1, 最大为 3
        :param n: 采集的总帧数，默认为 1, 最大为 3
        """
        fps = min(fps, 3)
        n = min(n, 3)

        while fps * n > 3:
            if fps > 1:
                fps -= 1
            else:
                n -= 1

        interval = 1 / fps
        total_frames = n

        frames: List[Base64Image] = []
        for i in range(total_frames):
            perception = self.perceiver.get_latest()
            if perception is not None and perception.image is not None:
                frames.append(perception.to_base64_image())
            if total_frames == 1:
                break
            await asyncio.sleep(interval)

        if frames:
            content = about + ' 本次look成功,你只需要说你看到的视觉就可以了,不需要再次调用look'
        else:
            content = about + ' 本次look失败,没有获取到视觉信息'

        return CommandTaskResult(
            observe=True,
            messages=[Message.new(name="__look__").with_content(
                Text(text=content),
                *frames
            )]
        )

    async def unenroll(self, name: str):
        """
        用途：删除人脸数据库中的一个用户。
        场景：仅用户主动要求删除.
        :param name: 录入的人名
        """
        if not name.isascii():
            raise ValueError("Enrollment name must be Pinyin name or English name")

        if name not in self.face_recognizer.get_names():
            raise ValueError(f"User {name} is not known")

        self.face_recognizer.remove(name, save=True)
        return f"Successfully unenrolled {name}"

    async def rename(self, old_name: str, new_name: str):
        """修改已注册用户的称呼。当用户说'叫我XX'、'别叫我XX叫我YY'、'我想改个名字'时调用此指令。

        :param old_name: 用户当前在人脸库中的名字（必须是已注册的名字）
        :param new_name: 用户想要的新称呼
        """
        recognizer = self.face_recognizer
        if not recognizer.rename(old_name, new_name):
            raise ValueError(f"'{old_name}'不在人脸库中，无法改名")

        try:
            storage: Storage = self.vision_storage.sub_storage("faces")
            old_dir = Path(storage.abspath()) / old_name
            new_dir = Path(storage.abspath()) / new_name
            if old_dir.exists():
                old_dir.rename(new_dir)
        except Exception as e:
            self.logger.warning(f"Failed to rename face image folder: {e}")

    async def context_messages(self):
        msg = Message.new(name="__reachy_mini_vision__").with_content(
            Text(text="This image shows your appearance"),
            Base64Image.from_pil_image(self.appearance_img),
        )
        perception = self.perceiver.get_latest()
        if perception is not None and perception.image is not None:
            recognized_names = [
                pos.name for pos in perception.positions
                if pos.is_recognized and pos.name
            ]
            if recognized_names:
                text = (
                    f"This image is what you see. "
                    f"已识别的用户（图中已标注绿框和名字）: {', '.join(recognized_names)}。"
                    f"请用他们的名字来称呼他们。"
                )
            else:
                text = "This image is what you see"
            msg.with_content(
                Text(text=text)
            ).with_content(
                perception.to_base64_image()
            )
        else:
            msg.with_content(
                Text(text="No vision available")
            )

        face_known_user_msg = Message.new(name="__reachy_mini_face_known_user__").with_content(
            Text(text=f"These are face known users: {', '.join(self.face_recognizer.get_names())}"),
        )

        return [msg, face_known_user_msg]

    def as_channel(self):
        chan = PyChannel(name="vision", description="use camera to look", blocking=True)
        chan.build.command()(self.look)
        chan.build.context_messages(self.context_messages)
        chan.build.command()(self.rename)
        chan.build.command()(self.unenroll)
        return chan
