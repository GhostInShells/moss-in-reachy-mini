import asyncio
import logging
import re
from typing import List

from PIL import Image, ImageDraw, ImageFont
from ghoshell_moss import Message, Base64Image, Text, PyChannel
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.core.concepts.command import CommandTaskResult

from vision.models import Perception, Position
from vision.perceiver import Perceiver
from vision.person_binder_client import PersonBinderClient


# 常见字体候选。CJK 字体排在最前。
_FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "Arial Bold.ttf",
    "Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
)


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}


def _get_font(size: int) -> ImageFont.ImageFont:
    font = _FONT_CACHE.get(size)
    if font is None:
        font = _load_font(size)
        _FONT_CACHE[size] = font
    return font


# 已知人绿框、陌生人黄框
_COLOR_KNOWN = (0, 255, 0)
_COLOR_STRANGER = (255, 200, 0)
_COLOR_HAND = (0, 180, 255)


def _draw_position(
    draw: ImageDraw.ImageDraw,
    pos: Position,
    font: ImageFont.ImageFont,
    line_w: int,
) -> None:
    x1, y1, x2, y2 = [float(v) for v in pos.bbox]
    label = pos.display_label or pos.face_id or "?"
    color = _COLOR_KNOWN if pos.is_strong_identity else _COLOR_STRANGER
    draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
    try:
        tw, th = font.getbbox(label)[2:]
    except Exception:
        tw, th = (len(label) * 7, 12)
    ty = y1 - th - 2 if y1 - th - 2 >= 0 else y1 + 2
    draw.rectangle([x1, ty, x1 + tw + 4, ty + th + 2], fill=color)
    draw.text((x1 + 2, ty), label, fill=(0, 0, 0), font=font)


def _draw_hand(
    draw: ImageDraw.ImageDraw,
    hand,
    font: ImageFont.ImageFont,
    line_w: int,
) -> None:
    x1, y1, x2, y2 = [float(v) for v in hand.bbox]
    label = f"{hand.name} {hand.score:.2f}"
    draw.rectangle([x1, y1, x2, y2], outline=_COLOR_HAND, width=line_w)
    try:
        tw, th = font.getbbox(label)[2:]
    except Exception:
        tw, th = (len(label) * 7, 12)
    ty = y1 - th - 2 if y1 - th - 2 >= 0 else y1 + 2
    draw.rectangle([x1, ty, x1 + tw + 4, ty + th + 2], fill=_COLOR_HAND)
    draw.text((x1 + 2, ty), label, fill=(0, 0, 0), font=font)


def annotate_perception(perception: Perception, *, draw_hands: bool = False) -> Image.Image:
    """在感知图上画 bbox + display_label，返回新 PIL Image。"""
    img = Image.fromarray(perception.image).copy()
    draw = ImageDraw.Draw(img)
    font = _get_font(max(16, img.width // 28))
    line_w = max(2, img.width // 220)
    for pos in perception.positions:
        _draw_position(draw, pos, font, line_w)
    if draw_hands:
        for hand in perception.hands:
            _draw_hand(draw, hand, font, line_w)
    return img


class Vision:
    """视觉组件：look 拍照 + context_messages 注入在场信息。"""

    def __init__(
        self,
        perceiver: Perceiver,
        binder: PersonBinderClient,
        appearance_img: Image.Image,
        logger: LoggerItf = None,
    ):
        self.perceiver = perceiver
        self.binder = binder
        self.appearance_img = appearance_img
        self.logger = logger or logging.getLogger("Vision")

    def _annotated_base64_image(self, perception: Perception) -> Base64Image:
        img = annotate_perception(perception).resize((512, 512))
        return Base64Image.from_pil_image(img)

    async def look(self, about: str = '', fps: int = 1, n: int = 1):
        """主动获取机器人摄像头的视觉信息。"""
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
                frames.append(self._annotated_base64_image(perception))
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

    async def context_messages(self):
        msg = Message.new(name="__reachy_mini_vision__").with_content(
            Text(text="This image shows your appearance"),
            Base64Image.from_pil_image(self.appearance_img),
        )
        perception = self.perceiver.get_latest()
        if perception is None or perception.image is None:
            msg.with_content(Text(text="No vision available"))
            return [msg]

        present_names = [
            pos.strong_identity_name
            for pos in perception.positions
            if pos.is_strong_identity and pos.strong_identity_name
        ]
        stranger_count = sum(1 for pos in perception.positions if not pos.is_strong_identity)

        parts = ["This is what you see now."]
        if present_names:
            parts.append(
                "已识别的人(绿框=在场，用名字称呼):"
                + "、".join(present_names)
                + "。"
            )
        if stranger_count:
            # 列出陌生人的 face_id，供 LLM 调用 identity:bind_face 使用
            stranger_ids = [
                pos.person_id or pos.face_id or "?"
                for pos in perception.positions
                if not pos.is_strong_identity
            ]
            parts.append(
                f"另有 {stranger_count} 位未识别的人(黄框)。"
                f"如需录入，使用 identity:bind_face face_id=..., name=..."
                f"当前陌生人标识: {', '.join(stranger_ids)}"
            )
        if not present_names and not stranger_count:
            parts.append("画面里现在没有人。")

        msg.with_content(Text(text=" ".join(parts))).with_content(
            self._annotated_base64_image(perception)
        )
        return [msg]

    def as_channel(self):
        chan = PyChannel(name="vision", description="use camera to look", blocking=True)
        chan.build.command()(self.look)
        chan.build.context_messages(self.context_messages)
        return chan
