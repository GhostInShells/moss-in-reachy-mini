import asyncio
import logging
import time

from PIL import Image, ImageDraw, ImageFont
from ghoshell_moss import Message, Base64Image, Text, PyChannel
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.core.concepts.command import CommandTaskResult

from reachy_node.vision.models import Perception, Position
from reachy_node.vision.perceiver import Perceiver


# Common font candidates. CJK fonts come first.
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


# Green box for known people, yellow box for strangers.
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
    """Draw bboxes + display_labels on the perception image and return a new PIL Image."""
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
    """Expose camera status and presence separately from on-demand images."""

    MAX_FRAME_AGE_SECONDS = 3.0
    APPEARANCE = "You are a Reachy Mini: a small white robot with a movable head, two dark eyes and two antennae."

    def __init__(
        self,
        perceiver: Perceiver,
        appearance_img: Image.Image,
        logger: LoggerItf = None,
    ):
        self.perceiver = perceiver
        self.appearance_img = appearance_img
        self.logger = logger or logging.getLogger("Vision")

    def _annotated_base64_image(self, perception: Perception) -> Base64Image:
        img = annotate_perception(perception).resize((512, 512))
        return Base64Image.from_pil_image(img)

    def _latest_fresh_frame(self) -> tuple[Perception, float] | None:
        perception = self.perceiver.get_latest()
        if perception is None or perception.image is None:
            return None
        age = time.monotonic() - perception.timestamp
        if 0 <= age <= self.MAX_FRAME_AGE_SECONDS:
            return perception, age
        return None

    async def look(self, about: str = '', fps: int = 1, n: int = 1):
        """Actively fetch the latest camera frame. Use when the current environment needs to be confirmed; does not return the self-appearance image."""
        fps = max(1, min(fps, 3))
        n = max(1, min(n, 3))
        while fps * n > 3:
            if fps > 1:
                fps -= 1
            else:
                n -= 1
        frames: list[Text | Base64Image] = []
        seen_versions: set[int] = set()
        for i in range(n):
            if i:
                await asyncio.sleep(1 / fps)
            latest = self._latest_fresh_frame()
            if latest is None:
                continue
            perception, age = latest
            if perception.version not in seen_versions:
                seen_versions.add(perception.version)
                frames.extend([
                    Text(text=f"摄像头画面（取图时距读取约 {age:.2f} 秒）："),
                    self._annotated_base64_image(perception),
                ])
        if frames:
            content = about + ' 本次look成功,你只需要说你看到的视觉就可以了,不需要再次调用look'
        else:
            content = about + ' 本次look失败：No vision available（没有可用的近期摄像头画面）。'
        return CommandTaskResult(
            observe=True,
            messages=[Message.new(name="__look__").with_content(
                Text(text=content),
                *frames
            )]
        )

    async def show_appearance(self):
        """View the robot's static appearance reference image on demand; this is not a camera frame."""
        msg = Message.new(name="__reachy_mini_appearance__").with_content(
            Text(text=f"{self.APPEARANCE} This is a static reference image, not a live camera frame."),
            Base64Image.from_pil_image(self.appearance_img),
        )
        return CommandTaskResult(observe=True, messages=[msg])

    def named_notices(self) -> dict[str, str]:
        # Return the full current state, including for a new observer. MOSS owns the diff.
        latest = self._latest_fresh_frame()
        if latest is None:
            return {"camera": "No vision available (no recent camera frame)."}

        perception, _ = latest
        present_names = sorted({
            pos.strong_identity_name for pos in perception.positions
            if pos.is_strong_identity and pos.strong_identity_name
        })
        stranger_count = sum(1 for pos in perception.positions if not pos.is_strong_identity)

        parts = []
        if present_names:
            parts.append("已识别的在场者：" + "、".join(present_names) + "。")
        if stranger_count:
            parts.append(f"未识别的人数：{stranger_count}。")
        return {
            "camera": "Recent camera frame available.",
            "presence": " ".join(parts) or "当前未检测到人。",
        }

    def as_channel(self):
        chan = PyChannel(
            name="vision",
            description="Reachy Mini camera and static self-appearance reference",
            blocking=True,
        )
        chan.build.instruction(
            f"{self.APPEARANCE} Presence notices are detection summaries, not images. "
            "Request a fresh camera image to verify the current environment; "
            "use the static self-reference only for questions about your appearance."
        )
        chan.build.named_notices(self.named_notices)
        chan.build.command()(self.look)
        chan.build.command()(self.show_appearance)
        return chan
