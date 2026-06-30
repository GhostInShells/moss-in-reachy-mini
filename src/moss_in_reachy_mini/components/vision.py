import asyncio
import logging
import re
from typing import List

from PIL import Image, ImageDraw, ImageFont
from ghoshell_moss import Message, Base64Image, Text, PyChannel
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.core.concepts.command import CommandTaskResult

from framework.identity import IdentityService
from framework.vision.models import Perception, Position
from framework.vision.perceiver import Perceiver


# 陌生人占位标签（FaceTracker 给未识别人脸的 display_label）。模型有时会把画面上下文里看到的
# 这类标签误当成姓名传进 remember——录入必须用用户真实姓名，拦掉占位名。
_PLACEHOLDER_NAME_RE = re.compile(r"^(visitor|track)(_\d+)?$|^unknown$", re.IGNORECASE)


# 已知人绿框、陌生人黄框。名字直接画在框上，让多模态大模型看到"哪张脸是谁"。
_COLOR_KNOWN = (0, 255, 0)
_COLOR_STRANGER = (255, 200, 0)

# 常见字体候选。CJK 字体排在最前——display_label 可能是中文名（如「王世奇」），
# Arial/DejaVu 没有中文字形会渲染成豆腐块（口口口）。CJK 字体同时覆盖拉丁字符，
# 故优先；都找不到时回退 Arial/DejaVu，最后 PIL 默认字体。
_FONT_CANDIDATES = (
    # macOS CJK
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    # Linux CJK（板子 / 开发机，需装 fonts-noto-cjk 或 fonts-wqy-*）
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    # 拉丁兜底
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


def _draw_position(
    draw: ImageDraw.ImageDraw,
    pos: Position,
    font: ImageFont.ImageFont,
    line_w: int,
) -> None:
    x1, y1, x2, y2 = [float(v) for v in pos.bbox]
    label = pos.display_label or pos.name or pos.track_id or "?"
    color = _COLOR_KNOWN if pos.is_strong_identity else _COLOR_STRANGER
    draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)
    # 标签放框上方；放不下则放框内顶部
    try:
        tw, th = font.getbbox(label)[2:]
    except Exception:
        tw, th = (len(label) * 7, 12)
    ty = y1 - th - 2 if y1 - th - 2 >= 0 else y1 + 2
    # 文字底色条，保证可读
    draw.rectangle([x1, ty, x1 + tw + 4, ty + th + 2], fill=color)
    draw.text((x1 + 2, ty), label, fill=(0, 0, 0), font=font)


def annotate_perception(perception: Perception) -> Image.Image:
    """在感知图上画 bbox + display_label（已知绿框/陌生人黄框），返回新 PIL Image。

    标注依赖 visual-track-foundation 的稳定 track_id：display_label 变化或强身份
    识别成功时同一张脸的框位置稳定。``.copy()`` 避免在 perception 的共享 numpy
    缓冲上原地绘制（多消费者并发标注会互相污染）。
    """
    img = Image.fromarray(perception.image).copy()
    draw = ImageDraw.Draw(img)
    font = _get_font(max(16, img.width // 28))
    line_w = max(2, img.width // 220)
    for pos in perception.positions:
        _draw_position(draw, pos, font, line_w)
    return img


class Vision:

    def __init__(
        self,
        perceiver: Perceiver,
        identity: IdentityService,
        appearance_img: Image.Image,
        logger: LoggerItf = None,
    ):
        self.perceiver = perceiver
        self.identity = identity
        self.appearance_img = appearance_img
        self.logger = logger or logging.getLogger("Vision")

    def _annotated_base64_image(self, perception: Perception) -> Base64Image:
        img = annotate_perception(perception).resize((512, 512))
        return Base64Image.from_pil_image(img)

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

    async def remember(self, name: str):
        """对话中记住眼前这个人。当用户说'记住我叫XX'、'他是XX'、'记住他/她'时调用。

        抓取画面里那张脸现成的特征向量，毫秒级落盘成持久身份，
        下次进画面即被强识别。无需引导式多帧拍照流程。

        硬限制：画面里只能有一个我还不认识的人。已认识的人不算（他们已有身份，
        不构成歧义）；但出现两张以上陌生面孔时无法判定指代哪一位，直接拒绝，
        避免把名字错绑到旁人身上。

        :param name: 这个人的真实姓名
        """
        if not name or not name.strip():
            raise ValueError("记住一个人需要真实姓名")
        if _PLACEHOLDER_NAME_RE.match(name.strip()):
            raise ValueError(
                f"'{name}' 是画面里的陌生人占位标签，不是用户的真实姓名。"
                "请先开口问用户「怎么称呼你」，拿到真实姓名后再调用 remember。"
            )
        perception = self.perceiver.get_latest()
        if perception is None or not perception.positions:
            raise ValueError("画面里现在没有人，无法记住")
        # 只对陌生人录入：已识别的人已经有身份，不构成指代歧义。歧义只来自多张
        # 陌生面孔——此时无法判定用户指哪一位，错绑名字会污染整个认知层，宁可拒绝。
        strangers = [p for p in perception.positions if not p.is_strong_identity]
        if not strangers:
            raise ValueError("画面里的人我都已经认识了，没有需要记住的新面孔")
        if len(strangers) > 1:
            raise ValueError(
                f"画面里有 {len(strangers)} 个我还不认识的人，没法确定你说的是哪一位。"
                "请让这个人单独正对镜头，其他陌生人先离开画面，再让我记住。"
            )
        pos = strangers[0]
        if pos.embedding is None:
            raise ValueError("没拿到这张脸的特征，请正对镜头再试")
        track_id = pos.track_id or "track_unknown"
        pid = self.identity.enroll_from_track(track_id, name.strip(), pos.embedding)
        self.logger.info("remember: enrolled %s as person_id=%s", name, pid)
        return f"好的，记住了 {name}"

    async def note(self, name: str, fact: str):
        """记录关于某个已认识的人的认知。当对话里聊到某个已记住的人的信息(职业、喜好、聊过的事、背景)时调用，把这条认知记到他名下，下次见面 Lynn 还记得。

        :param name: 已认识(已录入人脸)的人的名字
        :param fact: 要记住的一条认知，自然语言一句话
        """
        pid = self.identity.find_by_name(name)
        if pid is None:
            raise ValueError(f"'{name}'还不在认识的人里，先用 remember 记住这个人，再记关于他的事")
        if not fact or not fact.strip():
            raise ValueError("要记的认知不能为空")
        self.identity.remember_fact(pid, fact.strip())
        return f"好的，记住了关于 {name} 的事"

    async def relate(self, name: str, other_name: str, relation: str):
        """记录两个已认识的人之间的关系(单向：name 是 other_name 的 relation)。当用户说「X 是 Y 的同事/朋友/老师」时调用。

        :param name: 关系主语，已认识的人
        :param other_name: 关系宾语，也必须是已认识(已录入)的人
        :param relation: 关系描述，如 同事/朋友/老师/丈夫
        """
        pid = self.identity.find_by_name(name)
        if pid is None:
            raise ValueError(f"'{name}'还不在认识的人里")
        other = self.identity.find_by_name(other_name)
        if other is None:
            raise ValueError(f"'{other_name}'还不在认识的人里，关系两边都得是已记住的人")
        if not relation or not relation.strip():
            raise ValueError("关系描述不能为空")
        self.identity.add_relation(pid, other, relation.strip())
        return f"好的，记下了 {name} 是 {other_name} 的{relation}"

    async def unenroll(self, name: str):
        """
        用途：删除人脸数据库中的一个用户(软删，可恢复)。
        场景：仅用户主动要求删除.
        :param name: 录入的人名
        """
        pid = self.identity.find_by_name(name)
        if pid is None:
            raise ValueError(f"User {name} is not known")

        self.identity.set_enabled(pid, False)
        return f"Successfully unenrolled {name}"

    async def rename(self, old_name: str, new_name: str):
        """修改已注册用户的称呼。当用户说'叫我XX'、'别叫我XX叫我YY'、'我想改个名字'时调用此指令。

        :param old_name: 用户当前在人脸库中的名字（必须是已注册的名字）
        :param new_name: 用户想要的新称呼
        """
        pid = self.identity.find_by_name(old_name)
        if pid is None:
            raise ValueError(f"'{old_name}'不在人脸库中，无法改名")
        self.identity.rename(pid, new_name)
        return f"已将 {old_name} 改名为 {new_name}"

    async def context_messages(self):
        msg = Message.new(name="__reachy_mini_vision__").with_content(
            Text(text="This image shows your appearance"),
            Base64Image.from_pil_image(self.appearance_img),
        )
        present_person_ids: List[str] = []
        perception = self.perceiver.get_latest()
        if perception is not None and perception.image is not None:
            known_names = [
                pos.display_label or pos.name
                for pos in perception.positions
                if pos.is_strong_identity and (pos.display_label or pos.name)
            ]
            present_person_ids = [
                pos.person_id for pos in perception.positions if pos.person_id
            ]
            stranger_labels = [
                pos.display_label or pos.track_id or "visitor"
                for pos in perception.positions
                if not pos.is_strong_identity
            ]
            parts = ["This image is what you see."]
            if known_names:
                parts.append(
                    f"图中绿框标注的已识别用户: {', '.join(known_names)}，请用他们的名字称呼。"
                    "(若听觉转写出的名字与此处同音不同字，以此处视觉锁定的名字为准。)"
                )
            if stranger_labels:
                parts.append(
                    f"图中黄框标注的是未识别的陌生人: {', '.join(stranger_labels)}，不要猜姓名。"
                )
            text = " ".join(parts)
            msg.with_content(
                Text(text=text)
            ).with_content(
                self._annotated_base64_image(perception)
            )
        else:
            msg.with_content(
                Text(text="No vision available")
            )

        known_user_names = [name for _pid, name in self.identity.list_enabled()]
        face_known_user_msg = Message.new(name="__reachy_mini_face_known_user__").with_content(
            Text(text=f"These are face known users: {', '.join(known_user_names)}"),
        )

        messages = [msg, face_known_user_msg]
        # 在场已识别身份的认知注入（name + profile body）
        messages.extend(
            Message.new(name="__reachy_mini_person_profile__").with_content(Text(text=t))
            for t in self.identity.context_messages(present_person_ids)
        )
        return messages

    def as_channel(self):
        chan = PyChannel(name="vision", description="use camera to look", blocking=True)
        chan.build.command()(self.look)
        chan.build.context_messages(self.context_messages)
        chan.build.command()(self.remember)
        chan.build.command()(self.note)
        chan.build.command()(self.relate)
        chan.build.command()(self.rename)
        chan.build.command()(self.unenroll)
        return chan
