"""LayoutSnapshot 摘要投影单测。

核心关注:图片/视频在 current-state 中必须暴露 locator 身份,
而非裸长度——ghost 靠这个知道台上到底是哪几张图/哪几个视频。
"""

from pathlib import Path

from PIL import Image

from viewkit.events import RESOURCE_BASE, ImageLocator, VideoLocator, url_to_locator
from viewkit.helpers.layout_snapshot import LayoutSnapshot


def _img(locator: str, size=(4, 4)) -> Image.Image:
    img = Image.new("RGB", size)
    img.info["locator"] = locator
    return img


class FakeState:
    texts: list[str] = []
    images: list[Image.Image] = []
    image_urls: list[ImageLocator] = []
    videos: list[VideoLocator] = []
    background_video: VideoLocator = ""


def _snapshot(tmp_path: Path, **field_values) -> dict:
    snap = LayoutSnapshot("fake", FakeState, tmp_path)
    state = FakeState()
    for k, v in field_values.items():
        setattr(state, k, v)
    snap.refresh_from(state)
    return snap.get()


def test_url_to_locator_roundtrip():
    assert url_to_locator(f"{RESOURCE_BASE}/local-video/workspace-assets/xgo.mp4") == \
        "local-video://workspace-assets/xgo.mp4"
    assert url_to_locator(f"{RESOURCE_BASE}/pil-image/default/photos/sunset") == \
        "pil-image://default/photos/sunset"


def test_url_to_locator_passthrough_non_resource():
    assert url_to_locator("https://example.com/a.mp4") == "https://example.com/a.mp4"
    assert url_to_locator("普通文本") == "普通文本"


def test_image_list_shows_locators(tmp_path):
    data = _snapshot(
        tmp_path,
        images=[
            _img("pil-image://workspace-assets/a"),
            _img("pil-image://workspace-assets/b"),
        ],
    )
    assert data["images"] == (
        "[0] <Image locator=pil-image://workspace-assets/a/>\n"
        "[1] <Image locator=pil-image://workspace-assets/b/>"
    )


def test_image_locator_list_shows_image_tags(tmp_path):
    # home 布局 images 已改存资源 URL(list[ImageLocator]),
    # 快照按 pil-image scheme 出 <Image locator=.../>
    data = _snapshot(
        tmp_path,
        image_urls=[
            ImageLocator(f"{RESOURCE_BASE}/pil-image/workspace-assets/a"),
            ImageLocator(f"{RESOURCE_BASE}/pil-image/workspace-assets/b"),
        ],
    )
    assert data["image_urls"] == (
        "[0] <Image locator=pil-image://workspace-assets/a/>\n"
        "[1] <Image locator=pil-image://workspace-assets/b/>"
    )


def test_video_list_shows_locators_not_length(tmp_path):
    # 命令侧存的是转换后的 URL,快照层反解回 locator
    data = _snapshot(
        tmp_path,
        videos=[VideoLocator(f"{RESOURCE_BASE}/local-video/workspace-assets/xgo.mp4")],
    )
    assert data["videos"] == "[0] <Video locator=local-video://workspace-assets/xgo.mp4/>"


def test_single_video_field_shows_locator(tmp_path):
    data = _snapshot(
        tmp_path,
        background_video=f"{RESOURCE_BASE}/local-webm/host/loop.webm",
    )
    assert data["background_video"] == "<Video locator=local-webm://host/loop.webm/>"


def test_empty_video_field_stays_empty(tmp_path):
    data = _snapshot(tmp_path, background_video="")
    assert data["background_video"] == ""


def test_str_list_indexed_format(tmp_path):
    data = _snapshot(tmp_path, texts=["hello", "world"])
    assert data["texts"] == "[0] hello\n[1] world"


def test_str_list_empty(tmp_path):
    data = _snapshot(tmp_path, texts=[])
    assert data["texts"] == "(empty)"


def test_str_list_single(tmp_path):
    data = _snapshot(tmp_path, texts=["hello"])
    assert data["texts"] == "[0] hello"
