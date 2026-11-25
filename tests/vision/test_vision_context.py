import time
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from ghoshell_moss import Base64Image, Text
from ghoshell_moss.core.ctml.v1_0.prompts import ChannelMetaPrompter
from PIL import Image

from reachy_node.components.vision import Vision
from reachy_node.vision import perceiver as perceiver_module
from reachy_node.vision.models import Perception, Position


class FakePerceiver:
    latest = None

    def get_latest(self):
        return self.latest


@pytest.fixture
def vision():
    return Vision(FakePerceiver(), Image.new("RGB", (8, 8), "red"))


def frame(*, age=0.0, version=0, color=0, positions=()):
    return Perception(
        image=np.full((16, 16, 3), color, dtype=np.uint8),
        positions=list(positions),
        timestamp=time.monotonic() - age,
        version=version,
    )


def images(messages):
    return [
        image
        for message in messages
        for content in message.contents
        if (image := Base64Image.from_content(content)) is not None
    ]


def text(messages):
    return "\n".join(
        item.text
        for message in messages
        for content in message.contents
        if (item := Text.from_content(content)) is not None
    )


def test_vision_channel_exposes_both_image_commands(vision):
    commands = vision.as_channel().build.own_commands()
    assert "look" in commands
    assert "show_appearance" in commands


def test_camera_keeps_publishing_while_inference_is_blocked(monkeypatch):
    entered, release, advanced = threading.Event(), threading.Event(), threading.Event()
    reads = 0
    target_reads = 0

    def read_frame():
        nonlocal reads
        reads += 1
        if target_reads and reads >= target_reads:
            advanced.set()
        return np.full((16, 16, 3), reads % 255, dtype=np.uint8)

    perceiver = perceiver_module.Perceiver(
        SimpleNamespace(get_frame=read_frame, close=lambda: None),
    )

    def detect(*args):
        entered.set()
        release.wait(timeout=5)
        return {}

    monkeypatch.setattr(perceiver, "_call_vision_infer", detect)
    perceiver.start()
    try:
        assert entered.wait(timeout=2)
        before = perceiver.get_latest()
        # Arm only after taking the baseline, even if the test thread was delayed.
        target_reads = reads + 3
        assert advanced.wait(timeout=2)
        latest = perceiver.get_latest()
        assert latest.version > before.version
        assert latest.timestamp > before.timestamp
        assert time.monotonic() - latest.timestamp < 1
    finally:
        release.set()
        perceiver.stop()


async def refresh(runtime):
    await runtime.refresh_metas()
    return runtime.metas()[""]


def prompter(meta):
    return ChannelMetaPrompter("body.vision", meta)


def person(name):
    return Position(bbox=np.zeros(4), center=np.zeros(2), strong_identity_name=name)


def stranger(face_id):
    return Position(bbox=np.zeros(4), center=np.zeros(2), face_id=face_id)


@pytest.mark.asyncio
async def test_refresh_projects_only_changed_notices_and_never_encodes_images(vision, monkeypatch):
    def unexpected_encode(*args, **kwargs):
        pytest.fail("Refresh must not encode images")

    monkeypatch.setattr(Base64Image, "from_pil_image", unexpected_encode)
    async with vision.as_channel().materialize(None) as runtime:
        unavailable = await refresh(runtime)
        assert "No vision available" in prompter(unavailable).full_facade()
        assert "presence" not in unavailable.named_notices
        assert not prompter(unavailable).diff_facade(await refresh(runtime))

        a, b = person("Test A"), person("Test B")
        vision.perceiver.latest = frame(positions=[b, a, stranger("visitor_1")])
        present = await refresh(runtime)
        delta = prompter(unavailable).diff_facade(present)
        assert "<camera>Recent camera frame available." in delta
        assert "<presence>" in delta and "Test A、Test B" in delta

        for version in range(1, 11):
            vision.perceiver.latest = frame(
                version=version, age=version / 10, positions=[a, b, stranger(f"visitor_{version + 1}")],
            )
            updated = await refresh(runtime)
            assert not prompter(present).diff_facade(updated)
            assert len(prompter(updated).dynamic_context_messages()) == 0
            present = updated

        vision.perceiver.latest = frame(version=11)
        empty = await refresh(runtime)
        delta = prompter(present).diff_facade(empty)
        assert "<presence>当前未检测到人。</presence>" in delta
        assert "<camera>" not in delta

        vision.perceiver.latest = frame(age=vision.MAX_FRAME_AGE_SECONDS + 1, positions=[a])
        expired = await refresh(runtime)
        delta = prompter(empty).diff_facade(expired)
        assert "No vision available" in delta
        assert "<presence removed/>" in delta
        assert not prompter(expired).diff_facade(await refresh(runtime))
        for meta in (unavailable, empty, expired):
            assert len(prompter(meta).dynamic_context_messages()) == 0

        vision.perceiver.latest = frame(version=12)
        recovered = await refresh(runtime)
        delta = prompter(expired).diff_facade(recovered)
        assert "<camera>Recent camera frame available." in delta
        assert "<presence>当前未检测到人。</presence>" in delta


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", ["missing", "no image", "expired"])
async def test_no_camera_notice_and_look_return_text_only(vision, unavailable):
    if unavailable == "no image":
        vision.perceiver.latest = frame()
        vision.perceiver.latest.image = None
    elif unavailable == "expired":
        vision.perceiver.latest = frame(age=vision.MAX_FRAME_AGE_SECONDS + 1)
    look = await vision.look()
    assert look.observe
    assert "No vision available" in vision.named_notices()["camera"]
    assert "presence" not in vision.named_notices()
    assert "No vision available" in text(look.messages)
    assert len(images(look.messages)) == 0


@pytest.mark.asyncio
async def test_look_uses_latest_camera_frame_with_age(vision):
    vision.perceiver.latest = frame(version=1, color=21)
    vision.named_notices()
    vision.perceiver.latest = frame(version=2, color=177, age=0.125)
    look = await vision.look("camera check")
    assert look.observe
    assert "camera check" in text(look.messages)
    assert "取图时距读取约" in text(look.messages)
    result = images(look.messages)
    assert len(result) == 1
    assert result[0].to_pil_image().getpixel((0, 0)) == (177, 177, 177)


@pytest.mark.asyncio
async def test_look_burst_does_not_repeat_the_same_snapshot(vision, monkeypatch):
    async def next_capture(_):
        pass

    monkeypatch.setattr("reachy_node.components.vision.asyncio.sleep", next_capture)
    vision.perceiver.latest = frame()
    look = await vision.look(n=3)
    assert len(images(look.messages)) == 1


@pytest.mark.asyncio
async def test_appearance_is_available_after_consumer_context_is_reset(vision):
    async with vision.as_channel().materialize(None) as runtime:
        first_meta = await refresh(runtime)
        first_appearance = await runtime.execute_command("show_appearance")
        assert len(images(first_appearance.messages)) == 1
        assert not prompter(first_meta).diff_facade(await refresh(runtime))

        # A consumer without a previous frame gets a full facade from the same node.
        new_meta = await refresh(runtime)
        facade = prompter(new_meta).full_facade()
        assert "look" in facade and "show_appearance" in facade
        assert "a small white robot" in facade
        assert "No vision available" in facade
        assert len(prompter(new_meta).dynamic_context_messages()) == 0
        appearance = await runtime.execute_command("show_appearance")
        assert "static reference image, not a live camera frame" in text(appearance.messages)
        result = images(appearance.messages)
        assert len(result) == 1
        assert result[0].to_pil_image().getpixel((0, 0)) == (255, 0, 0)

        vision.perceiver.latest = frame(color=123)
        look = await runtime.execute_command("look")
        result = images(look.messages)
        assert len(result) == 1
        assert result[0].to_pil_image().getpixel((0, 0)) == (123, 123, 123)
