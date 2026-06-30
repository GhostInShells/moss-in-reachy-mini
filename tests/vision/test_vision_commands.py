"""note / relate / remember 命令的守卫与委派行为(不加载模型,纯内存假身份)。"""

import numpy as np
import pytest
from PIL import Image

from framework.vision.models import Perception, Position
from moss_in_reachy_mini.components.vision import Vision


class _FakeIdentity:
    def __init__(self, known: dict[str, str]):
        self._known = known  # name -> person_id
        self.facts: list[tuple[str, str]] = []
        self.relations: list[tuple[str, str, str]] = []
        self.enrolled: list[tuple[str, str]] = []  # (track_id, name)

    def find_by_name(self, name):
        return self._known.get(name)

    def remember_fact(self, pid, fact):
        self.facts.append((pid, fact))

    def add_relation(self, pid, other, relation):
        self.relations.append((pid, other, relation))
        return True

    def enroll_from_track(self, track_id, name, embedding):
        self.enrolled.append((track_id, name))
        return f"{name}_pid"


class _FakePerceiver:
    def __init__(self, perception):
        self._perception = perception

    def get_latest(self):
        return self._perception


def _pos(track_id: str, *, strong: bool, has_emb: bool = True) -> Position:
    return Position(
        bbox=np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32),
        center=np.array([5.0, 5.0], dtype=np.float32),
        embedding=np.ones(512, dtype=np.float32) if has_emb else None,
        track_id=track_id,
        is_strong_identity=strong,
    )


def _perception(positions: list[Position]) -> Perception:
    return Perception(
        image=np.zeros((8, 8, 3), dtype=np.uint8),
        positions=positions,
        timestamp=0.0,
        version=1,
    )


def _vision(identity):
    return Vision(perceiver=None, identity=identity, appearance_img=Image.new("RGB", (8, 8)))


def _vision_with_frame(identity, positions):
    v = _vision(identity)
    v.perceiver = _FakePerceiver(_perception(positions))
    return v



@pytest.mark.asyncio
async def test_note_appends_fact_for_known_person():
    ident = _FakeIdentity({"陈老师": "chen_a3f8"})
    await _vision(ident).note("陈老师", "做机器人教育")
    assert ident.facts == [("chen_a3f8", "做机器人教育")]


@pytest.mark.asyncio
async def test_note_unknown_person_raises():
    ident = _FakeIdentity({})
    with pytest.raises(ValueError):
        await _vision(ident).note("路人", "随便说的")
    assert ident.facts == []


@pytest.mark.asyncio
async def test_note_blank_fact_raises():
    ident = _FakeIdentity({"陈老师": "chen_a3f8"})
    with pytest.raises(ValueError):
        await _vision(ident).note("陈老师", "   ")


@pytest.mark.asyncio
async def test_relate_records_one_way_relation():
    ident = _FakeIdentity({"陈老师": "chen_a3f8", "王总": "wang_b2c1"})
    await _vision(ident).relate("陈老师", "王总", "同事")
    assert ident.relations == [("chen_a3f8", "wang_b2c1", "同事")]


@pytest.mark.asyncio
async def test_relate_requires_both_known():
    ident = _FakeIdentity({"陈老师": "chen_a3f8"})
    with pytest.raises(ValueError):
        await _vision(ident).relate("陈老师", "王总", "同事")
    assert ident.relations == []


@pytest.mark.asyncio
async def test_remember_single_stranger_enrolls():
    ident = _FakeIdentity({})
    v = _vision_with_frame(ident, [_pos("track_1", strong=False)])
    await v.remember("张三")
    assert ident.enrolled == [("track_1", "张三")]


@pytest.mark.asyncio
async def test_remember_single_stranger_among_known_enrolls_the_stranger():
    # 已识别的人不构成歧义：混在已认识的人里，唯一陌生人照样能录入，
    # 且录的是那个陌生人的 track，而不是别人。
    ident = _FakeIdentity({})
    v = _vision_with_frame(
        ident,
        [_pos("track_known", strong=True), _pos("track_new", strong=False)],
    )
    await v.remember("张三")
    assert ident.enrolled == [("track_new", "张三")]


@pytest.mark.asyncio
async def test_remember_multiple_strangers_raises():
    ident = _FakeIdentity({})
    v = _vision_with_frame(
        ident,
        [_pos("track_1", strong=False), _pos("track_2", strong=False)],
    )
    with pytest.raises(ValueError):
        await v.remember("张三")
    assert ident.enrolled == []


@pytest.mark.asyncio
async def test_remember_all_known_raises():
    ident = _FakeIdentity({})
    v = _vision_with_frame(
        ident,
        [_pos("track_1", strong=True), _pos("track_2", strong=True)],
    )
    with pytest.raises(ValueError):
        await v.remember("张三")
    assert ident.enrolled == []


@pytest.mark.asyncio
async def test_remember_empty_frame_raises():
    ident = _FakeIdentity({})
    v = _vision_with_frame(ident, [])
    with pytest.raises(ValueError):
        await v.remember("张三")
    assert ident.enrolled == []
