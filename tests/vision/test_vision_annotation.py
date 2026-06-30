"""Vision 画框标注单测——验证大模型拿到的图上确实画了 bbox+名字。

依赖 visual-track-foundation 的 Position.track_id/display_label/is_strong_identity。
"""

import numpy as np
from PIL import Image

from framework.vision.models import Perception, Position
from moss_in_reachy_mini.components.vision import Vision, _load_font, annotate_perception


class _FakePerceiver:
    def __init__(self, perception):
        self._p = perception
        self.recognizer = None

    def get_latest(self):
        return self._p


class _FakeIdentity:
    def list_enabled(self):
        return []

    def context_messages(self, present_person_ids):
        return []


def _vision(perception):
    return Vision(
        perceiver=_FakePerceiver(perception),
        identity=_FakeIdentity(),
        appearance_img=Image.new("RGB", (8, 8)),
    )


def _perception(positions):
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    return Perception(image=img, positions=positions, timestamp=0.0, version=0)


def _pos(name, bbox, *, known):
    return Position(
        bbox=np.array(bbox, dtype=np.float32),
        center=np.array([0.0, 0.0], dtype=np.float32),
        display_label=name,
        strong_identity_name=name if known else None,
        is_strong_identity=known,
    )


def test_annotate_draws_known_and_stranger_boxes():
    p = _perception([
        _pos("Alice", [50, 50, 120, 150], known=True),
        _pos("visitor_3", [200, 60, 260, 160], known=False),
    ])
    raw = Image.fromarray(p.image)
    annotated = annotate_perception(p)
    assert annotated.size == raw.size
    # 画了框/字 → 像素与原图不同
    assert not np.array_equal(np.asarray(raw), np.asarray(annotated))


def test_annotate_empty_positions_no_crash():
    p = _perception([])
    annotated = annotate_perception(p)
    assert annotated.size == (320, 240)


def test_annotated_base64_image_smoke():
    p = _perception([_pos("Bob", [40, 40, 100, 120], known=True)])
    vis = _vision(p)
    b64 = vis._annotated_base64_image(p)
    assert b64 is not None


def test_load_font_returns_font():
    font = _load_font(20)
    assert font is not None


def test_label_falls_back_to_track_id_when_no_display_label():
    # 无 display_label 时用 track_id 作标签，不崩
    pos = Position(
        bbox=np.array([10, 10, 80, 80], dtype=np.float32),
        center=np.array([0.0, 0.0], dtype=np.float32),
        track_id="track_7",
        display_label=None,
        is_strong_identity=False,
    )
    p = _perception([pos])
    annotated = annotate_perception(p)  # 不应抛异常
    raw = Image.fromarray(p.image)
    assert not np.array_equal(np.asarray(raw), np.asarray(annotated))