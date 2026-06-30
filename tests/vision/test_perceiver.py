import time
import numpy as np

from framework.identity import IdentityService, PersonRegistry, ProfileStore
from framework.vision.face_backend import FaceDetectionResult
from framework.vision.frame_source import FrameSource
from framework.vision.models import Position, VisualTrack, get_position_by_track_id
from framework.vision.null import NullFaceRecognizer
from framework.vision.perceiver import Perceiver
from framework.vision.presence_detector import PresenceEvent

from tests.identity.conftest import MemStorage
from tests.vision.mock_backends import MockFaceBackend, MockGestureBackend


class _DummyFrameSource(FrameSource):
    def __init__(self):
        self._frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.close_called = False

    def get_frame(self):
        return self._frame.copy()

    def close(self):
        self.close_called = True


def _make_identity() -> IdentityService:
    storage = MemStorage()
    return IdentityService(ProfileStore(storage), [NullFaceRecognizer()], PersonRegistry(storage))


def _make_perceiver(face_backend=None, gesture_backend=None, recognizer=None):
    source = _DummyFrameSource()
    if recognizer is None:
        recognizer = NullFaceRecognizer()
    return Perceiver(
        source=source,
        recognizer=recognizer,
        identity=_make_identity(),
        face_backend=face_backend or MockFaceBackend(),
        gesture_backend=gesture_backend or MockGestureBackend(),
        fps=30.0,
    )


def test_perceiver_init_with_mocks():
    p = _make_perceiver()
    assert p is not None
    assert p.get_latest() is None


def test_start_calls_gesture_prepare_async():
    gesture = MockGestureBackend()
    p = _make_perceiver(gesture_backend=gesture)
    p.start()
    time.sleep(0.05)
    assert gesture.prepare_async_called is True
    p.stop()


def test_stop_calls_gesture_close_and_source_close():
    p = _make_perceiver()
    p.start()
    time.sleep(0.05)
    p.stop()
    assert p._gesture_backend.close_called is True


def test_extract_embedding_delegates_to_face_backend():
    face = MockFaceBackend()
    p = _make_perceiver(face_backend=face)
    img = np.zeros((112, 112, 3), dtype=np.uint8)
    result = p.extract_embedding(img)
    assert result is not None
    assert len(result) == 512
    assert len(face.extract_calls) == 1


def test_loop_produces_perception_with_correct_positions():
    det = FaceDetectionResult(
        bbox=np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32),
        center_norm=np.array([0.1, 0.2], dtype=np.float32),
        embedding=np.random.randn(512).astype(np.float32),
        confidence=0.9,
    )
    face = MockFaceBackend(detections=[det])
    p = _make_perceiver(face_backend=face)
    p.start()
    time.sleep(0.2)
    perception = p.get_latest()
    p.stop()
    assert perception is not None
    assert len(perception.positions) == 1
    pos = perception.positions[0]
    np.testing.assert_array_equal(pos.center, np.array([0.1, 0.2], dtype=np.float32))
    np.testing.assert_array_equal(pos.bbox, np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32))
    assert pos.confidence == 0.9
    # visual-track-foundation: 每个人脸带稳定 track_id 与分离的显示/强身份字段
    assert pos.track_id is not None
    assert pos.track_id.startswith("track_")
    assert pos.display_label is not None
    # name/is_recognized 兼容属性仍可用
    assert pos.name == pos.display_label


def test_get_position_by_track_id_hit_and_miss():
    positions = [
        Position(bbox=np.array([0, 0, 10, 10], dtype=np.float32),
                 center=np.array([0.0, 0.0], dtype=np.float32),
                 track_id="track_0", display_label="visitor_0"),
        Position(bbox=np.array([20, 20, 30, 30], dtype=np.float32),
                 center=np.array([0.5, 0.5], dtype=np.float32),
                 track_id="track_1", display_label="Alice",
                 strong_identity_name="Alice", is_strong_identity=True),
    ]
    assert get_position_by_track_id(positions, "track_1").display_label == "Alice"
    assert get_position_by_track_id(positions, "track_0") is positions[0]
    assert get_position_by_track_id(positions, "track_9") is None
    assert get_position_by_track_id(positions, "") is None
    # 兼容属性：强身份 Position 的 name/is_recognized 正确派生
    assert positions[1].name == "Alice"
    assert positions[1].is_recognized is True
    assert positions[0].is_recognized is False


def test_get_tracks_returns_visualtrack_embedding_position():
    """Perceiver.get_tracks() 组装 VisualTrack：内嵌本帧 Position + 生命周期状态。"""
    det = FaceDetectionResult(
        bbox=np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32),
        center_norm=np.array([0.4, 0.5], dtype=np.float32),
        embedding=np.random.randn(512).astype(np.float32),
        confidence=0.8,
    )
    p = _make_perceiver(face_backend=MockFaceBackend(detections=[det]))
    p.start()
    time.sleep(0.2)
    tracks = p.get_tracks()
    track_events = p.drain_track_events()
    p.stop()

    assert len(tracks) == 1
    t = tracks[0]
    assert isinstance(t, VisualTrack)
    assert t.track_id.startswith("track_")
    assert t.state == "visible"
    # 内嵌 Position 而非铺平字段
    assert isinstance(t.position, Position)
    assert t.position.track_id == t.track_id
    np.testing.assert_array_equal(t.position.center, np.array([0.4, 0.5], dtype=np.float32))
    assert t.first_seen_at <= t.last_seen_at
    # 新 track 至少产出一个 track_started 事实事件
    assert any(e.type == "track_started" and e.track_id == t.track_id for e in track_events)


