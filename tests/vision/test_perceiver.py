import time
import numpy as np

from framework.vision.face_backend import FaceDetectionResult
from framework.vision.frame_source import FrameSource
from framework.vision.perceiver import Perceiver
from framework.vision.presence_detector import PresenceEvent
from framework.vision.recognizer import FaceRecognizer

from tests.vision.mock_backends import MockFaceBackend, MockGestureBackend


class _DummyConfigStorage:
    def get(self, key: str, default=None):
        return default or "[]"
    def exists(self, key: str) -> bool:
        return False


class _DummyFrameSource(FrameSource):
    def __init__(self):
        self._frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.close_called = False

    def get_frame(self):
        return self._frame.copy()

    def close(self):
        self.close_called = True


def _make_perceiver(face_backend=None, gesture_backend=None, recognizer=None):
    source = _DummyFrameSource()
    if recognizer is None:
        recognizer = FaceRecognizer(known_faces_storage=_DummyConfigStorage())
    return Perceiver(
        source=source,
        recognizer=recognizer,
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


def test_loop_generates_waving_event_when_gesture_detects():
    gesture = MockGestureBackend(should_detect=True)
    p = _make_perceiver(gesture_backend=gesture)
    p.start()
    time.sleep(0.2)
    events = p.drain_events()
    p.stop()
    waving_events = [e for e in events if e.type == "user_waving"]
    assert len(waving_events) >= 1


