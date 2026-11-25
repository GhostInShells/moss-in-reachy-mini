"""Anonymous face boxes from the pinned Reachy SDK's YuNet detector.

Reuses camera frames and the SDK's model cache. The SDK downloads its pinned
model on first use if absent. This adapter never opens a camera, recognizes an
identity, enables daemon tracking, or writes motor targets.
"""
from __future__ import annotations

import cv2


class LocalFaceDetector:
    def __init__(self, detector=None) -> None:
        if detector is None:
            from reachy_mini.vision.face_detector import FaceDetector
            detector = FaceDetector()
        self._detector = detector
        self._sequence = 0

    def detect(self, frame) -> dict:
        height, width = frame.shape[:2]
        scale = min(1.0, 640.0 / max(width, height))
        resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        faces = []
        for face in self._detector.detect(resized):
            x, y, w, h = face.bbox
            self._sequence += 1
            faces.append({
                'face_id': f'local_face_{self._sequence}',
                'bbox': [float(x / scale), float(y / scale),
                         float((x + w) / scale), float((y + h) / scale)],
            })
        return {'faces': faces, 'gesture': []}
