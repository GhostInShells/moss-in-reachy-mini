"""视觉 backend 包。按 face / gesture 两类分子包组织。

- ``backends.face``:人脸检测+识别 backend(InsightFace / YOLOv5-face+MobileFaceNet)
  与工厂 ``create_face_backend``。
- ``backends.gesture``:手势 backend(YOLO / MediaPipe)与工厂 ``create_gesture_backend``。
"""
