from __future__ import annotations

from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType


class VisionInferSettings(ConfigType):
    """vision_infer HTTP server 配置。"""

    @classmethod
    def conf_name(cls) -> str:
        return "vision_infer"

    port: int = Field(description="HTTP server port", default=19876)
    host: str = Field(description="HTTP server host", default="127.0.0.1")
    face_backend: str = Field(description="人脸 backend: yolo_mobileface / insightface", default="yolo_mobileface")
    gesture_backend: str = Field(description="手势 backend: yolo / mediapipe", default="yolo")
    model_format: str = Field(description="模型格式: onnx(Mac/开发机) / bin(地瓜BPU)", default="onnx")
