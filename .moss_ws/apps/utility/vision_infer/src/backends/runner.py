"""推理引擎抽象:同一套前后处理,底层按模型文件扩展名换引擎。

- ``.onnx`` → onnxruntime(Mac/开发机、CPU/CoreML)
- ``.bin``  → 地瓜 BPU(``hobot_dnn.pyeasy_dnn``,开发板)

backend(检测/识别/手势)只管 letterbox、解析、NMS、对齐这些与格式无关的前后处理,
通过 ``run(blob) -> list[ndarray]`` 拿前向结果,不关心底下用哪个引擎。唯一按格式分叉的
地方就是 ``make_runner``(按扩展名挑实现);用 ``.onnx`` 还是 ``.bin`` 由
``MOSS_VISION_MODEL_FORMAT`` 决定(见 ``model_store.resolve_format``)。
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Tuple

from numpy.typing import NDArray


class BaseRunner(ABC):
    """推理引擎抽象基类。

    实现(``OnnxRunner`` / ``BpuRunner``)继承本类,对外提供与格式无关的
    ``run(blob) -> list[ndarray]`` 前向接口,并暴露 ``input_shape``。
    """

    input_shape: Tuple[int, ...]

    @abstractmethod
    def run(self, blob: NDArray) -> List[NDArray]:
        ...

    @abstractmethod
    def close(self) -> None:
        ...


class OnnxRunner(BaseRunner):
    """onnxruntime 推理。"""

    def __init__(self, path: str, *, providers: List[str], logger: logging.Logger):
        import onnxruntime as ort

        self._session = ort.InferenceSession(path, providers=providers)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self.input_shape = tuple(inp.shape)
        logger.info("ONNX model loaded: %s", path)

    def run(self, blob: NDArray) -> List[NDArray]:
        return self._session.run(None, {self._input_name: blob})

    def close(self) -> None:
        self._session = None


class BpuRunner(BaseRunner):
    """地瓜 BPU 推理(``hobot_dnn.pyeasy_dnn``)。仅开发板可用。

    注:输入张量的 layout/dtype 取决于该 ``.bin`` 用 ``hb_mapper`` 编译时的
    ``input_type_rt``(featuremap=float NCHW / nv12=uint8 ...),需按实际编译配置在板上核对。
    """

    def __init__(self, path: str, *, logger: logging.Logger):
        from hobot_dnn import pyeasy_dnn as dnn

        self._models = dnn.load(path)
        self._model = self._models[0]
        self.input_shape = tuple(self._model.inputs[0].properties.shape)
        logger.info("BPU model loaded: %s", path)

    def run(self, blob: NDArray) -> List[NDArray]:
        return [out.buffer for out in self._model.forward(blob)]

    def close(self) -> None:
        self._models = None


def make_runner(path: str, *, providers: List[str], logger: logging.Logger) -> BaseRunner:
    """按扩展名挑推理引擎。这是整套链路里唯一一处按模型格式分叉的代码。"""
    if path.endswith(".bin"):
        return BpuRunner(path, logger=logger)
    return OnnxRunner(path, providers=providers, logger=logger)
