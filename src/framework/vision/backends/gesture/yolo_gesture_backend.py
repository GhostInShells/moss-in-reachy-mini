"""HaGRIDv2 YOLOv10n 手势检测 backend。

为 deploy-dev-board 设计:前后处理与模型格式无关,推理引擎经 ``runner.make_runner``
按扩展名切换——``.onnx`` 走 onnxruntime(Mac/CPU),``.bin`` 走地瓜 BPU(开发板)。
用哪种由 ``MOSS_VISION_MODEL_FORMAT`` 决定,backend 本身不变。模型权重不进 git,
缺失时由 ``framework.vision.backends.model_store`` 从对象存储按需自动下载。

模型来自 HaGRIDv2(34 类),这里把其中与 MediaPipe 手型对得上的几类映射到对外统一的
手型名(``open_palm`` / ``thumb_up`` / ...),使本 backend 与 ``MediaPipeGestureBackend``
对 perceiver/waken 表现一致、可互换。其余类(``ok`` / ``call`` / ``no_gesture`` 等)返回 None。

输出张量约定:YOLOv10 NMS-free,``[1, 300, 6]``,每行 ``[x1, y1, x2, y2, score, cls]``,
按 score 降序。我们只关心类别(手型名),不需要框坐标,故不做反 letterbox。

模型文件缺失/离线时优雅降级:``detect`` 恒返回 None,整条视觉链路按既有降级逻辑继续运行。
"""

import logging
import threading
import time

import cv2
import numpy as np
from numpy.typing import NDArray

from framework.vision.backends.model_store import ensure_model
from framework.vision.backends.runner import make_runner
from framework.vision.gesture_backend import GestureBackend

# 本模型(YOLOv10n_gestures)导出时的类别顺序(34 类,见 model.names)。
_HAGRID_CLASSES: list[str] = [
    "grabbing", "grip", "holy", "point", "call", "three3", "timeout", "xsign",
    "hand_heart", "hand_heart2", "little_finger", "middle_finger", "take_picture",
    "dislike", "fist", "four", "like", "mute", "ok", "one", "palm", "peace",
    "peace_inverted", "rock", "stop", "stop_inverted", "three", "three2",
    "two_up", "two_up_inverted", "three_gun", "thumb_index", "thumb_index2",
    "no_gesture",
]

# HaGRID 类名 → 对外统一手型名(与 MediaPipeGestureBackend 同一词表)。
# 未列出的类不触发(返回 None)。rock(🤘)近似映射到 iloveyou(🤟),仅拇指有别。
_HAGRID_TO_GESTURE: dict[str, str] = {
    "palm": "open_palm",
    "stop": "open_palm",
    "stop_inverted": "open_palm",
    "like": "thumb_up",
    "dislike": "thumb_down",
    "peace": "victory",
    "peace_inverted": "victory",
    "one": "pointing_up",
    "fist": "closed_fist",
    "rock": "iloveyou",
}


class YoloGestureBackend(GestureBackend):
    """HaGRIDv2 YOLOv10n 手势 backend(继承 GestureBackend 基类)。

    每帧返回手型名(小写)或 None。防抖与 MediaPipeGestureBackend 一致:同一手型连续
    ``confirm_frames`` 帧确认后才触发一次,且每手型 ``cooldown_s`` 冷却。
    """

    def __init__(
        self,
        *,
        model_dir: str,
        model: str = "yolov10n_gestures",
        input_size: int = 640,
        conf_thresh: float = 0.5,
        confirm_frames: int = 3,
        cooldown_s: float = 3.0,
        providers: list[str] | None = None,
        logger: logging.Logger | None = None,
    ):
        self._logger = logger or logging.getLogger("YoloGestureBackend")
        self._model_dir = model_dir
        self._model = model
        self._input_size = input_size
        self._conf_thresh = conf_thresh
        self._confirm_frames = confirm_frames
        self._cooldown_s = cooldown_s
        self._providers = providers or ["CoreMLExecutionProvider", "CPUExecutionProvider"]

        self._runner = None  # lazy
        self._loaded = False

        # debounce state
        self._pending: str | None = None
        self._pending_count: int = 0
        self._cooldown_until: dict[str, float] = {}

    # ------------------------------------------------------------------
    # model loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = ensure_model(self._model_dir, self._model, self._logger)
        if path is None:
            self._logger.warning(
                "YOLOv10 gesture model %r not available — gesture detection disabled "
                "(graceful degrade).",
                self._model,
            )
            return
        self._runner = make_runner(path, providers=self._providers, logger=self._logger)

    @property
    def is_ready(self) -> bool:
        return self._runner is not None

    def prepare_async(self) -> None:
        if self._loaded:
            return
        t = threading.Thread(target=self._ensure_loaded, daemon=True)
        t.start()

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------

    def _letterbox(self, img: NDArray[np.uint8]) -> NDArray[np.float32]:
        """等比缩放 + padding 到 input_size,BGR->RGB, HWC->CHW, /255。"""
        h, w = img.shape[:2]
        s = self._input_size
        r = min(s / h, s / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        pad_x = (s - nw) // 2
        pad_y = (s - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.transpose(blob, (2, 0, 1))[None, ...]

    def _top_gesture(self, output: NDArray[np.float32]) -> str | None:
        """从 [N, 6] 输出里取得分最高、且映射到已知手型的那一类。"""
        dets = output
        while dets.ndim > 2:
            dets = dets[0]
        if dets.shape[0] == 0:
            return None
        # YOLOv10 输出已按 score 降序;遍历直到命中第一个已映射且过阈值的手型。
        for row in dets:
            score = float(row[4])
            if score < self._conf_thresh:
                break
            cls_idx = int(round(float(row[5])))
            if 0 <= cls_idx < len(_HAGRID_CLASSES):
                name = _HAGRID_TO_GESTURE.get(_HAGRID_CLASSES[cls_idx])
                if name is not None:
                    return name
        return None

    def detect(self, frame_bgr: NDArray[np.uint8]) -> str | None:
        if self._runner is None:
            return None
        try:
            return self._detect(frame_bgr)
        except Exception:
            self._logger.exception("YoloGestureBackend crash in detect")
            return None

    def _detect(self, frame_bgr: NDArray[np.uint8]) -> str | None:
        blob = self._letterbox(frame_bgr)
        outputs = self._runner.run(blob)
        gesture = self._top_gesture(np.asarray(outputs[0]))

        if gesture is None:
            self._pending = None
            self._pending_count = 0
            return None

        if gesture == self._pending:
            self._pending_count += 1
        else:
            self._pending = gesture
            self._pending_count = 1

        if self._pending_count < self._confirm_frames:
            return None

        now = time.monotonic()
        if now < self._cooldown_until.get(gesture, 0.0):
            return None

        self._cooldown_until[gesture] = now + self._cooldown_s
        self._logger.info("YoloGestureBackend gesture: %s", gesture)
        return gesture

    def close(self) -> None:
        if self._runner is not None:
            self._runner.close()
        self._runner = None
        self._loaded = False
