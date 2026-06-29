"""YOLOv5-face(检测) + MobileFaceNet(识别)两级人脸 backend。

为 deploy-dev-board 设计:前后处理(letterbox/解析/NMS/5点对齐/归一化)与模型格式无关,
推理引擎经 ``runner.make_runner`` 按扩展名切换——``.onnx`` 走 onnxruntime(Mac/CPU),
``.bin`` 走地瓜 BPU(开发板)。用哪种由 ``MOSS_VISION_MODEL_FORMAT`` 决定,backend 本身不变。

与 ``InsightFaceBackend`` 同继承 ``FaceBackend`` 基类,可在 ``channel.py``
通过 ``MOSS_FACE_BACKEND`` 环境变量切换。

模型文件缺失时优雅降级:``detect_faces`` 返回 ``[]``、``extract_embedding`` 返回
``None``,整条视觉链路按既有降级逻辑继续运行(不抛异常)。
"""

import logging
from typing import List, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

from framework.vision.backends.model_store import ensure_model
from framework.vision.backends.runner import make_runner
from framework.vision.face_backend import FaceBackend, FaceDetectionResult

# ArcFace 标准 112x112 对齐模板(5 关键点:左眼、右眼、鼻尖、左嘴角、右嘴角)
_ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _umeyama_similarity(src: NDArray[np.float32], dst: NDArray[np.float32]) -> NDArray[np.float32]:
    """估计 src->dst 的相似变换(旋转+各向同性缩放+平移),返回 2x3 仿射矩阵。

    纯 numpy 实现的 Umeyama 算法,避免引入 skimage 依赖。
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n, dim = src.shape

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    cov = dst_demean.T @ src_demean / n
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(cov) < 0:
        d[dim - 1] = -1

    U, S, Vt = np.linalg.svd(cov)
    rank = np.linalg.matrix_rank(cov)
    R = np.eye(dim, dtype=np.float64)
    if rank == 0:
        R = np.eye(dim, dtype=np.float64)
    elif rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            R = U @ Vt
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            R = U @ np.diag(d) @ Vt
            d[dim - 1] = s
    else:
        R = U @ np.diag(d) @ Vt

    var_src = src_demean.var(axis=0).sum()
    scale = 1.0 if var_src == 0 else (S * d).sum() / var_src

    T = np.eye(dim + 1, dtype=np.float64)
    T[:dim, :dim] = scale * R
    T[:dim, dim] = dst_mean - scale * R @ src_mean
    return T[:dim, :].astype(np.float32)


def _align_face(
    img: NDArray[np.uint8],
    landmarks: NDArray[np.float32],
    size: int = 112,
) -> NDArray[np.uint8]:
    """用 5 关键点把人脸相似变换到 size x size 的 ArcFace 对齐图。"""
    dst = _ARCFACE_TEMPLATE.copy()
    if size != 112:
        dst = dst * (size / 112.0)
    M = _umeyama_similarity(landmarks.astype(np.float32), dst)
    return cv2.warpAffine(img, M, (size, size), borderValue=0.0)


class _YoloFaceDetector:
    """YOLOv5-face ONNX 检测器。输出 bbox + 5 关键点。

    解析层独立成 ``_parse``,便于按实际导出的模型 head 适配(BPU `.bin` 同理)。
    """

    def __init__(
        self,
        model_dir: str,
        stem: str,
        *,
        input_size: int = 640,
        conf_thresh: float = 0.5,
        iou_thresh: float = 0.45,
        providers: List[str],
        logger: logging.Logger,
    ):
        self._model_dir = model_dir
        self._stem = stem
        self._input_size = input_size
        self._conf_thresh = conf_thresh
        self._iou_thresh = iou_thresh
        self._providers = providers
        self._logger = logger
        self._runner = None

    @property
    def ready(self) -> bool:
        return self._runner is not None

    def load(self) -> None:
        if self._runner is not None:
            return
        path = ensure_model(self._model_dir, self._stem, self._logger)
        if path is None:
            self._logger.warning(
                "YOLOv5-face model %r not available — detection disabled (graceful degrade)",
                self._stem,
            )
            return
        self._runner = make_runner(path, providers=self._providers, logger=self._logger)

    def close(self) -> None:
        if self._runner is not None:
            self._runner.close()
        self._runner = None

    def _letterbox(self, img: NDArray[np.uint8]) -> Tuple[NDArray[np.float32], float, float, float]:
        """等比缩放 + padding 到 input_size。返回 (blob, ratio, pad_x, pad_y)。"""
        h, w = img.shape[:2]
        s = self._input_size
        r = min(s / h, s / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        pad_x = (s - nw) // 2
        pad_y = (s - nh) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        # BGR->RGB, HWC->CHW, /255
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        return blob, r, float(pad_x), float(pad_y)

    def _parse(self, output: NDArray[np.float32]) -> Tuple[NDArray, NDArray, NDArray]:
        """解析 YOLOv5-face 原始输出。

        约定每行为 [cx, cy, w, h, obj, x1,y1,...,x5,y5, cls](共 16 列),
        坐标在 input_size 空间。返回 (boxes_xyxy, landmarks(N,5,2), scores),均未还原原图。
        """
        pred = output
        while pred.ndim > 2:
            pred = pred[0]
        if pred.shape[0] in (16,) and pred.shape[1] != 16:
            pred = pred.T  # 兼容 [16, N] 排布

        obj = pred[:, 4]
        cls = pred[:, 15] if pred.shape[1] >= 16 else np.ones_like(obj)
        scores = obj * cls
        keep = scores >= self._conf_thresh
        pred = pred[keep]
        scores = scores[keep]
        if pred.shape[0] == 0:
            return np.empty((0, 4)), np.empty((0, 5, 2)), np.empty((0,))

        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        lmk = pred[:, 5:15].reshape(-1, 5, 2)
        return boxes, lmk, scores

    def _nms(self, boxes: NDArray, scores: NDArray) -> List[int]:
        if boxes.shape[0] == 0:
            return []
        idxs = cv2.dnn.NMSBoxes(
            bboxes=[[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes],
            scores=[float(s) for s in scores],
            score_threshold=self._conf_thresh,
            nms_threshold=self._iou_thresh,
        )
        if len(idxs) == 0:
            return []
        return np.array(idxs).flatten().tolist()

    def detect(self, frame_bgr: NDArray[np.uint8]) -> List[Tuple[NDArray[np.float32], NDArray[np.float32], float]]:
        """返回 [(bbox_xyxy, landmarks(5,2), score), ...],坐标已还原到原图。"""
        if self._runner is None:
            return []
        blob, r, pad_x, pad_y = self._letterbox(frame_bgr)
        outputs = self._runner.run(blob)
        boxes, lmk, scores = self._parse(np.asarray(outputs[0]))
        if boxes.shape[0] == 0:
            return []

        # 还原到原图坐标
        boxes = boxes.copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / r
        lmk = lmk.copy()
        lmk[:, :, 0] = (lmk[:, :, 0] - pad_x) / r
        lmk[:, :, 1] = (lmk[:, :, 1] - pad_y) / r

        keep = self._nms(boxes, scores)
        h, w = frame_bgr.shape[:2]
        results = []
        for i in keep:
            box = boxes[i]
            box[[0, 2]] = np.clip(box[[0, 2]], 0, w - 1)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, h - 1)
            results.append((box.astype(np.float32), lmk[i].astype(np.float32), float(scores[i])))
        return results


class _MobileFaceEmbedder:
    """MobileFaceNet ONNX 识别器。112x112 对齐脸 -> L2 归一化 embedding。"""

    def __init__(self, model_dir: str, stem: str, *, providers: List[str], logger: logging.Logger):
        self._model_dir = model_dir
        self._stem = stem
        self._providers = providers
        self._logger = logger
        self._runner = None
        self._input_size = 112

    @property
    def ready(self) -> bool:
        return self._runner is not None

    def load(self) -> None:
        if self._runner is not None:
            return
        path = ensure_model(self._model_dir, self._stem, self._logger)
        if path is None:
            self._logger.warning(
                "MobileFaceNet model %r not available — embedding disabled (graceful degrade)",
                self._stem,
            )
            return
        self._runner = make_runner(path, providers=self._providers, logger=self._logger)
        # 输入 shape 形如 [1,3,112,112];取最后一维作对齐尺寸(动态轴时回退 112)
        try:
            sz = self._runner.input_shape[-1]
            if isinstance(sz, int) and sz > 0:
                self._input_size = sz
        except Exception:
            pass

    def close(self) -> None:
        if self._runner is not None:
            self._runner.close()
        self._runner = None

    @property
    def align_size(self) -> int:
        return self._input_size

    def embed(self, aligned_rgb: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        """aligned_rgb: 已对齐的 RGB 人脸(align_size x align_size)。"""
        if self._runner is None:
            return None
        blob = aligned_rgb.astype(np.float32)
        blob = (blob - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        out = self._runner.run(blob)[0]
        vec = np.asarray(out).reshape(-1).astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            return None
        return vec / norm


class YoloMobileFaceBackend(FaceBackend):
    """YOLOv5-face + MobileFaceNet 人脸 backend(继承 FaceBackend 基类)。"""

    def __init__(
        self,
        *,
        model_dir: str,
        det_model: str = "yolov5n-face",
        rec_model: str = "w600k_mbf",
        det_thresh: float = 0.5,
        providers: List[str] | None = None,
        logger: logging.Logger | None = None,
    ):
        self._logger = logger or logging.getLogger("YoloMobileFaceBackend")
        self._providers = providers or ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        self._detector = _YoloFaceDetector(
            model_dir,
            det_model,
            conf_thresh=det_thresh,
            providers=self._providers,
            logger=self._logger,
        )
        self._embedder = _MobileFaceEmbedder(
            model_dir,
            rec_model,
            providers=self._providers,
            logger=self._logger,
        )
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._detector.load()
        self._embedder.load()
        self._loaded = True
        if not (self._detector.ready and self._embedder.ready):
            self._logger.warning(
                "YoloMobileFaceBackend not fully ready (detector=%s, embedder=%s) — "
                "face recognition will degrade gracefully until models are present",
                self._detector.ready,
                self._embedder.ready,
            )

    def detect_faces(self, frame_bgr: NDArray[np.uint8]) -> List[FaceDetectionResult]:
        self._ensure_loaded()
        if not (self._detector.ready and self._embedder.ready):
            return []

        h, w = frame_bgr.shape[:2]
        results: List[FaceDetectionResult] = []
        for bbox, landmarks, score in self._detector.detect(frame_bgr):
            aligned_bgr = _align_face(frame_bgr, landmarks, size=self._embedder.align_size)
            aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
            embedding = self._embedder.embed(aligned_rgb)
            if embedding is None:
                continue
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            norm_x = (cx / w) * 2.0 - 1.0
            norm_y = (cy / h) * 2.0 - 1.0
            results.append(FaceDetectionResult(
                bbox=bbox,
                center_norm=np.array([norm_x, norm_y], dtype=np.float32),
                embedding=embedding,
                confidence=float(score),
            ))
        return results

    def extract_embedding(self, face_img_rgb: NDArray[np.uint8]) -> NDArray[np.float32] | None:
        """入参是整帧 RGB 图(与 InsightFaceBackend 一致),内部自检测取最大脸。"""
        self._ensure_loaded()
        if not (self._detector.ready and self._embedder.ready):
            return None
        bgr = cv2.cvtColor(face_img_rgb, cv2.COLOR_RGB2BGR)
        faces = self.detect_faces(bgr)
        if not faces:
            return None
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest.embedding

    def prepare_async(self) -> None:
        self._ensure_loaded()

    def close(self) -> None:
        self._detector.close()
        self._embedder.close()
        self._loaded = False
