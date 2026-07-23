"""人脸 backend 精度对比脚本(dev 机专用)。

对比 ``InsightFaceBackend``(buffalo_m,512d 基线)与 ``YoloMobileFaceBackend``
(YOLOv5-face + MobileFaceNet,128d 候选)在同一数据集上的可分性,验证 FEATURE.md
里担心的「侧脸退化 5~6%」是否在可接受范围。

数据集目录结构(与在线录入 storage 同构):
    dataset/
        alice/
            front.jpg
            left_profile.jpg
            right_profile.jpg
        bob/
            front.jpg
            ...

pose 由文件名判定:含 "front" 归正脸,含 "left"/"right"/"profile" 归侧脸。

用法:
    .venv/bin/python -m scripts.compare_face_backends <dataset_dir> \
        [--model-dir <vision_models_dir>]

仅 dev 机运行(import insightface)。不进运行时链路。
"""

import argparse
import itertools
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray


def _cosine(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _pose_of(filename: str) -> str:
    low = filename.lower()
    if "front" in low:
        return "front"
    if any(k in low for k in ("left", "right", "profile", "side")):
        return "profile"
    return "other"


def _load_dataset(root: Path) -> List[Tuple[str, str, NDArray[np.uint8]]]:
    """返回 [(person, pose, rgb_image), ...]。"""
    samples: List[Tuple[str, str, NDArray[np.uint8]]] = []
    for person_dir in sorted(root.iterdir()):
        if not person_dir.is_dir():
            continue
        for suffix in ("*.jpg", "*.jpeg", "*.png"):
            for img_path in sorted(person_dir.glob(suffix)):
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    print(f"  skip unreadable {img_path}")
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                samples.append((person_dir.name, _pose_of(img_path.name), rgb))
    return samples


def _embed_all(backend, samples) -> List[Tuple[str, str, NDArray[np.float32]]]:
    """对每个样本提 embedding,丢弃提取失败的。"""
    out = []
    for person, pose, rgb in samples:
        emb = backend.extract_embedding(rgb)
        if emb is None:
            print(f"  [{backend.__class__.__name__}] no face: {person}/{pose}")
            continue
        out.append((person, pose, emb))
    return out


def _eer(genuine: List[float], impostor: List[float]) -> Tuple[float, float]:
    """扫阈值求 EER 与对应阈值。返回 (eer, threshold)。

    EER 取 |FAR - FRR| 最小的阈值处的 (FAR+FRR)/2。
    """
    if not genuine or not impostor:
        return float("nan"), float("nan")
    g = np.array(genuine)
    im = np.array(impostor)
    best_diff = float("inf")
    best_t = 0.0
    best_eer = 1.0
    for t in np.linspace(-1.0, 1.0, 401):
        far = float((im >= t).mean())   # 异人被判同人
        frr = float((g < t).mean())     # 同人被判异人
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_t = float(t)
            best_eer = (far + frr) / 2.0
    return best_eer, best_t


def _pair_scores(
    embs: List[Tuple[str, str, NDArray[np.float32]]],
    pose_filter=None,
) -> Tuple[List[float], List[float]]:
    """生成 genuine / impostor cosine 列表。

    pose_filter: 若给定(如 "front"/"profile"),genuine 对中至少一张为该 pose 才计入,
    用于分组观察该 pose 的可分性。impostor 用全部(更接近真实误识场景)。
    """
    genuine, impostor = [], []
    for (p1, pose1, e1), (p2, pose2, e2) in itertools.combinations(embs, 2):
        s = _cosine(e1, e2)
        if p1 == p2:
            if pose_filter is None or pose1 == pose_filter or pose2 == pose_filter:
                genuine.append(s)
        else:
            impostor.append(s)
    return genuine, impostor


def _report(name: str, embs: List[Tuple[str, str, NDArray[np.float32]]]) -> None:
    dim = embs[0][2].shape[0] if embs else 0
    print(f"\n===== {name}  (samples={len(embs)}, dim={dim}) =====")
    for label, pf in (("ALL", None), ("FRONT", "front"), ("PROFILE", "profile")):
        g, im = _pair_scores(embs, pose_filter=pf)
        if not g:
            print(f"  [{label:7s}] no genuine pairs")
            continue
        eer, thr = _eer(g, im)
        print(
            f"  [{label:7s}] genuine n={len(g):4d} mean={np.mean(g):.3f} "
            f"min={np.min(g):.3f} | impostor n={len(im):4d} mean={np.mean(im):.3f} "
            f"max={np.max(im):.3f} | EER={eer:.3f} @thr={thr:.3f}"
        )


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Compare face backends accuracy")
    parser.add_argument("dataset", help="dataset dir: <person>/<pose>.jpg")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="vision_models dir for yolo_mobileface (yolov5n-face.onnx, mobilefacenet.onnx)",
    )
    args = parser.parse_args()

    root = Path(args.dataset)
    if not root.is_dir():
        print(f"dataset dir not found: {root}")
        return 1

    samples = _load_dataset(root)
    if not samples:
        print("no samples loaded")
        return 1
    print(f"loaded {len(samples)} samples from {root}")

    from backends.face.insightface_backend import InsightFaceBackend
    from backends.face.yolo_mobileface_backend import YoloMobileFaceBackend

    # -- baseline: insightface --
    print("\n[baseline] extracting with InsightFaceBackend(buffalo_m)...")
    insight = InsightFaceBackend(model_name="buffalo_m")
    insight.prepare_async()
    insight_embs = _embed_all(insight, samples)
    insight.close()

    # -- candidate: yolo_mobileface --
    model_dir = args.model_dir
    if model_dir is None:
        try:
            from ghoshell_moss.contracts import LocalWorkspace
            ws_dir = Path(__file__).resolve().parents[1] / ".workspace"
            ws = LocalWorkspace(str(ws_dir))
            model_dir = ws.runtime().sub_storage("models").sub_storage("vision").abspath()
        except Exception:
            model_dir = str(Path.cwd())
    print(f"\n[candidate] extracting with YoloMobileFaceBackend (model_dir={model_dir})...")
    yolo = YoloMobileFaceBackend(model_dir=model_dir)
    yolo.prepare_async()
    yolo_embs = _embed_all(yolo, samples)
    yolo.close()

    _report("InsightFace buffalo_m (512d)", insight_embs)
    if yolo_embs:
        _report("YOLO+MobileFaceNet (128d)", yolo_embs)
    else:
        print("\n===== YOLO+MobileFaceNet =====\n  no embeddings (models missing?)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
