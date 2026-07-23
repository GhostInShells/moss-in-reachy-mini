"""视觉模型集中下载。

三个视觉模型(人脸检测 / 人脸识别 / 手势)统一在这里登记,运行时按需从对象存储
(Volces TOS)下载到 ``model_dir``、优雅降级(缺文件/离线不抛,交调用方降级)。权重不进 git。

格式由 ``MOSS_VISION_MODEL_FORMAT`` 决定(``onnx`` 默认 / ``bin``):同一个 stem 解析成
``<stem>.<fmt>``,URL 为 ``<TOS>/<fmt>/<stem>.<fmt>``。``.onnx`` 走 onnxruntime、``.bin``
走地瓜 BPU——具体用哪个推理引擎在 ``runner.make_runner`` 里按扩展名挑,与下载无关。
"""

import logging
import os
import urllib.request

_FORMAT_ENV = "MOSS_VISION_MODEL_FORMAT"
_DEFAULT_FORMAT = "onnx"
_VALID_FORMATS = ("onnx", "bin")

_TOS_BASE = "https://vision-models.tos-cn-beijing.volces.com"

# 已登记的模型 stem(无扩展名)。onnx / bin 两种产物 URL 由格式拼出,这里不重复列。
_STEMS = frozenset({"yolov5n-face", "w600k_mbf", "yolov10n_gestures"})


def resolve_format(logger: logging.Logger | None = None) -> str:
    """读取 ``MOSS_VISION_MODEL_FORMAT``(小写、去空白)。非法值回退 ``onnx`` 并告警。"""
    raw = os.environ.get(_FORMAT_ENV, _DEFAULT_FORMAT).strip().lower()
    if raw in _VALID_FORMATS:
        return raw
    if raw and logger:
        logger.warning("%s=%r 非法(应为 onnx/bin)— 回退 %s", _FORMAT_ENV, raw, _DEFAULT_FORMAT)
    return _DEFAULT_FORMAT


def _download(path: str, url: str, logger: logging.Logger) -> bool:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    logger.info("Downloading vision model %s from %s ...", os.path.basename(path), url)
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)  # 下载完整才 rename,截断会抛异常、tmp 不落地
        logger.info("Vision model ready: %s", path)
        return True
    except Exception as e:  # 网络不通/离线板子等 — 不崩,降级
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        logger.warning("Failed to download vision model %s: %s — degrading gracefully", os.path.basename(path), e)
        return False


def ensure_model(
    model_dir: str,
    stem: str,
    logger: logging.Logger,
    *,
    fmt: str | None = None,
) -> str | None:
    """确保 *stem* 对应模型(按当前格式)就绪,返回本地路径;不可用返回 ``None``(降级)。

    本地已存在即直接用(不校验大小);缺失则按 ``<TOS>/<fmt>/<stem>.<fmt>`` 下载。
    """
    if stem not in _STEMS:
        logger.warning("Unknown vision model %r — degrading", stem)
        return None
    fmt = fmt or resolve_format(logger)
    filename = f"{stem}.{fmt}"
    path = os.path.join(model_dir, filename)
    if os.path.isfile(path):
        return path
    url = f"{_TOS_BASE}/{fmt}/{filename}"
    return path if _download(path, url, logger) else None
