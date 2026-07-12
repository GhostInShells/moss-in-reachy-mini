"""启动时从 os.environ['PYTHONPATH'] 剔除 gstreamer wheel 注入的路径段。

背景：gstreamer wheel（reachy_mini 依赖）的 gstreamer_bundle.pth 会在每个
外层解释器启动时把「外层 site-packages + gstreamer 内部路径」写进
os.environ['PYTHONPATH']。该变量会被 Max/moss CLI/circusd 全量透传给独立
venv 的 app 子进程，排在子进程自身 site-packages 之前，导致 app 加载外层
的包（跨 Python 版本时直接崩，如 pydantic_core 的 cp312 .so 在 3.13 上
加载失败）。污染在每个外层解释器启动时自发产生（circusd 这类不 import
项目代码的中间进程也一样），所以清洗必须挂在解释器启动级的 .pth 上。

由 zzz_moss_env_hygiene.pth 在 site 初始化阶段导入。不能在导入时直接清理：
gstreamer 内部 site-packages 里的 .pth 副本会在之后再次重写 PYTHONPATH，
所以把清理包装进 site.execsitecustomize（site.main 的最后阶段）。

本文件与 zzz_moss_env_hygiene.pth 由 pdm_build.py 注入项目 wheel，
uv sync 安装本项目时自动落到 site-packages，无需手动安装。
外层进程自身不受影响：gstreamer 的可用性靠 sys.path.append，与此无关。
"""

import os
import site


def _strip() -> None:
    try:
        import gstreamer_python
    except ImportError:
        return
    injected = gstreamer_python.environment.get("PYTHONPATH", "")
    current = os.environ.get("PYTHONPATH")
    if not injected or not current:
        return
    bad = set(injected.split(os.pathsep))
    kept = [p for p in current.split(os.pathsep) if p not in bad]
    if kept:
        os.environ["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        os.environ.pop("PYTHONPATH", None)


_orig_execsitecustomize = site.execsitecustomize


def _execsitecustomize_with_strip() -> None:
    try:
        _strip()
    finally:
        _orig_execsitecustomize()


site.execsitecustomize = _execsitecustomize_with_strip
