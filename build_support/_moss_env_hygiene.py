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

另治理 gstreamer 的跨进程 bug：gstreamer_bundle.pth 的 setup_python_environment
会 os.environ.update 导出 GST_PYTHONPATH_1_0；子进程里它再 prepend 一次后变成
「path:path」冒号拼接串，然后整串 sys.path.append 成一条畸形记录，gi 因此不可
导入。此前靠 PYTHONPATH 污染段兜底，上面的清洗把兜底剔掉后 gi 就断了。治理分
两层，与 PYTHONPATH 的处理对称（源头剔除泄漏，而非下游容忍）：
1. 源头：pop 掉 GST_PYTHONPATH_1_0。本进程的唯一消费者 gstreamer_bundle.pth
   在 site 的 addsitepackages 阶段已消费完（execsitecustomize 在其后），pop
   对本进程无影响；子进程的 .pth 看到空值会重新算出干净的单一路径，畸形记录
   从根上不再产生，也不会逐代增长成 path:path:path。
2. 兜底（祖先进程未装本 wheel 时畸形仍会传进来）：只修 sys.path 中含分隔符、
   且拆开后含本 venv 自己 gstreamer 路径的条目，替换为本 venv 的那一段；外来
   venv 的段直接丢弃——不能整串拆开全保留，否则会把父 venv 的 site-packages
   重新引回 sys.path，恰是本模块要剔除的跨 venv 泄漏。
"""

import os
import site
import sys


def _strip() -> None:
    # 无条件 pop：即使本 venv 没装 gstreamer，也可能从祖先继承了该变量，
    # 留着会让更深层装了 gstreamer 的后代再次拼出畸形记录。
    os.environ.pop("GST_PYTHONPATH_1_0", None)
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


def _repair_sys_path() -> None:
    try:
        import gstreamer_python
    except ImportError:
        return
    own = gstreamer_python.environment.get("GST_PYTHONPATH_1_0", "")
    if not own:
        return
    for i, entry in enumerate(sys.path):
        if os.pathsep in entry and own in entry.split(os.pathsep):
            sys.path[i] = own


_orig_execsitecustomize = site.execsitecustomize


def _execsitecustomize_with_strip() -> None:
    try:
        _strip()
        _repair_sys_path()
    finally:
        _orig_execsitecustomize()


site.execsitecustomize = _execsitecustomize_with_strip
