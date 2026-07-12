"""pdm-backend 构建钩子：把 PYTHONPATH 清洗钩子注入项目 wheel。

uv sync 安装本项目（editable 亦然）时，build_support/ 下的两个文件会
落到 site-packages 根部，在每个外层解释器启动时剔除 gstreamer wheel
注入的 PYTHONPATH 污染。背景见 build_support/_moss_env_hygiene.py。
"""

from pathlib import Path

_SUPPORT = Path(__file__).parent / "build_support"
_HYGIENE_FILES = ["_moss_env_hygiene.py", "zzz_moss_env_hygiene.pth"]


def pdm_build_update_files(context, files: dict) -> None:
    if context.target == "sdist":
        return
    for name in _HYGIENE_FILES:
        files[name] = _SUPPORT / name
