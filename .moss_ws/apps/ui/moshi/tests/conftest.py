"""PySide6 的 shiboken feature import-hook 会干扰其后首次导入的 pydantic
（inspect.getsource 触发循环导入崩溃）。先把 pydantic 系模块加载完，
再让测试模块导入 src.toolbox（其中含 PySide6）。"""

import framework.resources.local_audio  # noqa: F401
import framework.resources.local_video  # noqa: F401
import ghoshell_moss.core.resources.local_image  # noqa: F401
