"""Manifest 模块 import 预检 — 由 MOSS/__init__.py 在包加载时触发。

ghoshell_moss 的 host 扫描（scan_package / find_provider_infos_from_package）
会静默吞掉 manifest 模块的 import 错误：mode 的 PackageManifests 构造时没有
接收 errors 收集器，providers.py 顶层一个 import 失败会导致整个模块的所有
provider 无声消失，最终在很远的 force_fetch() 抛出无线索的 KeyError。

因此在这里显式 import 全局 manifests 与当前 mode 的全部声明模块，失败时：

1. 先把完整 traceback 打到 stderr —— 首次 import MOSS 往往发生在 host 的
   扫描调用栈内部，raise 本身也可能被上游吞掉/改写（如 "Unknown mode"），
   打印保证诊断信息一定可见；
2. 再 raise RuntimeError（不能是 ImportError —— mode 发现路径会捕获它）。

这些模块本来就会在 host bootstrap 时被全部 import，预检没有额外成本。
逃生口：设置环境变量 MOSS_SKIP_PREFLIGHT=1 跳过（用于诊断坏环境本身）。
"""

import importlib
import os
import pkgutil
import sys
import traceback

from ghoshell_moss.core.blueprint.environment import Environment

__all__ = ["run_preflight"]


def _import_tree(pkg_name: str) -> None:
    pkg = importlib.import_module(pkg_name)
    for info in pkgutil.iter_modules(pkg.__path__):
        sub = f"{pkg_name}.{info.name}"
        try:
            importlib.import_module(sub)
        except Exception as e:
            print(
                f"\n[MOSS preflight] manifest 模块 {sub} import 失败。\n"
                "host 扫描会静默吞掉此错误，导致该模块内所有 provider/topic/config "
                "声明丢失。原始错误：\n\n"
                f"{traceback.format_exc()}",
                file=sys.stderr,
            )
            raise RuntimeError(f"manifest 模块 {sub} import 失败: {e}") from e
        if info.ispkg:
            _import_tree(sub)


def run_preflight() -> None:
    if os.environ.get("MOSS_SKIP_PREFLIGHT"):
        return
    env = Environment.discover()
    # 只在 host cell 内预检。app 进程（cell_address 形如 app/group/name）有独立
    # venv 和自己的顶层包命名空间（可能遮蔽 host 的同名包，如 reflex 的 framework），
    # workspace manifest 在 app 进程内本就不可 import——host 扫描对此静默降级是
    # 预期行为；在 app 内硬失败会炸掉 Matrix.discover()，导致 channel 无声消失。
    if not env.cell_address.startswith("host/"):
        return
    mode = env.moss_mode_name
    _import_tree("MOSS.manifests")
    _import_tree(f"MOSS.modes.{mode}")
