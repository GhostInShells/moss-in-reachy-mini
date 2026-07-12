---
title: Env Hygiene
status: completed
priority: P1
created: 2026-07-12
updated: 2026-07-12
depends: []
milestone:
description: >-
  根治外层 venv（gstreamer wheel）对独立 app venv 的环境污染：
  .pth 启动钩子剔除 PYTHONPATH 注入，pdm_build.py 让 uv 安装项目时自动落位。
---

# Env Hygiene

> Use `moss features set-status env-hygiene <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

**现象**：带独立 venv 的 app（`.moss_ws/apps/` 下有 `pyproject.toml` 的，如
`ui/reflex`、`ui/moshi`）被外层项目 venv 的包污染。轻则加载到外层版本的依赖，
重则跨 Python 版本直接崩——`ui/moshi` 的 venv 是 Python 3.13，加载外层 3.12 的
`pydantic_core` cp312 `.so` 时报 `ModuleNotFoundError: No module named
'pydantic_core._pydantic_core'`。

**根因链路**（两条，均已根治）：

1. **`PYTHONPATH` 注入**：`reachy_mini` 依赖的 gstreamer wheel 自带
   `gstreamer_bundle.pth` / `gstreamer_ext_runtime.pth`，在**每个**外层解释器
   启动时执行 `gstreamer_libs.setup_python_environment()`，把「外层
   site-packages + gstreamer 内部 site-packages」写进
   `os.environ['PYTHONPATH']`。ghoshell_moss 的
   `Environment.dump_moss_env(with_os_env=True)` 把它全量透传给 app 子进程，
   而 PYTHONPATH 在子进程 `sys.path` 中排在其自身 site-packages **之前**——
   外层的包优先命中。
2. **workspace 软链**：`.moss_ws/src/framework -> ../../src/framework` 软链 +
   `Environment.bootstrap()` 把 `.moss_ws/src` 追加进每个 cell 的 `sys.path`，
   使外层 `framework` 包（regular package，带 `__init__.py`）压过 app 自己的
   同名 namespace package。

**为什么必须在解释器启动层解决**：污染是每个外层 Python 进程启动时
自发产生的。Max 拉 app 的生产链路是 `Host → circusd（独立子进程）→ app`，
circusd 是外层 venv 的 Python 进程且 `copy_env=True`——它自己启动时同样被
.pth 重新注入，且它永远不 import 本项目代码。因此项目代码层的
monkey-patch（如在 `MOSS/__init__.py` 里改 `dump_moss_env`）只能治
`moss apps test`，治不了 circusd 链路；唯一能全覆盖的注入点是 site-packages
的 `.pth`。

## Design Index

- 钩子实现：`build_support/_moss_env_hygiene.py`（含完整背景注释）
- 构建注入：`pdm_build.py`
- app 级深度防御样例：`.moss_ws/apps/ui/reflex/start.sh` 的 `clean_env()`

## Key Decisions

- **最终方案：venv 层 `.pth` 启动钩子 + 构建期自动安装**
  - `build_support/_moss_env_hygiene.py`：从 `os.environ['PYTHONPATH']` 剔除
    gstreamer 注入的段（以 `gstreamer_python.environment['PYTHONPATH']` 为
    准确的"坏段"清单，用户自设段保留）。
  - `build_support/zzz_moss_env_hygiene.pth`：site 初始化阶段 import 上述模块。
  - `pdm_build.py`（pdm-backend 构建钩子）：把两个文件注入项目 wheel 根部。
    `uv sync` 安装本项目时自动落到 site-packages——venv 重建 / 换机 / 新
    clone 均无手动步骤。
- **清理时机必须挂 `site.execsitecustomize`，不能靠 .pth 文件名排序**：
  gstreamer 会把自己内部的 site-packages 注册为新的 site 目录，其中的 .pth
  副本会在 `zzz_*.pth` 之后**再次**执行 `setup_python_environment()` 重写
  PYTHONPATH。`site.execsitecustomize` 在 `site.main` 中于所有
  `addsitepackages` 完成后执行，包装它可保证清理最后运行。
- **只剔 PYTHONPATH，保留 GST_*/GI_* 等变量**：外层进程自己要用
  GStreamer（可用性靠 `sys.path.append`，与 PYTHONPATH 无关）；只有
  PYTHONPATH 会改变子进程的 import 优先级，是唯一致命项。
- **软链污染：直接撤销**。删除 `.moss_ws/src/framework` 软链，恢复
  `src/framework/__init__.py`。workspace src 与项目 src 不做文件级共享。
- **不沾 GStreamer 的 app 保留进程级深度防御**：`ui/reflex/start.sh` 的
  `clean_env()` 额外清 `VIRTUAL_ENV` / `GST_*` / `GI_TYPELIB_PATH` /
  `DYLD_LIBRARY_PATH`，并从 `PATH`/`XDG_*` 剔除外层 venv 段。venv 钩子只治
  import 污染，这些变量它有意不动；两层分工明确。

### 被否决的方案

- **改上游**（gstreamer wheel 不写 env / `dump_moss_env` pop PYTHONPATH，
  reachy_mini 官方 SDK 的 `assistant.py` 即如此处理）：最正确的源头修复，
  但两处都是第三方 wheel，决定不动上游。
- **项目代码层 monkey-patch `dump_moss_env`**：注入点存在（`Host.__init__`
  会 import workspace 的 `MOSS` 包），但覆盖不了 circusd 自污染 +
  `copy_env=True` 的 merge 语义只能覆盖不能删 key——测试通过、上线复现的坑。
- **每个 app 各写 start.sh 清洗**：只防单个 app，新 app 必然复发。
- **手动安装脚本**（`scripts/install_env_hygiene.py`，已删除）：venv 重建后
  需人肉重跑，被 pdm_build.py 构建期注入取代。

## Implementation Notes

- pdm-backend 自动发现项目根的 `pdm_build.py`，`pdm_build_update_files` 对
  wheel 与 editable 构建均生效；sdist 跳过。
- 验证方式：`.venv/bin/python3 -c "import os; print(os.environ.get('PYTHONPATH'))"`
  应为 `None`，且 `import gi` 正常、`GST_PLUGIN_PATH_1_0` 仍在。
- 强制重装项目以触发构建钩子：`uv sync --all-extras --reinstall-package
  moss-in-reachy-mini`。注意 `uv sync` 会按锁文件清掉手装的游离包。
- gstreamer 的 env 注入每次启动都会发生（`os.environ.update`），钩子幂等，
  二者共存无副作用。
