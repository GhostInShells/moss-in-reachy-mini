"""MOSS workspace 根包。import 即触发 manifest 预检（见 preflight.py）。"""

from MOSS.preflight import run_preflight

run_preflight()

# 短期补丁：串行化 HostAppStore.start_app 的 circus 通信，解决并发 bringup 竞态。
# 详见 _patches.py。
import MOSS._patches  # noqa: F401 — 副作用导入
