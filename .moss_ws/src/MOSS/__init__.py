"""MOSS workspace 根包。import 即触发 manifest 预检（见 preflight.py）。"""

from MOSS.preflight import run_preflight

run_preflight()
