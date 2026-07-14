"""Ambient 通道 audio_capture 薄壳 — 同一份实现, 独立 cell 身份.

Matrix 对每个 app 有进程锁 (moss-cell-app-<group>_<name>), 同一 app 目录无法双实例
并存, 所以 T2 双通道按 role 各立一个 app 目录. 本壳只做两件事: 强制
AUDIO_CAPTURE_ROLE=ambient, 然后原样执行 sensors/audio_capture 的 main.py
(sys.path 指向其目录, 保证兄弟 app 的本地模块可导入).

设备策略由 .env 的 role 后缀变量控制 (REACHY_AUDIO_FORCE_LOCAL_AMBIENT=0
→ 走 WiFi Reachy 板载麦 WebRTC).
"""
import os
import runpy
import sys
from pathlib import Path

os.environ["AUDIO_CAPTURE_ROLE"] = "ambient"

_impl_dir = Path(__file__).resolve().parent.parent / "audio_capture"
sys.path.insert(0, str(_impl_dir))
runpy.run_path(str(_impl_dir / "main.py"), run_name="__main__")
