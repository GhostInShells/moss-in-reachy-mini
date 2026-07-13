"""Ambient 通道 listener 薄壳 — 同一份实现, 独立 cell 身份.

Matrix 对每个 app 有进程锁, 同一 app 目录无法双实例并存, 所以 T2 双通道按 role
各立一个 app 目录. 本壳强制 LISTENER_ROLE=ambient (订阅 audio/pcm/ambient,
Signal.metadata["channel"]=ambient, SpeechTopic.meta.creator=listener/ambient),
然后原样执行 sensors/listener 的 main.py (sys.path 指向其目录, 保证
volcengine_ctx_asr / funasr_asr_engine 等兄弟 app 本地模块可导入).
"""
import os
import runpy
import sys
from pathlib import Path

os.environ["LISTENER_ROLE"] = "ambient"
# ambient FINAL 只入 buffer 等下一个 primary impulse 合并进脑(T2-4),
# 信号存活必须是分钟级,否则 3s 默认 stale 会让观众话在合并前就过期。
# setdefault: 显式 env 仍可覆盖。
os.environ.setdefault("LISTENER_SIGNAL_STALE_SECONDS", "300")

_impl_dir = Path(__file__).resolve().parent.parent / "listener"
sys.path.insert(0, str(_impl_dir))
runpy.run_path(str(_impl_dir / "main.py"), run_name="__main__")
