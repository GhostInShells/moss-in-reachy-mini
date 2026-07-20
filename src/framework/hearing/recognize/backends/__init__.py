"""ASR 后端——wheel ``ghoshell_moss.contracts.asr.ASR`` 的两个实现。

- ContextualVolcengineASR — 火山引擎云 ASR(上下文注入、懒建连、降级兜底)
- FunASRWebSocket — 自建 Fun-ASR-Nano LAN WebSocket(persistent 连接、partial 稳定化)

均直接继承 wheel ASR,由上层 app 按 voice_setup.yml 选择并装配进 UtterancePipeline。
热词/上下文是构造时 config,不经过运行时方法。重度依赖(volc SDK/websocket-client)
仅在对应后端被 import 时加载。
"""
from framework.hearing.recognize.backends.funasr_asr_engine import FunASRConfig, FunASRWebSocket
from framework.hearing.recognize.backends.volcengine_ctx_asr import (
    ContextualVolcengineASR,
    ContextualVolcengineASRConfig,
)

__all__ = [
    "ContextualVolcengineASR",
    "ContextualVolcengineASRConfig",
    "FunASRConfig",
    "FunASRWebSocket",
]
