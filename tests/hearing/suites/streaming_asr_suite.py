"""StreamingASR 契约套件——任何后端(volc/funasr/qwen/VPIO 链路)必须满足的不变式。

后端方子类化并提供 make_asr() 与 audio fixture(真实录音,真链路直喂,
不 mock 网络协议之内的任何东西)。
"""
from __future__ import annotations

from typing import AsyncIterable

import numpy as np
import pytest

from framework.hearing.contracts.asr import StreamingASR


class StreamingASRContractSuite:
    """子类实现 make_asr() 与 speech_chunks() 即挂上全部用例。"""

    def make_asr(self) -> StreamingASR:
        raise NotImplementedError

    def speech_chunks(self) -> AsyncIterable[np.ndarray]:
        """一段包含人声的真实录音(int16 单声道),期望能转写出非空文本。"""
        raise NotImplementedError

    def expected_keywords(self) -> list[str]:
        """final 文本中应出现的关键词(留空则只断言非空)。"""
        return []

    # —— 不变式 ——

    @pytest.mark.asyncio
    async def test_stream_terminates_with_final(self):
        """结果流必须以 is_final=True 的尾包收尾——segment 供应契约的最低承诺。"""
        async with self.make_asr() as asr:
            results = [r async for r in asr.recognize(self.speech_chunks())]
        assert results, "人声输入未产出任何结果"
        assert results[-1].is_final
        assert all(not r.is_final for r in results[:-1]), "final 只能是尾包"

    @pytest.mark.asyncio
    async def test_final_text_recognizes_speech(self):
        """真实人声必须转写出非空 final 文本(含期望关键词则一并校验)。"""
        async with self.make_asr() as asr:
            text = await asr.recognize_once(self.speech_chunks())
        assert text.strip(), "final 文本为空"
        for kw in self.expected_keywords():
            assert kw in text, f"期望关键词 {kw!r} 未出现在转写 {text!r}"

    @pytest.mark.asyncio
    async def test_update_context_never_breaks_backend(self):
        """热词注入是可选能力:不支持的后端也必须静默接受,不得抛错。"""
        async with self.make_asr() as asr:
            asr.update_context(["瑞奇", "MOSS"])
            asr.update_context([])
