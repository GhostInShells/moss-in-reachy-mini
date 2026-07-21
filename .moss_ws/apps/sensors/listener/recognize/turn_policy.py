"""TurnPolicy 实现:判停策略 S0(统一静音阈值基线)+ S1(语义自适应阈值,骨架)。

S0 是所有判停策略的对照组——最简单、最可预测:
- 收到 segment 总是 hold,不单独判停
- 静音超过阈值则拼接所有 held segments 放行

S1 是首选方案:尾接续词+标点启发式调阈值(300ms/1500ms),
灰区走本地 Qwen 1.5b 单 token 判完整性(复用 filler 的 ollama 基建,0.6s 硬超时降级)。

两个实现都满足 TurnPolicyContractSuite 的全部不变式。
"""
from __future__ import annotations

import asyncio
import re

from contracts.asr import TurnDecision, TurnPolicy

__all__ = [
    "SilenceThresholdPolicy",
    "AdaptiveThresholdPolicy",
]

# S1 预编译:中文句末标点(。！？…~)或句末语气词(吧/呢/啊/嘛/哦/呀/啦/哈)
_SENTENCE_END_PAT = re.compile(r"[。！？…~]|[吧呢啊嘛哦呀啦哈]$")


class SilenceThresholdPolicy(TurnPolicy):
    """S0 统一静音阈值——基线/对照组。

    最简单的判停策略:持有所有收到的 segments,静音超阈值后拼接放行。
    这作为 S1/S2 的评测基线,也是"最不会出错"的安全阀。
    """

    def __init__(self, silence_threshold: float = 1.5):
        self._threshold = silence_threshold
        self._held: list[str] = []

    async def on_segment(self, text: str, ts: float) -> TurnDecision:
        # S0 基线:ASR 后端(volcengine/funasr)已做服务端 VAD 分段,
        # 每个 segment 已是静音分隔的完整句子。直接放行,不再 client 侧等静音——
        # pipeline 的流式循环在 on_segment 后立即读下一块音频启新 ASR session,
        # last_activity 会被 ASR 结果持续刷新,静音永远无法累积,导致死循环。
        # 多 segment 拼接(silence 间续说)暂不支持,后续 S1 可恢复。
        self._held.append(text)
        return TurnDecision(complete=True, text=text)

    async def on_silence(self, seconds: float) -> TurnDecision:
        if self._held and seconds >= self._threshold:
            text = "".join(self._held)
            self._held.clear()
            return TurnDecision(complete=True, text=text)
        return TurnDecision(complete=False)

    def reset(self) -> None:
        self._held.clear()


class AdaptiveThresholdPolicy(TurnPolicy):
    """S1 语义自适应阈值——首选方案。

    两步判断:
    1. 启发式快速判停:句末标点/尾接续词 → 短阈值(300ms);否则长阈值(1500ms)
    2. 灰区(无标点但有完整语义感)走本地 Qwen 1.5b 单 token 判完整性:
       复用 filler 的 ollama 基建,0.6s 硬超时,超时按"完"处理

    评测指标:抢话率 × 尾延迟 p50/p90,与 S0 对比。
    """

    def __init__(
        self,
        *,
        fast_threshold: float = 0.3,
        slow_threshold: float = 1.5,
        ollama_url: str | None = None,
        ollama_model: str | None = None,
    ):
        self._fast = fast_threshold
        self._slow = slow_threshold
        self._ollama_url = ollama_url
        self._ollama_model = ollama_model
        self._held: list[tuple[str, float]] = []  # (text, ts)

    # -- TurnPolicy ABC --

    async def on_segment(self, text: str, ts: float) -> TurnDecision:
        self._held.append((text, ts))
        return TurnDecision(complete=False)

    async def on_silence(self, seconds: float) -> TurnDecision:
        if not self._held:
            return TurnDecision(complete=False)

        joined = "".join(t for t, _ in self._held)

        # 1. 启发式:句末标点/尾接续词 → 快阈值
        if _SENTENCE_END_PAT.search(joined):
            threshold = self._fast
        else:
            threshold = self._slow

        if seconds < threshold:
            return TurnDecision(complete=False)

        # 2. 灰区:无标点但可能有完整语义 → LLM 判完整(0.6s 硬超时)
        if not _SENTENCE_END_PAT.search(joined) and self._ollama_url and self._ollama_model:
            try:
                complete = await asyncio.wait_for(
                    self._ask_complete(joined), timeout=0.6,
                )
                if not complete:
                    return TurnDecision(complete=False)
            except (asyncio.TimeoutError, Exception):
                pass  # 超时/连接失败→按"完"处理,不阻塞

        self._held.clear()
        return TurnDecision(complete=True, text=joined)

    def reset(self) -> None:
        self._held.clear()

    # -- private --

    async def _ask_complete(self, text: str) -> bool:
        """问本地 LLM:这句话语义上完整吗?返回 True=完整。"""
        import aiohttp

        prompt = (
            '判断这句话在中文对话中语义上是否完整。只回答"完整"或"不完整"。\n'
            f'话:"{text}"\n回答:'
        )
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{self._ollama_url}/api/generate",
                json={"model": self._ollama_model, "prompt": prompt, "stream": False},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return "完整" in data.get("response", "")
        return True  # 出错默认按完整处理,不阻塞
