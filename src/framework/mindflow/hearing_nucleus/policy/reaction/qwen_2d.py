"""本地 Qwen(Ollama)二维反应分类器。

一次调用输出双标签"TYPE_CODE EMOTION_CODE",分类成本不变。
并发约束同步自 qwen_ollama.py。
"""
from __future__ import annotations

import asyncio
import json
import urllib.request

from ghoshell_moss.contracts.configs import ConfigStore

from framework.mindflow.hearing_nucleus.policy.config import ReactionClassifierConfig
from framework.mindflow.hearing_nucleus.policy.reaction.classifier_2d import TwoDimReactionClassifier

__all__ = ["QwenTwoDimClassifier", "build_classify_system_2d"]


def build_classify_system_2d(type_buckets: dict, emotion_buckets: dict) -> str:
    """从类型维+情绪维拼二维分类 system prompt。"""
    head = (
        "你是对话分类器。判断用户这句话的类型和情绪,"
        "只输出两个大写 CODE(类型 情绪),中间空格,例如\"INQUIRY NEUTRAL\"。\n"
        "别的什么都不要输出。\n\n"
        "类型——用户想做什么:\n"
    )
    type_defs = "\n".join(
        f"  {code} = {b['desc']}" for code, b in type_buckets.items()
    )
    emotion_head = "\n情绪——用户说话时的情绪:\n"
    emotion_defs = "\n".join(
        f"  {code} = {b['desc']}" for code, b in emotion_buckets.items()
    )
    # 完整双标签 few-shot,覆盖主要 (type, emotion) 组合。
    shots = (
        "光速是多少 → INQUIRY NEUTRAL\n"
        "帮我查下天气 → INQUIRY NEUTRAL\n"
        "帮我开个灯 → DIRECTIVE NEUTRAL\n"
        "放首歌吧 → DIRECTIVE NEUTRAL\n"
        "我今天超开心 → SHARING POS\n"
        "我考了第一 → SHARING POS\n"
        "我好喜欢你 → SHARING POS\n"
        "我最近好难过 → SHARING NEG\n"
        "我压力好大 → SHARING NEG\n"
        "我好累 → SHARING NEG\n"
        "你猜怎么着 → SHARING SURPRISED\n"
        "楼下那家店居然倒闭了 → SHARING SURPRISED\n"
        "你好呀 → SOCIAL NEUTRAL\n"
        "你说对吧 → SOCIAL NEUTRAL\n"
        "那个啥来着 → SOCIAL NEUTRAL\n"
    )
    return (
        head + type_defs + "\n" + emotion_head + emotion_defs +
        "\n例子:\n" + shots + "\n"
    )


class QwenTwoDimClassifier(TwoDimReactionClassifier):
    def __init__(
        self,
        configs: ConfigStore,
        *,
        timeout: float | None = None,
        model: str | None = None,
        keep_alive: str | None = None,
    ):
        conf = configs.get(ReactionClassifierConfig)
        self._enabled = conf.enabled
        self._url = conf.url
        self._model = model if model is not None else conf.model
        self._timeout = timeout if timeout is not None else conf.timeout
        self._keep_alive = keep_alive if keep_alive is not None else conf.keep_alive

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def warmup(self) -> None:
        if not self._enabled:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._call, "你好", {}, {}, 30.0)

    async def classify_2d(
        self, text: str, type_buckets: dict, emotion_buckets: dict
    ) -> tuple[str | None, str | None]:
        if not self._enabled or not type_buckets or not emotion_buckets:
            return None, None
        try:
            loop = asyncio.get_running_loop()
            raw = await asyncio.wait_for(
                loop.run_in_executor(
                    None, self._call, text, type_buckets, emotion_buckets, self._timeout
                ),
                timeout=self._timeout,
            )
        except Exception:
            return None, None
        return self._parse_dual(raw, type_buckets, emotion_buckets)

    def _call(
        self, user_text: str, type_buckets: dict, emotion_buckets: dict, timeout: float
    ) -> str:
        body = {
            "model": self._model,
            "messages": [
                {
                    "role": "system",
                    "content": build_classify_system_2d(type_buckets, emotion_buckets),
                },
                {"role": "user", "content": user_text or "（用户说了话,但内容暂不可用）"},
            ],
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {"num_predict": 16, "temperature": 0.0},
        }
        req = urllib.request.Request(
            self._url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
        return data.get("message", {}).get("content", "")

    @staticmethod
    def _parse_dual(
        raw: str, type_buckets: dict, emotion_buckets: dict
    ) -> tuple[str | None, str | None]:
        """从"TYPE_CODE EMOTION_CODE"中提取双标签。"""
        up = (raw or "").upper()
        parts = up.split()
        # 找第一个匹配的类型 CODE 和第一个匹配的情绪 CODE
        type_hit, type_pos = None, len(up) + 1
        for code in type_buckets:
            p = up.find(code)
            if p != -1 and p < type_pos:
                type_hit, type_pos = code, p
        emotion_hit, emotion_pos = None, len(up) + 1
        for code in emotion_buckets:
            p = up.find(code)
            if p != -1 and p < emotion_pos:
                emotion_hit, emotion_pos = code, p
        return type_hit, emotion_hit
