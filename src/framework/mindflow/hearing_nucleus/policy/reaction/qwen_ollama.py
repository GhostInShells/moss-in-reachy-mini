"""本地 Qwen(Ollama)反应分类器——现实现平移(design/reaction-policy.md §6.1)。

选型有历史:qwen2.5:1.5b 速度优先(预热后分类 p50 ~270ms / p90 ~325ms),
23 细桶实测仅 38%,收敛到 5 桶 59%;3b 更准(9 桶 64%)但 p50 ~500ms 超预算,不取。
改桶数前先跑 eval,别凭感觉加桶。

并发约束:_qwen_call 是同步阻塞 HTTP,**必须在 run_in_executor 线程里跑**,
绝不能在感知事件循环上同步等待(否则整条感知循环卡住)。本类的 classify()
已用 run_in_executor + 硬超时封装。
"""
from __future__ import annotations

import asyncio
import json
import urllib.request

from ghoshell_moss.contracts.configs import ConfigStore

from framework.mindflow.hearing_nucleus.policy.config import ReactionClassifierConfig
from framework.mindflow.hearing_nucleus.policy.reaction.classifier import ReactionClassifier

__all__ = ["QwenReactionClassifier", "build_classify_system"]


def build_classify_system(buckets: dict) -> str:
    """从当前桶定义拼分类 system prompt(桶改了 prompt 随之改)。"""
    head = (
        "你是意图分类器。判断用户这句话最贴近下面哪一类,"
        "只输出那个大写 CODE(例如 WORK),别的什么都不要输出。\n"
        "判的是用户想要什么回应,不是句子里冒出了哪个词 —— "
        "只是提到天气/时间却没在问、没在让你做,就不算查询或指令。\n"
    )
    defs = "\n".join(f"{code} = {b['desc']}" for code, b in buckets.items())
    shots = "\n".join(
        f"{eg} → {code}" for code, b in buckets.items() for eg in b.get("egs", [])
    )
    return head + defs + "\n例子:\n" + shots + "\n"


class QwenReactionClassifier(ReactionClassifier):
    def __init__(
        self,
        configs: ConfigStore,
        *,
        timeout: float | None = None,
        model: str | None = None,
        keep_alive: str | None = None,
    ):
        """包装本地 Qwen(Ollama)分类器。

        :param configs: ConfigStore,从中读取 ReactionClassifierConfig
            (2026-07-19 收编,原 FILLER_* env 退役)。
        :param timeout: 可选的超时覆盖(eval 等场景需不同超时),不传则用 config。
        :param model: 可选的模型覆盖,不传则用 config。
        :param keep_alive: 可选的常驻时长覆盖,不传则用 config。
        """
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
        """把模型拉进内存(冷启动 ~9s),否则第一句必然超时回退。"""
        if not self._enabled:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._call, "你好", {}, 30.0)

    async def classify(self, text: str, buckets: dict) -> str | None:
        if not self._enabled or not buckets:
            return None
        try:
            loop = asyncio.get_running_loop()
            raw = await asyncio.wait_for(
                loop.run_in_executor(None, self._call, text, buckets, self._timeout),
                timeout=self._timeout,
            )
        except Exception:
            return None
        return self._parse_bucket(raw, buckets)

    def _call(self, user_text: str, buckets: dict, timeout: float) -> str:
        """同步阻塞调用——必须在 run_in_executor 线程里跑。

        temperature=0 求稳定,num_predict 很小够吐一个 CODE。
        """
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": build_classify_system(buckets)},
                {"role": "user", "content": user_text or "（用户说了话,但内容暂不可用）"},
            ],
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {"num_predict": 8, "temperature": 0.0},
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
    def _parse_bucket(raw: str, buckets: dict) -> str | None:
        """取最先出现的桶 CODE;杂物/未命中返回 None(按位置取,避免子串巧合)。"""
        up = (raw or "").upper()
        hit, pos = None, len(up) + 1
        for code in buckets:
            p = up.find(code)
            if p != -1 and p < pos:
                hit, pos = code, p
        return hit
