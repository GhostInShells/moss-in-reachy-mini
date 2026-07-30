"""本地 Qwen(Ollama)反应分类器——现实现平移(design/reaction-policy.md §6.1)。

选型有历史:原选 qwen2.5:1.5b 速度优先(预热后分类 p50 ~270ms / p90 ~325ms),
23 细桶实测仅 38%,收敛到 5 桶 59%。
2026-07-22 重测:qwen2.5:3b 在 1D-5 桶达 80.9%(+22pp),p50 401ms 仍在 0.6s
硬超时内。生产默认切 3b,低配设备可降级 1.5b。改桶数/换模型前先跑 eval。

并发约束:_qwen_call 是同步阻塞 HTTP,**必须在 run_in_executor 线程里跑**,
绝不能在感知事件循环上同步等待(否则整条感知循环卡住)。本类的 classify()
已用 run_in_executor + 硬超时封装。
"""
from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request

from ghoshell_moss.contracts.configs import ConfigStore

from framework.mindflow.hearing_nucleus.policy.config import (
    QwenClassifierConfig,
    ReactionClassifierConfig,
)
from framework.mindflow.hearing_nucleus.policy.reaction.classifier import ReactionClassifier

__all__ = ["QwenReactionClassifier", "build_classify_system"]

_log = logging.getLogger(__name__)


def build_classify_system(buckets: dict) -> str:
    """从当前桶定义拼分类 system prompt(桶改了 prompt 随之改)。"""
    head = (
        "你是意图分类器。判断用户这句话最贴近下面哪一类,"
        "只输出那个大写 CODE(例如 ASK),别的什么都不要输出。\n"
        "判的是用户想要什么回应,不是句子里冒出了哪个词。\n"
        "关键边界——死记:\n"
        "- 动手做事(开灯/放歌/提醒/记东西)=DO,不是ASK;\n"
        "- 陈述成就(offer下来了/进决赛了/跑完全马了/考了第一)=POS,不是ASK;\n"
        "- 吐槽里的'怎么办'(电脑死机了怎么办)=NEG,不是ASK;真的求助才是ASK;\n"
        "- 卖关子/八卦/居然/你猜/你知道…吗=WOW;示意听故事/磕绊找词(那个啥/呃/就是那个)=SOCIAL;\n"
        "- 玩闹('你这个小笨蛋''我就是故意气你''骗你的啦''猜猜我是谁''抱一个')=POS,不是NEG也不是WOW;\n"
        "- 表态('我觉得对/不对/有问题/应该这样')和征求附和('你说对吧/你觉得呢/是不是')=EVAL,不是ASK也不是SOCIAL。\n"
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

        :param configs: ConfigStore,读取 ReactionClassifierConfig(总开关)与
            QwenClassifierConfig(url/model/timeout/keep_alive)。
        :param timeout: 可选的超时覆盖(eval 等场景需不同超时),不传则用 config。
        :param model: 可选的模型覆盖,不传则用 config。
        :param keep_alive: 可选的常驻时长覆盖,不传则用 config。
        """
        self._enabled = configs.get(ReactionClassifierConfig).enabled
        conf = configs.get(QwenClassifierConfig)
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
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._call, "你好", {}, 30.0)
        except Exception:
            _log.warning(
                "Reaction 分类器 warmup 失败: URL=%s model=%s. "
                "分类器将在首次使用时冷启动,第一句话可能超时回退到中性 filler。"
                "检查: ollama serve 是否运行 / ollama list 是否有 %s / 配置 configs/hearing/reaction_classifier_qwen.yml 是否正确",
                self._url,
                self._model,
                self._model,
            )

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
            _log.debug("Qwen classify failed", exc_info=True)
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
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            hint = ""
            if e.code == 404:
                hint = (
                    f"\n模型 '{self._model}' 不存在。请检查:\n"
                    f"  (1) ollama pull {self._model} 拉取模型\n"
                    f"  (2) ollama list 查看已有模型\n"
                    f"  (3) 修改配置 configs/hearing/reaction_classifier_qwen.yml 的 model 字段"
                )
            elif e.code == 405:
                hint = f"\nOllama 端点返回 405,请确认 URL 是否正确: {self._url}"
            else:
                hint = f"\nHTTP {e.code}"
            raise RuntimeError(
                f"Reaction 分类器调用 Ollama 失败: {e.code} {e.reason}\n"
                f"URL={self._url}\n"
                f"model={self._model}"
                f"{hint}"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Reaction 分类器无法连接 Ollama\n"
                f"URL={self._url}\n"
                f"请确认:\n"
                f"  (1) ollama serve 已启动\n"
                f"  (2) URL 配置正确 (configs/hearing/reaction_classifier_qwen.yml)"
            ) from e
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
