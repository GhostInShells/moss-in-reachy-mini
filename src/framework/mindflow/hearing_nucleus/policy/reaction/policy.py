"""桶分类反应策略——ReactionPolicy 的桶+人工池实现(design §6.1)。

render(text, speaker) 流程:分类器选桶 → 查 buckets 取垫话+表情 → 渲染
opening_logos CTML。分类失败/超时/关闭 → 回退中性模板。桶数据经 ConfigStore
读取(configs/hearing/reaction_buckets.yml),缓存语义随 store。
"""
from __future__ import annotations

import os
import random
from xml.sax.saxutils import escape, quoteattr

from ghoshell_moss.contracts.cache import Cache
from ghoshell_moss.contracts.configs import ConfigStore

from framework.mindflow.hearing_nucleus.arbitration_adapter import _REACHY_MINI_ONLINE_KEY
from framework.mindflow.hearing_nucleus.policy.contracts import ReactionPolicy
from framework.mindflow.hearing_nucleus.policy.config import ReactionBucketsConfig
from framework.mindflow.hearing_nucleus.policy.reaction.classifier import ReactionClassifier

__all__ = ["BucketReactionPolicy"]

# 裸文本静默 (LYNN_SILENT_BARE_TEXT, 不配置默认静默): 垫话是快速响应阶段的内容,
# 静默态下必须 <say> 包裹才会被念出来 (裸文本被 __content__ 静默吞掉);
# 设 "0" 回原语义, 裸文本直接发声。
_SILENT_BARE_TEXT = os.environ.get("LYNN_SILENT_BARE_TEXT", "1") != "0"

# emotion 自闭合标签所在 CTML 通道:<apps.bodies_reachy_mini:emotion emoji="🤔"/>。
_EMOTION_CHAN = "apps.bodies_reachy_mini"
# identity.pin 通道:<identity:pin name="X"/> 把说话人钉进关注池,挂 main 根下。
_PIN_CHAN = "identity"


class BucketReactionPolicy(ReactionPolicy):
    """分类器只选桶,查表取预制垫话+表情,人工池保证语气可控、判错无害。

    :param configs: ConfigStore(容器注入)。桶数据经 store.get(ReactionBucketsConfig)
        读取,store 内部按 conf_name 相对 configs 目录解析路径,本类不碰绝对路径。
    :param cache: Matrix Cache, 运行时读 reachy_mini 在线心跳决定是否发 emotion 标签。
        无 cache = 无机体 mode, 只发垫话文本。
    :param pin_chan: identity pin 通道。空串则不前置 pin。
    """

    def __init__(
        self,
        classifier: ReactionClassifier,
        configs: ConfigStore,
        *,
        cache: Cache,
        pin_chan: str = _PIN_CHAN,
    ):
        self._classifier = classifier
        self._configs = configs
        self._cache = cache
        self._pin_chan = pin_chan
        # 防连抽:记各池(桶×emoji/phrase、兜底模板)最近一次选择,下次排除。
        self._last_picks: dict = {}

    def _conf(self) -> ReactionBucketsConfig:
        return self._configs.get(ReactionBucketsConfig)

    async def warmup(self) -> None:
        await self._classifier.warmup()

    async def render(self, text: str, *, speaker: str = "") -> str:
        prefix = self._pin_prefix(speaker)
        buckets = self._conf().buckets
        code = await self._classifier.classify(text, buckets)
        if code is not None and code in buckets:
            return prefix + self._render_bucket(code, buckets[code])
        return prefix + self._fallback()

    def _pin_prefix(self, speaker: str) -> str:
        if not speaker or not speaker.strip() or not self._pin_chan:
            return ""
        return f'<{self._pin_chan}:pin name="{speaker.strip()}"/>'

    def _render_bucket(self, code: str, bucket: dict) -> str:
        """emotion 自闭合标签在前(触发动作),垫话在后(静默态用 <say> 包裹才会被念出来)。"""
        phrase = self._pick_no_repeat(f"{code}:phrase", bucket.get("phrases", []))
        spoken = self._spoken(phrase)
        if not self._cache.get(_REACHY_MINI_ONLINE_KEY):
            return spoken
        emoji = self._pick_no_repeat(f"{code}:emoji", bucket.get("emojis", []))
        if not emoji:
            return spoken
        return f'<{_EMOTION_CHAN}:emotion emoji={quoteattr(emoji)}/>{spoken}'


    def _spoken(self, phrase: str) -> str:
        """垫话发声文本: 静默态包 <say> (否则被 __content__ 静默吞掉, 用户听不到);
        原语义(设 "0")裸文本直发, 保持既有发声路径。"""
        if not phrase:
            return ""
        if _SILENT_BARE_TEXT:
            return f"<say>{escape(phrase)}</say>"
        return escape(phrase)

    def _fallback(self) -> str:
        fillers = self._conf().fallback_fillers
        return self._spoken(self._pick_no_repeat("fallback", fillers))

    def _pick_no_repeat(self, key: str, pool: list) -> str:
        """从 pool 随机取一个,排除该 key 上次取到的值(池仅剩它自己时不排除)。"""
        if not pool:
            return ""
        last = self._last_picks.get(key)
        candidates = [x for x in pool if x != last] or pool
        choice = random.choice(candidates)
        self._last_picks[key] = choice
        return choice
