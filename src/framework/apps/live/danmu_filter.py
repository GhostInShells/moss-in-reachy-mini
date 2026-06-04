"""弹幕过滤器 — 去噪、去重聚合、硬上限，支持军师团和普通聊天两种模式。

军师团模式（advisor）：只取 chat 类型弹幕，语义去重合并计数，输出「×N人建议：xxx」格式。
普通聊天模式（chat）：全事件类型，轻量去噪，自然语言输出。
"""
import enum
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List, Optional

from framework.apps.live.douyin_live import DouyinLiveEvent, DouyinLiveEventType


class DanmuFilterMode(enum.Enum):
    ADVISOR = "advisor"  # 军师团：只要 chat，去重聚合，军师团报告格式
    CHAT = "chat"        # 聊天：全事件类型，轻量去噪，自然语言


# 短反应词正则：纯 emoji、短数字、无意义单句
_SHORT_REACTION_RE = re.compile(
    r"^("
    r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    r"\U0001F1E0-\U0001F1FF☀-⛿✀-➿︀-️"
    r"\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF"
    r"‍‌⃣⌚-⌛⌨⏏⏩-⏳"
    r"⏸-⏺Ⓜ▪-▫▶◀◻-◾"
    r"]+|"
    r"[0-9]+|"
    r"6+|"
    r"哈+|"
    r"呵+|"
    r"嘿+|"
    r"嘻嘻+|"
    r"嘿嘿+|"
    r"哦+|"
    r"嗯+|"
    r"啊+|"
    r"哇+|"
    r"唉+|"
    r"哎+|"
    r"呀+|"
    r"草+|"
    r"艹+|"
    r"靠+|"
    r"a+w+s+l+|"
    r"w+o+w+|"
    r"6+6+6+|"
    r"c+6+|"
    r"n+b+|"
    r"t+u+t+|"
    r"g+g+|"
    r"x+d+|"
    r"l+o+l+|"
    r"t+c+l+|"
    r"y+y+d+s+|"
    r"d+i+a+o+|"
    r"z+u+i+l+e+|"
    r"b+r+o+|"
    r"[/?？!！。，,.… ]+"
    r")$",
    re.IGNORECASE,
)


def _is_noise(content: str) -> bool:
    """判断是否为噪音内容（纯表情、短反应词等）。"""
    text = content.strip()
    if not text:
        return True
    if len(text) <= 2:
        return True
    return bool(_SHORT_REACTION_RE.match(text))


def _similarity(a: str, b: str) -> float:
    """计算两条弹幕的文本相似度（0~1）。"""
    return SequenceMatcher(None, a, b).ratio()


@dataclass
class DanmuFilterConfig:
    """弹幕过滤器配置。"""
    mode: DanmuFilterMode = DanmuFilterMode.ADVISOR

    # 去噪
    min_text_length: int = 3                    # 最短信长度，短于此的过滤
    filter_noise: bool = True                    # 是否过滤短反应词/纯 emoji

    # 去重聚合
    dedup_threshold: float = 0.7                 # 相似度阈值，>= 此值视为重复
    dedup_keep_longest: bool = True              # 重复时保留最长的一条作为代表

    # 输出控制
    max_items: int = 5                           # 硬上限，最多输出几条
    include_count: bool = True                   # 是否显示「×N人」计数
    header_template: str = "军师团意见 - 本轮收到 {total} 条"
    footer_template: str = "（其余已过滤）"
    item_template: str = "×{count}人: {text}"


@dataclass
class FilterResult:
    """过滤结果。"""
    total: int                                   # 原始条数
    filtered_noise: int                          # 被过滤的噪音条数
    merged_groups: int                           # 去重后的组数
    output: str                                  # 格式化后的输出文本
    top_items: List[str] = field(default_factory=list)  # 去重后的纯文本列表


class DanmuFilter:
    """弹幕过滤器。

    用法:
        f = DanmuFilter(DanmuFilterConfig(mode=DanmuFilterMode.ADVISOR))
        result = f.filter(events)
        # result.output → 格式化后的军师团文本，可直接嵌入 signal
    """

    def __init__(self, config: Optional[DanmuFilterConfig] = None):
        self.config = config or DanmuFilterConfig()

    def filter(self, events: List[DouyinLiveEvent]) -> FilterResult:
        cfg = self.config
        total = len(events)

        # 1. 按模式筛选事件类型
        if cfg.mode == DanmuFilterMode.ADVISOR:
            events = [e for e in events if e.event_type == DouyinLiveEventType.chat]
        # chat 模式保留全事件类型

        # 2. 去噪
        if cfg.filter_noise:
            kept = []
            noise_count = 0
            for e in events:
                if e.event_type == DouyinLiveEventType.chat and _is_noise(e.content):
                    noise_count += 1
                else:
                    kept.append(e)
            events = kept
        else:
            noise_count = 0

        after_noise = len(events)

        # 3. 提取文本内容
        texts: List[str] = []
        for e in events:
            if e.content and e.content.strip():
                texts.append(e.content.strip())
            elif e.event_type != DouyinLiveEventType.chat:
                # 非 chat 事件用其自然语言描述
                texts.append(e.to_natural())

        if not texts:
            return FilterResult(
                total=total,
                filtered_noise=noise_count,
                merged_groups=0,
                output="",
            )

        # 4. 去重聚合
        merged: Counter[str] = Counter()  # 代表文本 → 计数
        used: List[bool] = [False] * len(texts)

        for i, t in enumerate(texts):
            if used[i]:
                continue
            count = 1
            best = t
            for j in range(i + 1, len(texts)):
                if used[j]:
                    continue
                if _similarity(t, texts[j]) >= cfg.dedup_threshold:
                    used[j] = True
                    count += 1
                    if cfg.dedup_keep_longest and len(texts[j]) > len(best):
                        best = texts[j]
            merged[best] = count

        # 5. 按频率排序 + 硬上限
        sorted_items = merged.most_common(cfg.max_items)
        top_items = [text for text, _ in sorted_items]

        # 6. 格式化输出
        lines = [cfg.header_template.format(total=total)]
        for text, count in sorted_items:
            if cfg.include_count and cfg.mode == DanmuFilterMode.ADVISOR and count > 1:
                lines.append(cfg.item_template.format(count=count, text=text))
            else:
                if cfg.mode == DanmuFilterMode.ADVISOR and count == 1:
                    lines.append(f"×1人: {text}")
                else:
                    lines.append(f"  {text}")

        total_after_merge = sum(count for _, count in sorted_items)
        if total_after_merge < after_noise:
            lines.append(cfg.footer_template)

        return FilterResult(
            total=total,
            filtered_noise=noise_count,
            merged_groups=len(sorted_items),
            output="\n".join(lines),
            top_items=top_items,
        )


def create_advisor_filter(max_items: int = 5) -> DanmuFilter:
    """创建军师团模式过滤器（双 Ghost 直播专用）。"""
    return DanmuFilter(DanmuFilterConfig(
        mode=DanmuFilterMode.ADVISOR,
        max_items=max_items,
        dedup_threshold=0.7,
        filter_noise=True,
        include_count=True,
    ))


def create_chat_filter(max_items: int = 10) -> DanmuFilter:
    """创建聊天模式过滤器（普通单机直播用）。"""
    return DanmuFilter(DanmuFilterConfig(
        mode=DanmuFilterMode.CHAT,
        max_items=max_items,
        dedup_threshold=0.9,   # 更高阈值，只在几乎完全相同时才去重
        filter_noise=True,
        include_count=False,
        header_template="直播间最新互动（{total} 条）：",
        footer_template="",
        item_template="  {text}",
    ))
