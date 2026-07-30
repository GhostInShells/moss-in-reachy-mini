"""反应桶细桶→生产桶/二维标签的映射表。

标注数据本体已迁 configs/hearing/reaction_entries.csv(2026-07-30,
stella-classifier feature):CSV 是项目唯一反应分类标注源,兼 Stella
匹配库与 qwen/stella 共用评测集,原 EVAL_SET 退役。本文件只保留映射表:
细桶标注保留语气分辨力,跑分时归一到目标粒度再比对——生产桶若改粒度,
同步改这里的映射即可,标注集本身不动。
"""
from __future__ import annotations

__all__ = [
    "C7_MAP",
    "to_production_label",
    "TYPE_MAP",
    "EMOTION_MAP",
    "to_type_label",
    "to_emotion_label",
    "FINE_LABELS",
]

# 23 细桶 → 生产 7 桶(DO/ASK/POS/NEG/EVAL/WOW/SOCIAL,2026-07-23 WORK 拆 DO+ASK,加 EVAL 认知表态)。
C7_MAP = {
    "THINK": "ASK", "CHECK": "ASK", "ACK": "DO",
    "HAPPY": "POS", "EXCITED": "POS", "PROUD": "POS", "RELIEF": "POS",
    "LOVING": "POS", "SHY": "POS", "GRATEFUL": "POS", "PLAYFUL": "POS",
    "SAD": "NEG", "STRESS": "NEG", "TIRED": "NEG",
    "RESIGNED": "NEG", "WORRY": "NEG", "CALM": "NEG",
    "SURPRISE": "WOW", "CURIOUS": "WOW",
    "AGREE": "EVAL",
    "GREET": "SOCIAL", "UNSURE": "SOCIAL", "ATTENTIVE": "SOCIAL",
}


def to_production_label(fine: str) -> str:
    """细桶标签 → 当前生产桶标签(未映射的原样返回)。"""
    return C7_MAP.get(fine, fine)


# 23 细桶列表(用于 23-bucket 1D eval 模式)。
FINE_LABELS = sorted(C7_MAP.keys())

# 23 细桶 → 二维 TYPE 标签(4 类: INQUIRY/DIRECTIVE/SHARING/SOCIAL)。
TYPE_MAP = {
    "THINK": "INQUIRY", "CHECK": "INQUIRY",
    "ACK": "DIRECTIVE",
    "HAPPY": "SHARING", "EXCITED": "SHARING", "PROUD": "SHARING",
    "RELIEF": "SHARING", "LOVING": "SHARING", "SHY": "SHARING",
    "GRATEFUL": "SHARING", "PLAYFUL": "SHARING",
    "SAD": "SHARING", "STRESS": "SHARING", "TIRED": "SHARING",
    "RESIGNED": "SHARING", "WORRY": "SHARING", "CALM": "SHARING",
    "SURPRISE": "SHARING", "CURIOUS": "SHARING",
    "GREET": "SOCIAL", "AGREE": "SOCIAL",
    "UNSURE": "SOCIAL", "ATTENTIVE": "SOCIAL",
}

# 23 细桶 → 二维 EMOTION 标签(4 类: POS/NEG/NEUTRAL/SURPRISED)。
EMOTION_MAP = {
    "THINK": "NEUTRAL", "CHECK": "NEUTRAL", "ACK": "NEUTRAL",
    "HAPPY": "POS", "EXCITED": "POS", "PROUD": "POS",
    "RELIEF": "POS", "LOVING": "POS", "SHY": "POS",
    "GRATEFUL": "POS", "PLAYFUL": "POS",
    "SAD": "NEG", "STRESS": "NEG", "TIRED": "NEG",
    "RESIGNED": "NEG", "WORRY": "NEG", "CALM": "NEG",
    "SURPRISE": "SURPRISED", "CURIOUS": "SURPRISED",
    "GREET": "NEUTRAL", "AGREE": "NEUTRAL",
    "UNSURE": "NEUTRAL", "ATTENTIVE": "NEUTRAL",
}


def to_type_label(fine: str) -> str:
    return TYPE_MAP.get(fine, fine)


def to_emotion_label(fine: str) -> str:
    return EMOTION_MAP.get(fine, fine)



