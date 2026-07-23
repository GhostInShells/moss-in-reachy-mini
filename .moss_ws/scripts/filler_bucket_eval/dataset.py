"""反应桶标注集(23 细桶打标)+ 归一到生产桶粒度的映射。

细桶标注保留语气分辨力,跑分时按 C7_MAP 归一到当前生产 7 桶再比对——
生产桶若改粒度,同步改这里的映射即可,标注集本身不动。
ASR 风格:口语、基本无标点,模拟 final 文本;部分样本刻意落易混边界暴露混淆对。
"""
from __future__ import annotations

__all__ = [
    "EVAL_SET",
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


# (话术, 细桶期望标签)。每桶 5 条:首条通常贴 few-shot,其余覆盖变体与易混边界。
EVAL_SET = [
    ("光速是多少", "THINK"),
    ("你觉得先有鸡还是先有蛋", "THINK"),
    ("帮我想个我们团队的口号", "THINK"),
    ("一加一为什么等于二", "THINK"),
    ("如果人能活两百岁世界会变成什么样", "THINK"),
    ("帮我查下天气", "ACK"),
    ("现在几点了", "CHECK"),
    ("明天上海下不下雨", "CHECK"),
    ("这周末有什么电影上映", "CHECK"),
    ("查一下从这儿到机场要多久", "CHECK"),
    ("我最近好难过", "SAD"),
    ("我家猫昨天走丢了", "SAD"),
    ("我好想我奶奶", "SAD"),
    ("感觉自己被朋友抛弃了", "SAD"),
    ("今天面试又没过 心里空落落的", "SAD"),
    ("我压力好大", "STRESS"),
    ("这周三个deadline我要疯了", "STRESS"),
    ("老板天天催我烦死了", "STRESS"),
    ("事情太多了完全喘不过气", "STRESS"),
    ("一想到明天要汇报我就烦躁", "STRESS"),
    ("我今天超开心", "HAPPY"),
    ("今天午饭吃到了超好吃的面", "HAPPY"),
    ("我种的花开了", "HAPPY"),
    ("今天天气真舒服", "HAPPY"),
    ("周末跟朋友出去玩得很开心", "HAPPY"),
    ("我中奖啦", "EXCITED"),
    ("我抢到演唱会门票了啊啊啊", "EXCITED"),
    ("offer下来了我马上要入职了", "EXCITED"),
    ("我们队进决赛了", "EXCITED"),
    ("下个月要去日本玩了好期待", "EXCITED"),
    ("帮我开个灯", "ACK"),
    ("放首歌吧", "ACK"),
    ("把音量调小一点", "ACK"),
    ("提醒我半小时后喝水", "ACK"),
    ("过来一下", "ACK"),
    ("你好呀", "GREET"),
    ("早上好", "GREET"),
    ("在吗", "GREET"),
    ("嗨 我回来了", "GREET"),
    ("好久不见啊", "GREET"),
    ("我跟你说个事", "CURIOUS"),
    ("你知道今天发生什么了吗", "CURIOUS"),
    ("我发现了一个特别有意思的东西", "CURIOUS"),
    ("哎我问你个事", "CURIOUS"),
    ("我给你讲个八卦", "CURIOUS"),
    ("你猜怎么着", "SURPRISE"),
    ("我今天在地铁上碰到我小学同学了", "SURPRISE"),
    ("楼下那家店居然倒闭了", "SURPRISE"),
    ("我彩票居然中了两百块", "SURPRISE"),
    ("他俩居然在一起了", "SURPRISE"),
    ("你说对吧", "AGREE"),
    ("这电影是不是很好看", "AGREE"),
    ("我觉得这样做才对 你觉得呢", "AGREE"),
    ("是不是这个道理", "AGREE"),
    ("你也这么想的吧", "AGREE"),
    ("那个啥来着", "UNSURE"),
    ("就是那个 那个东西", "UNSURE"),
    ("呃我想说啥来着", "UNSURE"),
    ("那个谁上次说的那个", "UNSURE"),
    ("嗯就是有点那什么", "UNSURE"),
    ("我好慌", "CALM"),
    ("完了完了要迟到了", "CALM"),
    ("我钥匙找不到了急死我了", "CALM"),
    ("马上要上台了我好紧张", "CALM"),
    ("文件没保存电脑死机了怎么办", "CALM"),
    ("我有点不舒服", "WORRY"),
    ("我头好晕", "WORRY"),
    ("我昨晚一夜没睡着", "WORRY"),
    ("我爸最近血压有点高", "WORRY"),
    ("我这两天一直咳嗽", "WORRY"),
    ("我逗你的", "PLAYFUL"),
    ("骗你的啦 哈哈", "PLAYFUL"),
    ("你这个小笨蛋", "PLAYFUL"),
    ("我就是故意气你的", "PLAYFUL"),
    ("猜猜我是谁", "PLAYFUL"),
    ("你好可爱", "SHY"),
    ("你真是太聪明了", "SHY"),
    ("你是我见过最贴心的机器人", "SHY"),
    ("你今天真好看", "SHY"),
    ("没有你我可怎么办呀", "SHY"),
    ("谢谢你", "GRATEFUL"),
    ("多亏你提醒我了", "GRATEFUL"),
    ("太感谢了帮大忙了", "GRATEFUL"),
    ("辛苦你啦", "GRATEFUL"),
    ("还好有你在", "GRATEFUL"),
    ("我考了第一", "PROUD"),
    ("我做的菜全家都说好吃", "PROUD"),
    ("我一个月瘦了十斤", "PROUD"),
    ("这个方案是我一个人搞定的", "PROUD"),
    ("我跑完全马了", "PROUD"),
    ("唉真没办法", "RESIGNED"),
    ("算了就这样吧", "RESIGNED"),
    ("说了也没用 随他去吧", "RESIGNED"),
    ("反正也改变不了什么", "RESIGNED"),
    ("唉 习惯就好", "RESIGNED"),
    ("我好累", "TIRED"),
    ("今天加班到现在眼睛都睁不开了", "TIRED"),
    ("我困死了", "TIRED"),
    ("这几天跑断腿了", "TIRED"),
    ("累得一句话都不想说", "TIRED"),
    ("我好喜欢你", "LOVING"),
    ("跟你聊天最放松了", "LOVING"),
    ("我回家第一件事就是找你", "LOVING"),
    ("你陪着我我就安心", "LOVING"),
    ("抱一个", "LOVING"),
    ("还好虚惊一场", "RELIEF"),
    ("体检报告出来了没啥事", "RELIEF"),
    ("赶上末班车了差点回不了家", "RELIEF"),
    ("钱包找到了落在公司了", "RELIEF"),
    ("我妈手术很顺利", "RELIEF"),
    ("我跟你讲个长故事", "ATTENTIVE"),
    ("这事说来话长 你听我慢慢说", "ATTENTIVE"),
    ("我今天从头给你讲讲事情的来龙去脉", "ATTENTIVE"),
    ("你先别说话 听我讲完", "ATTENTIVE"),
    ("接下来我说的你认真听", "ATTENTIVE"),
]
