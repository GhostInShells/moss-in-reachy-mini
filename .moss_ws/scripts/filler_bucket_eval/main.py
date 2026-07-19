"""垫话意图桶评测: 带标注测试集 → Ollama 分类 → 准确率/混淆对/延迟报告。

- prompt 直接 import 自 framework.mindflow.filler_audio_nucleus(评的永远是活代码);
- 调用参数与 _qwen_call 完全一致(temperature=0, num_predict=8, keep_alive);
- 测试集口语化、无标点, 模拟 ASR final 文本;
- 部分样本刻意落在易混桶边界(SAD/STRESS/RESIGNED/TIRED 等), 用于暴露混淆对。

用法: moss script run filler_bucket_eval
"""
import json
import os
import sys
import time
import urllib.request
from collections import Counter, defaultdict

from framework.mindflow.filler_audio_nucleus import (
    FILLER_BUCKETS,
    _build_classify_system,
)

OLLAMA_URL = os.environ.get("FILLER_OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL = os.environ.get("FILLER_QWEN_MODEL", "qwen2.5:1.5b")

# 方案选择: FILLER_EVAL_SCHEME = fine | c9 | c5 | c4  (默认 fine=生产 23 桶)
# 也兼容旧的 FILLER_EVAL_COARSE=1 → c9。
_SCHEME = os.environ.get("FILLER_EVAL_SCHEME", "").strip().lower()
if not _SCHEME:
    _SCHEME = "c9" if os.environ.get("FILLER_EVAL_COARSE", "0").strip() not in ("0", "", "false", "no") else "fine"

# --- c9: 9 大桶 (语气可辨的最细粒度) ---
C9_MAP = {
    "THINK": "THINK", "CHECK": "CHECK", "ACK": "DO", "GREET": "GREET",
    "HAPPY": "CHEER", "EXCITED": "CHEER", "PROUD": "CHEER", "RELIEF": "CHEER",
    "SAD": "COMFORT", "STRESS": "COMFORT", "TIRED": "COMFORT",
    "RESIGNED": "COMFORT", "WORRY": "COMFORT", "CALM": "COMFORT",
    "SURPRISE": "WOW", "CURIOUS": "WOW",
    "SHY": "WARM", "LOVING": "WARM", "GRATEFUL": "WARM", "PLAYFUL": "WARM",
    "AGREE": "LISTEN", "UNSURE": "LISTEN", "ATTENTIVE": "LISTEN",
}
C9_BUCKETS = {
    "THINK":   {"desc": "问了个要动脑想一想才能答的问题(知识、看法、出主意)", "egs": ["光速是多少", "你觉得先有鸡还是先有蛋", "帮我想个口号"]},
    "CHECK":   {"desc": "让你去查一个此刻不知道的外部信息(天气/时间/价格/路线/查东西)", "egs": ["帮我查下天气", "现在几点了", "查下到机场要多久"]},
    "DO":      {"desc": "让你直接做一件事的指令(开灯/放歌/调音量/提醒/过来)", "egs": ["帮我开个灯", "放首歌吧", "把音量调小一点"]},
    "GREET":   {"desc": "打招呼、寒暄、问在不在", "egs": ["你好呀", "早上好", "在吗"]},
    "CHEER":   {"desc": "在分享开心/兴奋/得意/松口气的好事,想被一起高兴", "egs": ["我今天超开心", "我中奖啦", "我考了第一", "还好虚惊一场"]},
    "COMFORT": {"desc": "在诉说难过/压力/累/无奈/担心/慌乱这类不好受,想被安慰", "egs": ["我最近好难过", "我压力好大", "我好累", "我有点不舒服", "我好慌"]},
    "WOW":     {"desc": "说了件出乎意料或勾起好奇的事,想让你接着往下听", "egs": ["你猜怎么着", "我跟你说个事", "楼下那家店居然倒闭了"]},
    "WARM":    {"desc": "在夸你/亲昵/表达喜欢/道谢/调侃,是撒娇亲近的话", "egs": ["你好可爱", "我好喜欢你", "谢谢你", "我逗你的"]},
    "LISTEN":  {"desc": "在征求附和、没说清、或要你认真听一段(附和/含糊/开场)", "egs": ["你说对吧", "那个啥来着", "我跟你讲个长故事"]},
}

# --- c5: 5 大桶 (任务/正向/负向/惊奇/社交) — 1.5b 友好 ---
C5_MAP = {
    "THINK": "WORK", "CHECK": "WORK", "ACK": "WORK",
    "HAPPY": "POS", "EXCITED": "POS", "PROUD": "POS", "RELIEF": "POS",
    "LOVING": "POS", "SHY": "POS", "GRATEFUL": "POS", "PLAYFUL": "POS",
    "SAD": "NEG", "STRESS": "NEG", "TIRED": "NEG",
    "RESIGNED": "NEG", "WORRY": "NEG", "CALM": "NEG",
    "SURPRISE": "WOW", "CURIOUS": "WOW",
    "GREET": "SOCIAL", "AGREE": "SOCIAL", "UNSURE": "SOCIAL", "ATTENTIVE": "SOCIAL",
}
C5_BUCKETS = {
    "WORK":   {"desc": "要你去做一件事:回答问题、查信息、或执行指令(祈使句或疑问句)。注意:用户只是在陈述自己的经历/成就/心情、没有要你做什么,就不是 WORK", "egs": ["光速是多少", "帮我查下天气", "帮我开个灯", "现在几点了"]},
    "POS":    {"desc": "在分享/表达开心的正面情绪或好事,哪怕是陈述句(考好了/中奖/得意/喜欢你/害羞/道谢/调侃/松口气)", "egs": ["我今天超开心", "我考了第一", "我抢到演唱会门票了", "我好喜欢你", "谢谢你", "还好虚惊一场"]},
    "NEG":    {"desc": "在表达难受的负面情绪,想被安慰:难过/压力大/累/无奈/担心/慌乱", "egs": ["我最近好难过", "我压力好大", "我好累", "我有点不舒服", "我好慌"]},
    "WOW":    {"desc": "说了件出乎意料或勾起好奇的事,想让你惊讶或接着听", "egs": ["你猜怎么着", "楼下那家店居然倒闭了", "我跟你说个事"]},
    "SOCIAL": {"desc": "社交互动:打招呼寒暄、征求附和、没说清、或要你认真听一段", "egs": ["你好呀", "你说对吧", "那个啥来着", "我跟你讲个长故事"]},
}

# --- c4: 4 大桶 (c5 去掉 WOW, 并入 SOCIAL) ---
C4_MAP = dict(C5_MAP)
for k, v in C4_MAP.items():
    if v == "WOW":
        C4_MAP[k] = "SOCIAL"
C4_BUCKETS = {
    "WORK":   C5_BUCKETS["WORK"],
    "POS":    C5_BUCKETS["POS"],
    "NEG":    C5_BUCKETS["NEG"],
    "SOCIAL": {"desc": "社交互动:打招呼、征求附和、没说清、要你认真听、或说件出乎意料的事", "egs": ["你好呀", "你说对吧", "那个啥来着", "你猜怎么着"]},
}


def _build_system(buckets: dict) -> str:
    head = (
        "你是意图分类器。判断用户这句话最贴近下面哪一类,"
        "只输出那个大写 CODE(例如 WORK),别的什么都不要输出。\n"
        "判的是用户想要什么回应,不是句子里冒出了哪个词 —— "
        "只是提到天气/时间却没在问、没在让你做,就不算查询或指令。\n"
    )
    defs = "\n".join(f"{code} = {b['desc']}" for code, b in buckets.items())
    shots = "\n".join(f"{eg} → {code}" for code, b in buckets.items() for eg in b["egs"])
    return head + defs + "\n例子:\n" + shots + "\n"


_SCHEMES = {
    "c9": (C9_BUCKETS, C9_MAP),
    "c5": (C5_BUCKETS, C5_MAP),
    "c4": (C4_BUCKETS, C4_MAP),
}
if _SCHEME == "fine":
    # fine = 评测生产活代码 (filler_audio_nucleus 的 prompt 与桶)。
    # 生产桶已是 5 大桶 (2026-07-16), 测试集的 23 细桶期望标签用 C5_MAP 归一后比对;
    # 若生产桶再改粒度, 这里的映射要同步。
    SYSTEM = _build_classify_system()
    LABELS = list(FILLER_BUCKETS.keys())
    MAP = lambda x: C5_MAP.get(x, x)
else:
    _buckets, _map = _SCHEMES[_SCHEME]
    SYSTEM = _build_system(_buckets)
    LABELS = list(_buckets.keys())
    MAP = lambda x: _map.get(x, x)

# 标注测试集: (话术, 期望桶)。ASR 风格: 口语、基本无标点。
# 每桶 5 条左右; 首条通常贴 few-shot, 其余覆盖变体与易混边界。
EVAL_SET = [
    # THINK — 要动脑的问题
    ("光速是多少", "THINK"),
    ("你觉得先有鸡还是先有蛋", "THINK"),
    ("帮我想个我们团队的口号", "THINK"),
    ("一加一为什么等于二", "THINK"),
    ("如果人能活两百岁世界会变成什么样", "THINK"),
    # CHECK — 查外部信息
    ("帮我查下天气", "CHECK"),
    ("现在几点了", "CHECK"),
    ("明天上海下不下雨", "CHECK"),
    ("这周末有什么电影上映", "CHECK"),
    ("查一下从这儿到机场要多久", "CHECK"),
    # SAD — 难过低落
    ("我最近好难过", "SAD"),
    ("我家猫昨天走丢了", "SAD"),
    ("我好想我奶奶", "SAD"),
    ("感觉自己被朋友抛弃了", "SAD"),
    ("今天面试又没过 心里空落落的", "SAD"),
    # STRESS — 压力烦躁
    ("我压力好大", "STRESS"),
    ("这周三个deadline我要疯了", "STRESS"),
    ("老板天天催我烦死了", "STRESS"),
    ("事情太多了完全喘不过气", "STRESS"),
    ("一想到明天要汇报我就烦躁", "STRESS"),
    # HAPPY — 分享好事
    ("我今天超开心", "HAPPY"),
    ("今天午饭吃到了超好吃的面", "HAPPY"),
    ("我种的花开了", "HAPPY"),
    ("今天天气真舒服", "HAPPY"),
    ("周末跟朋友出去玩得很开心", "HAPPY"),
    # EXCITED — 非常兴奋
    ("我中奖啦", "EXCITED"),
    ("我抢到演唱会门票了啊啊啊", "EXCITED"),
    ("offer下来了我马上要入职了", "EXCITED"),
    ("我们队进决赛了", "EXCITED"),
    ("下个月要去日本玩了好期待", "EXCITED"),
    # ACK — 简单指令
    ("帮我开个灯", "ACK"),
    ("放首歌吧", "ACK"),
    ("把音量调小一点", "ACK"),
    ("提醒我半小时后喝水", "ACK"),
    ("过来一下", "ACK"),
    # GREET — 打招呼
    ("你好呀", "GREET"),
    ("早上好", "GREET"),
    ("在吗", "GREET"),
    ("嗨 我回来了", "GREET"),
    ("好久不见啊", "GREET"),
    # CURIOUS — 勾起好奇往下讲
    ("我跟你说个事", "CURIOUS"),
    ("你知道今天发生什么了吗", "CURIOUS"),
    ("我发现了一个特别有意思的东西", "CURIOUS"),
    ("哎我问你个事", "CURIOUS"),
    ("我给你讲个八卦", "CURIOUS"),
    # SURPRISE — 出乎意料
    ("你猜怎么着", "SURPRISE"),
    ("我今天在地铁上碰到我小学同学了", "SURPRISE"),
    ("楼下那家店居然倒闭了", "SURPRISE"),
    ("我彩票居然中了两百块", "SURPRISE"),
    ("他俩居然在一起了", "SURPRISE"),
    # AGREE — 征求附和
    ("你说对吧", "AGREE"),
    ("这电影是不是很好看", "AGREE"),
    ("我觉得这样做才对 你觉得呢", "AGREE"),
    ("是不是这个道理", "AGREE"),
    ("你也这么想的吧", "AGREE"),
    # UNSURE — 含糊没说清
    ("那个啥来着", "UNSURE"),
    ("就是那个 那个东西", "UNSURE"),
    ("呃我想说啥来着", "UNSURE"),
    ("那个谁上次说的那个", "UNSURE"),
    ("嗯就是有点那什么", "UNSURE"),
    # CALM — 慌乱需要安抚
    ("我好慌", "CALM"),
    ("完了完了要迟到了", "CALM"),
    ("我钥匙找不到了急死我了", "CALM"),
    ("马上要上台了我好紧张", "CALM"),
    ("文件没保存电脑死机了怎么办", "CALM"),
    # WORRY — 让人担心的事
    ("我有点不舒服", "WORRY"),
    ("我头好晕", "WORRY"),
    ("我昨晚一夜没睡着", "WORRY"),
    ("我爸最近血压有点高", "WORRY"),
    ("我这两天一直咳嗽", "WORRY"),
    # PLAYFUL — 开玩笑调侃
    ("我逗你的", "PLAYFUL"),
    ("骗你的啦 哈哈", "PLAYFUL"),
    ("你这个小笨蛋", "PLAYFUL"),
    ("我就是故意气你的", "PLAYFUL"),
    ("猜猜我是谁", "PLAYFUL"),
    # SHY — 被夸/亲昵到害羞
    ("你好可爱", "SHY"),
    ("你真是太聪明了", "SHY"),
    ("你是我见过最贴心的机器人", "SHY"),
    ("你今天真好看", "SHY"),
    ("没有你我可怎么办呀", "SHY"),
    # GRATEFUL — 道谢
    ("谢谢你", "GRATEFUL"),
    ("多亏你提醒我了", "GRATEFUL"),
    ("太感谢了帮大忙了", "GRATEFUL"),
    ("辛苦你啦", "GRATEFUL"),
    ("还好有你在", "GRATEFUL"),
    # PROUD — 炫耀成果
    ("我考了第一", "PROUD"),
    ("我做的菜全家都说好吃", "PROUD"),
    ("我一个月瘦了十斤", "PROUD"),
    ("这个方案是我一个人搞定的", "PROUD"),
    ("我跑完全马了", "PROUD"),
    # RESIGNED — 无奈认了
    ("唉真没办法", "RESIGNED"),
    ("算了就这样吧", "RESIGNED"),
    ("说了也没用 随他去吧", "RESIGNED"),
    ("反正也改变不了什么", "RESIGNED"),
    ("唉 习惯就好", "RESIGNED"),
    # TIRED — 累了困了
    ("我好累", "TIRED"),
    ("今天加班到现在眼睛都睁不开了", "TIRED"),
    ("我困死了", "TIRED"),
    ("这几天跑断腿了", "TIRED"),
    ("累得一句话都不想说", "TIRED"),
    # LOVING — 表达喜欢亲近
    ("我好喜欢你", "LOVING"),
    ("跟你聊天最放松了", "LOVING"),
    ("我回家第一件事就是找你", "LOVING"),
    ("你陪着我我就安心", "LOVING"),
    ("抱一个", "LOVING"),
    # RELIEF — 虚惊一场
    ("还好虚惊一场", "RELIEF"),
    ("体检报告出来了没啥事", "RELIEF"),
    ("赶上末班车了差点回不了家", "RELIEF"),
    ("钱包找到了落在公司了", "RELIEF"),
    ("我妈手术很顺利", "RELIEF"),
    # ATTENTIVE — 要开始长叙述
    ("我跟你讲个长故事", "ATTENTIVE"),
    ("这事说来话长 你听我慢慢说", "ATTENTIVE"),
    ("我今天从头给你讲讲事情的来龙去脉", "ATTENTIVE"),
    ("你先别说话 听我讲完", "ATTENTIVE"),
    ("接下来我说的你认真听", "ATTENTIVE"),
]


def classify(text: str, timeout: float = 10.0) -> tuple:
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "keep_alive": "30m",
        "options": {"num_predict": 8, "temperature": 0.0},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    latency = time.monotonic() - t0
    raw = data.get("message", {}).get("content", "")
    up = (raw or "").upper()
    # 与 _parse_bucket 同逻辑, 但按最先出现位置取, 避免子串巧合
    hit, pos = None, len(up) + 1
    for code in LABELS:
        p = up.find(code)
        if p != -1 and p < pos:
            hit, pos = code, p
    return hit, raw.strip(), latency


def main():
    # 预热
    classify("你好", timeout=60.0)

    per_bucket = defaultdict(lambda: [0, 0])  # expected -> [correct, total]
    confusions = Counter()
    latencies = []
    errors = []

    for text, expected_fine in EVAL_SET:
        expected = MAP(expected_fine)
        try:
            got, raw, latency = classify(text, timeout=20.0)
        except Exception as e:
            got, raw, latency = None, f"<{type(e).__name__}>", 20.0
        latencies.append(latency)
        ok = got == expected
        per_bucket[expected][1] += 1
        if ok:
            per_bucket[expected][0] += 1
        else:
            confusions[(expected, got or f"<{raw[:12]}>")] += 1
            errors.append((text, expected, got or raw[:20]))
        mark = "  " if ok else "✗ "
        print(f"{mark}{expected:<10} → {got or raw[:20]:<10} {latency*1000:6.0f}ms  {text}")

    total = len(EVAL_SET)
    correct = sum(c for c, _ in per_bucket.values())
    mode = f"{_SCHEME}({len(LABELS)}桶)"
    print("\n===== 总体 =====")
    print(f"mode={mode}  model={MODEL}  acc={correct}/{total} = {correct/total:.1%}")
    lat_sorted = sorted(latencies)
    print(
        f"latency p50={lat_sorted[len(lat_sorted)//2]*1000:.0f}ms "
        f"p90={lat_sorted[int(len(lat_sorted)*0.9)]*1000:.0f}ms "
        f"max={lat_sorted[-1]*1000:.0f}ms (nucleus 硬超时 0.6s)"
    )

    print("\n===== 分桶 =====")
    for code in LABELS:
        c, t = per_bucket[code]
        if t:
            print(f"{code:<10} {c}/{t}")

    if confusions:
        print("\n===== 混淆对 (期望→实际 ×次数) =====")
        for (exp, got), n in confusions.most_common():
            print(f"{exp:>10} → {got:<12} ×{n}")

    if errors:
        print("\n===== 错例 =====")
        for text, exp, got in errors:
            print(f"[{exp}→{got}] {text}")


if __name__ == "__main__":
    sys.exit(main())
