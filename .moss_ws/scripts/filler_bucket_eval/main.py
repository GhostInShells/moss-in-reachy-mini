"""反应桶评测:带标注测试集 → 活 policy 层分类 → 准确率/混淆对/延迟报告。

评的永远是**活代码**(design/reaction-policy.md §5 结论④):
- 桶定义读实盘 configs/hearing/reaction_buckets.yml(经 ConfigStore,不碰绝对路径);
- 分类器用 framework 里的 QwenReactionClassifier(与生产同一实现/prompt/参数);
- 标注集口语化、无标点,模拟 ASR final 文本;部分样本刻意落易混桶边界暴露混淆对。

标注按 23 细桶打标,跑分时按 C5_MAP 归一到当前生产桶再比对——生产桶若改粒度,
只同步这里的映射。裁决标准 = 准确率 × p50/p90 延迟,改桶/换模型前先跑,别凭感觉。

用法:moss script run filler_bucket_eval
环境变量沿用 nucleus:FILLER_OLLAMA_URL / FILLER_QWEN_MODEL。
"""
import asyncio
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from ghoshell_moss.contracts import LocalWorkspace
from ghoshell_moss.contracts.configs import YamlConfigStore

from framework.hearing.policy.config import ReactionBucketsConfig
from framework.hearing.policy.reaction.qwen_ollama import QwenReactionClassifier

from dataset import C5_MAP, EVAL_SET, to_production_label

# .moss_ws/scripts/filler_bucket_eval/main.py → 上溯 3 层到 .moss_ws。
_MOSS_WS = Path(__file__).resolve().parents[2]
MODEL = os.environ.get("FILLER_QWEN_MODEL", "qwen2.5:1.5b")
# eval 要量的是分类器质量本身,不是 0.6s 生产超时闸;给足超时,延迟单独成轴报。
_EVAL_TIMEOUT = 20.0


def _live_buckets() -> dict:
    """从实盘 reaction_buckets.yml 读当前生产桶(经 ConfigStore,评活数据)。"""
    ws = LocalWorkspace(str(_MOSS_WS))
    store = YamlConfigStore(ws.configs())
    return store.get(ReactionBucketsConfig).buckets


async def main() -> int:
    buckets = _live_buckets()
    prod_labels = set(buckets.keys())
    # 归一映射的目标桶必须都在实盘桶里,否则期望标签永远判不中——早报错好过跑完困惑。
    mapped = {to_production_label(f) for f in {e for _, e in EVAL_SET}}
    unknown = mapped - prod_labels
    if unknown:
        print(
            f"[warn] 归一后的期望桶 {sorted(unknown)} 不在实盘桶 {sorted(prod_labels)} 中;"
            f"C5_MAP 与 reaction_buckets.yml 的桶粒度已脱节,请同步。",
            file=sys.stderr,
        )

    clf = QwenReactionClassifier(model=MODEL, timeout=_EVAL_TIMEOUT)
    await clf.warmup()

    per_bucket = defaultdict(lambda: [0, 0])  # expected -> [correct, total]
    confusions = Counter()
    latencies = []
    errors = []

    for text, expected_fine in EVAL_SET:
        expected = to_production_label(expected_fine)
        t0 = time.monotonic()
        got = await clf.classify(text, buckets)
        latency = time.monotonic() - t0
        latencies.append(latency)

        ok = got == expected
        per_bucket[expected][1] += 1
        if ok:
            per_bucket[expected][0] += 1
        else:
            confusions[(expected, got or "<none>")] += 1
            errors.append((text, expected, got or "<none>"))
        mark = "  " if ok else "✗ "
        print(f"{mark}{expected:<8} → {(got or '<none>'):<8} {latency*1000:6.0f}ms  {text}")

    total = len(EVAL_SET)
    correct = sum(c for c, _ in per_bucket.values())
    print("\n===== 总体 =====")
    print(f"model={MODEL}  buckets={sorted(prod_labels)}")
    print(f"acc={correct}/{total} = {correct/total:.1%}")
    lat = sorted(latencies)
    print(
        f"latency p50={lat[len(lat)//2]*1000:.0f}ms "
        f"p90={lat[int(len(lat)*0.9)]*1000:.0f}ms "
        f"max={lat[-1]*1000:.0f}ms  (生产硬超时 0.6s,超时即回退模板)"
    )

    print("\n===== 分桶 =====")
    for code in sorted(prod_labels):
        c, t = per_bucket[code]
        if t:
            print(f"{code:<8} {c}/{t}")

    if confusions:
        print("\n===== 混淆对 (期望→实际 ×次数) =====")
        for (exp, got), n in confusions.most_common():
            print(f"{exp:>8} → {got:<8} ×{n}")

    if errors:
        print("\n===== 错例 =====")
        for text, exp, got in errors:
            print(f"[{exp}→{got}] {text}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
