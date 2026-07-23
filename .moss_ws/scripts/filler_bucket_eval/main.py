"""反应桶评测:带标注测试集 → 活 policy 层分类 → 准确率/混淆对/延迟报告。

支持三种模式:
  --mode 1d-5   5 生产桶(一维,当前默认)
  --mode 1d-23  23 细桶(一维,细粒度对比)
  --mode 2d     二维桶(类型×情绪,倾向方案)
  --mode all    跑全部三种并出对比表

支持模型覆盖:
  --model qwen2.5:1.5b  (默认,读 reaction_classifier.yml)
  --model qwen2.5:3b

用法: moss script run filler_bucket_eval -- --mode all
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ghoshell_moss.contracts import LocalWorkspace
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.core.blueprint.environment import Environment

from framework.mindflow.hearing_nucleus.policy import (
    ReactionBuckets2DConfig,
    ReactionBuckets23Config,
    ReactionBucketsConfig,
    ReactionClassifierConfig,
)
from framework.mindflow.hearing_nucleus.policy.reaction.qwen_ollama import QwenReactionClassifier
from framework.mindflow.hearing_nucleus.policy.reaction.qwen_2d import QwenTwoDimClassifier

from dataset import (
    C7_MAP,
    EMOTION_MAP,
    EVAL_SET,
    TYPE_MAP,
    to_emotion_label,
    to_production_label,
    to_type_label,
)

_EVAL_TIMEOUT = 20.0


def _store() -> YamlConfigStore:
    return YamlConfigStore(LocalWorkspace(Environment.find_workspace_path()).configs())


@dataclass
class EvalResult:
    mode: str
    model: str
    total: int = 0
    correct: int = 0
    latencies: list[float] = field(default_factory=list)
    per_bucket: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    confusions: Counter = field(default_factory=Counter)
    errors: list = field(default_factory=list)


def _print_result(r: EvalResult, buckets: list[str]) -> None:
    print(f"\n{'='*60}")
    print(f"mode={r.mode}  model={r.model}  buckets={buckets}")
    if r.total == 0:
        print("(no data)")
        return
    acc = r.correct / r.total
    lat = sorted(r.latencies)
    p50 = lat[len(lat) // 2] * 1000
    p90 = lat[int(len(lat) * 0.9)] * 1000
    pmax = lat[-1] * 1000
    print(f"acc={r.correct}/{r.total} = {acc:.1%}")
    print(f"latency p50={p50:.0f}ms  p90={p90:.0f}ms  max={pmax:.0f}ms")

    if r.per_bucket:
        print("\n--- 分桶 ---")
        for code in sorted(buckets):
            c, t = r.per_bucket[code]
            if t:
                print(f"  {code:<12} {c}/{t}")

    if r.confusions:
        print("\n--- 混淆对 (期望->实际 x次数) ---")
        for (exp, got), n in r.confusions.most_common():
            print(f"  {exp:>12} -> {got:<12} x{n}")

    if r.errors:
        print(f"\n--- 错例 ({len(r.errors)}条) ---")
        for text, exp, got in r.errors:
            print(f"  [{exp}->{got}] {text}")


async def _run_1d(
    store: YamlConfigStore,
    buckets_config_class: type,
    model: str | None,
    label_map: dict | None,
    mode_name: str,
) -> EvalResult:
    """通用 1D eval: 对每个 utterance 调用 classifier.classify() 比对期望标签。

    :param buckets_config_class: ReactionBucketsConfig 或 ReactionBuckets23Config
    :param label_map: fine→expected_label 映射;None 则直接用 fine label(23 桶模式)
    """
    conf_clf = store.get(ReactionClassifierConfig)
    buckets_conf = store.get(buckets_config_class)
    buckets = buckets_conf.buckets
    prod_labels = sorted(buckets.keys())

    clf = QwenReactionClassifier(
        store, timeout=_EVAL_TIMEOUT, model=model,
    )
    await clf.warmup()

    result = EvalResult(mode=mode_name, model=model or conf_clf.model)

    for text, expected_fine in EVAL_SET:
        expected = label_map(expected_fine) if label_map else expected_fine
        t0 = time.monotonic()
        got = await clf.classify(text, buckets)
        latency = time.monotonic() - t0
        result.latencies.append(latency)
        result.total += 1

        ok = got == expected
        result.per_bucket[expected][1] += 1
        if ok:
            result.per_bucket[expected][0] += 1
            result.correct += 1
        else:
            result.confusions[(expected, got or "<none>")] += 1
            result.errors.append((text, expected, got or "<none>"))
        mark = "  " if ok else "✗ "
        print(f"{mark}{expected:<12} -> {(got or '<none>'):<12} {latency*1000:6.0f}ms  {text}")

    _print_result(result, prod_labels)
    return result


async def _run_2d(
    store: YamlConfigStore, model: str | None
) -> EvalResult:
    """二维 eval: type 准确率 + emotion 准确率 + 联合准确率。"""
    conf_clf = store.get(ReactionClassifierConfig)
    conf_2d = store.get(ReactionBuckets2DConfig)
    type_buckets = conf_2d.type_dim
    emotion_buckets = conf_2d.emotion_dim
    type_labels = sorted(type_buckets.keys())
    emotion_labels = sorted(emotion_buckets.keys())

    clf = QwenTwoDimClassifier(
        store, timeout=_EVAL_TIMEOUT, model=model,
    )
    await clf.warmup()

    result = EvalResult(mode="2d", model=model or conf_clf.model)
    # 2D 用两个维度的独立计数
    result.per_bucket = {}  # override to custom structure
    type_ok = defaultdict(lambda: [0, 0])
    emotion_ok = defaultdict(lambda: [0, 0])
    joint_correct = 0

    for text, expected_fine in EVAL_SET:
        exp_type = to_type_label(expected_fine)
        exp_emotion = to_emotion_label(expected_fine)

        t0 = time.monotonic()
        got_type, got_emotion = await clf.classify_2d(text, type_buckets, emotion_buckets)
        latency = time.monotonic() - t0
        result.latencies.append(latency)
        result.total += 1

        type_hit = got_type == exp_type
        emotion_hit = got_emotion == exp_emotion
        joint = type_hit and emotion_hit

        type_ok[exp_type][1] += 1
        emotion_ok[exp_emotion][1] += 1
        if type_hit:
            type_ok[exp_type][0] += 1
        if emotion_hit:
            emotion_ok[exp_emotion][0] += 1
        if joint:
            joint_correct += 1
            result.correct += 1

        if not (type_hit and emotion_hit):
            result.errors.append((
                text,
                f"{exp_type}/{exp_emotion}",
                f"{got_type or '<none>'}/{got_emotion or '<none>'}",
            ))
        mark = "  " if joint else "✗ "
        print(
            f"{mark}"
            f"T:{exp_type:<10} -> {(got_type or '<none>'):<10} "
            f"E:{exp_emotion:<10} -> {(got_emotion or '<none>'):<10} "
            f"{latency*1000:6.0f}ms  {text}"
        )

    # Print type and emotion dimension results
    print(f"\n{'='*60}")
    print(f"mode=2d  model={model or conf_clf.model}")
    lat = sorted(result.latencies)
    p50 = lat[len(lat) // 2] * 1000
    p90 = lat[int(len(lat) * 0.9)] * 1000
    pmax = lat[-1] * 1000

    type_acc = sum(c for c, _ in type_ok.values()) / result.total
    emotion_acc = sum(c for c, _ in emotion_ok.values()) / result.total
    joint_acc = joint_correct / result.total

    print(f"type_acc={type_acc:.1%}  emotion_acc={emotion_acc:.1%}  joint_acc={joint_acc:.1%}")
    print(f"latency p50={p50:.0f}ms  p90={p90:.0f}ms  max={pmax:.0f}ms")

    print("\n--- 类型维 ---")
    for code in type_labels:
        c, t = type_ok[code]
        if t:
            print(f"  {code:<12} {c}/{t}")
    print("\n--- 情绪维 ---")
    for code in emotion_labels:
        c, t = emotion_ok[code]
        if t:
            print(f"  {code:<12} {c}/{t}")

    if result.errors:
        print(f"\n--- 错例 ({len(result.errors)}条) ---")
        for text, exp, got in result.errors[:20]:
            print(f"  [{exp}->{got}] {text}")
        if len(result.errors) > 20:
            print(f"  ... 还有 {len(result.errors)-20} 条")

    # Store sub-accuracies on result for comparison table
    result._type_acc = type_acc
    result._emotion_acc = emotion_acc
    result._joint_acc = joint_acc
    return result


def _comparison_table(results: list[EvalResult]) -> None:
    """多模式多模型对比表。"""
    print("\n" + "=" * 80)
    print("综合对比")
    print("=" * 80)

    models = sorted(set(r.model for r in results))
    modes = sorted(set(r.mode for r in results), key=lambda m: (
        0 if "1d-7" in m else 1 if "1d-23" in m else 2
    ))

    # Header
    header_cols = ["model"] + modes
    col_w = max(16, (80 - 8) // len(modes))
    header = f"{'model':<8}" + "".join(f"{m:>{col_w}}" for m in modes)
    print(header)
    print("-" * len(header))

    for model in models:
        row = f"{model:<8}"
        for mode in modes:
            r = next((r for r in results if r.mode == mode and r.model == model), None)
            if r is None:
                row += f"{'N/A':>{col_w}}"
            elif mode == "2d":
                ta = getattr(r, "_type_acc", 0)
                ea = getattr(r, "_emotion_acc", 0)
                ja = getattr(r, "_joint_acc", 0)
                row += f"{'T'+format(ta,'.0%')+'/E'+format(ea,'.0%')+'/J'+format(ja,'.0%'):>{col_w}}"
            else:
                acc = r.correct / r.total if r.total else 0
                lat = sorted(r.latencies)
                p50 = lat[len(lat)//2]*1000 if lat else 0
                row += f"{acc:.1%} p50={p50:.0f}ms".rjust(col_w)
        print(row)
    print()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="反应桶评测: 1D vs 2D 对比")
    p.add_argument(
        "--mode", default="all",
        choices=["1d-7", "1d-23", "2d", "all"],
        help="评测模式 (default: all)",
    )
    p.add_argument(
        "--model", default=None,
        help="模型覆盖,如 qwen2.5:3b (默认读 reaction_classifier.yml)",
    )
    return p.parse_args()


async def main() -> int:
    args = _parse_args()
    store = _store()
    conf_clf = store.get(ReactionClassifierConfig)

    models = [args.model] if args.model else [conf_clf.model]
    modes = [args.mode] if args.mode != "all" else ["1d-7", "1d-23", "2d"]

    all_results: list[EvalResult] = []

    for mode in modes:
        for model in models:
            print(f"\n{'#'*60}")
            print(f"# mode={mode}  model={model}")
            print(f"{'#'*60}")

            if mode == "1d-7":
                r = await _run_1d(
                    store, ReactionBucketsConfig, model,
                    label_map=to_production_label, mode_name="1d-7",
                )
                all_results.append(r)
            elif mode == "1d-23":
                r = await _run_1d(
                    store, ReactionBuckets23Config, model,
                    label_map=None, mode_name="1d-23",
                )
                all_results.append(r)
            elif mode == "2d":
                r = await _run_2d(store, model)
                all_results.append(r)

    if len(all_results) > 1:
        _comparison_table(all_results)

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
