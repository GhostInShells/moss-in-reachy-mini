"""反应桶评测:CSV 标注集 → 分层 80/20 split → 活 policy 层分类 → 报告。

数据源是 configs/hearing/reaction_entries.csv(项目唯一反应分类标注源,
兼 Stella 匹配库)。加载后按 bucket_code 分层 80/20 split(固定 seed),
qwen/stella 都只在同一 held-out 20% 上评测——同一把尺子,数字可比。
Stella 匹配库只注入 80% 训练子集,held-out 句子绝不进匹配库(评审数据
泄露教训,靠机制保证而非人工自觉)。

注意:115 条 × 20% ≈ 23 条 held-out,当前数字只是冒烟测试(链路通、
量级不离谱),不构成 A/B 结论。标注集扩到 ~1000 条后再下判断。

历史:1d-23/2d 模式已死——其配置类与 yml 资产在 e809fc2f(2026-07-23
1D-7 定稿)删除。CSV 的 fine_code 列保留(细桶分辨力、NEG 拆桶验证力),
将来要复活细桶评测从 git 恢复资产即可。

用法:
  moss script run filler_bucket_eval -- --backend stella
  moss script run filler_bucket_eval -- --backend qwen --model qwen2.5:3b
  moss script run filler_bucket_eval -- --backend stella --sweep-threshold
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import json
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ghoshell_moss.contracts import LocalWorkspace
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.core.blueprint.environment import Environment

from framework.mindflow.hearing_nucleus.policy import (
    QwenClassifierConfig,
    ReactionBucketsConfig,
)
from framework.mindflow.hearing_nucleus.policy.reaction.qwen_ollama import QwenReactionClassifier
from framework.mindflow.hearing_nucleus.policy.reaction.stella import (
    ENTRIES_CONF_NAME,
    StellaClassifier,
)

_EVAL_TIMEOUT = 20.0
# split 固定 seed:qwen/stella 必须跑同一份 held-out,别改
_SPLIT_SEED = 20260730
_HELD_OUT_RATIO = 0.2


def _store() -> YamlConfigStore:
    return YamlConfigStore(LocalWorkspace(Environment.find_workspace_path()).configs())


@dataclass
class Entry:
    text: str
    fine: str  # 可为空(新增条目允许只标生产桶)
    bucket: str


def _load_csv(store: YamlConfigStore) -> list[Entry]:
    path = Path(store.get_config_path(ENTRIES_CONF_NAME)).with_suffix(".csv")
    entries: list[Entry] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (row.get("user_text") or "").strip()
            bucket = (row.get("bucket_code") or "").strip()
            fine = (row.get("fine_code") or "").strip()
            if text and bucket:
                entries.append(Entry(text=text, fine=fine, bucket=bucket))
    if not entries:
        raise SystemExit(f"标注集为空: {path}")
    return entries


def _split(entries: list[Entry]) -> tuple[list[Entry], list[Entry]]:
    """按 bucket_code 分层 80/20 split(固定 seed),保证每桶在 held-out 有代表。"""
    by_bucket: dict[str, list[Entry]] = defaultdict(list)
    for e in entries:
        by_bucket[e.bucket].append(e)
    rng = random.Random(_SPLIT_SEED)
    train: list[Entry] = []
    held: list[Entry] = []
    for code in sorted(by_bucket):
        group = list(by_bucket[code])
        rng.shuffle(group)
        k = max(1, round(len(group) * _HELD_OUT_RATIO))
        held.extend(group[:k])
        train.extend(group[k:])
    return train, held


@dataclass
class EvalResult:
    backend: str
    model: str
    total: int = 0
    correct: int = 0
    latencies: list[float] = field(default_factory=list)
    per_bucket: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    confusions: Counter = field(default_factory=Counter)
    errors: list = field(default_factory=list)


def _print_result(r: EvalResult, buckets: list[str]) -> None:
    print(f"\n{'='*60}")
    print(f"backend={r.backend}  model={r.model}  buckets={buckets}")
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


def _dump_json(
    r: EvalResult,
    path: Path,
    n_entries: int,
    n_train: int,
    n_held: int,
) -> None:
    payload = {
        "backend": r.backend,
        "model": r.model,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "split": {
            "seed": _SPLIT_SEED,
            "held_out_ratio": _HELD_OUT_RATIO,
            "entries": n_entries,
            "train": n_train,
            "held_out": n_held,
        },
        "acc": {"correct": r.correct, "total": r.total},
        "per_bucket": {
            code: {"correct": c, "total": t} for code, (c, t) in sorted(r.per_bucket.items())
        },
        "confusions": [
            {"expected": exp, "got": got, "count": n}
            for (exp, got), n in r.confusions.most_common()
        ],
        "errors": [
            {"text": text, "expected": exp, "got": got} for text, exp, got in r.errors
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nJSON 已落盘: {path}")


def _build_classifier(
    store: YamlConfigStore,
    backend: str,
    model: str | None,
    train: list[Entry],
):
    """按 backend 构造分类器 + 展示名。stella 只注入 80% 训练子集做匹配库。"""
    if backend == "stella":
        return StellaClassifier(
            store, entries=[(e.text, e.bucket) for e in train]
        ), "stella"
    conf_clf = store.get(QwenClassifierConfig)
    clf = QwenReactionClassifier(store, timeout=_EVAL_TIMEOUT, model=model)
    return clf, model or conf_clf.model


async def _run_1d(
    store: YamlConfigStore,
    backend: str,
    model: str | None,
    train: list[Entry],
    held: list[Entry],
) -> EvalResult:
    """1D 生产桶 eval: 对 held-out 每条调用 classifier.classify() 比对 bucket_code。"""
    buckets = store.get(ReactionBucketsConfig).buckets
    prod_labels = sorted(buckets.keys())

    clf, model_name = _build_classifier(store, backend, model, train)
    await clf.warmup()
    if backend == "stella" and not clf.enabled:
        raise SystemExit("Stella warmup 失败(见上方 warning)")

    result = EvalResult(backend=backend, model=model_name)

    for e in held:
        t0 = time.monotonic()
        got = await clf.classify(e.text, buckets)
        latency = time.monotonic() - t0
        result.latencies.append(latency)
        result.total += 1

        ok = got == e.bucket
        result.per_bucket[e.bucket][1] += 1
        if ok:
            result.per_bucket[e.bucket][0] += 1
            result.correct += 1
        else:
            result.confusions[(e.bucket, got or "<none>")] += 1
            result.errors.append((e.text, e.bucket, got or "<none>"))
        mark = "  " if ok else "✗ "
        print(f"{mark}{e.bucket:<12} -> {(got or '<none>'):<12} {latency*1000:6.0f}ms  {e.text}")

    _print_result(result, prod_labels)
    return result


async def _sweep_threshold(
    store: YamlConfigStore, train: list[Entry], held: list[Entry]
) -> None:
    """Stella 阈值扫描:0.3-0.8 step 0.05,输出精度-覆盖率表。

    同一实例只 warmup 一次(模型/条目矩阵不重载),逐阈值重跑 held-out。
    已知妥协:匹配库是 80% 训练子集,生产用全量库,分数只高不低,
    曲线选的阈值有轻微低估,可接受。
    """
    buckets = store.get(ReactionBucketsConfig).buckets
    clf = StellaClassifier(
        store, entries=[(e.text, e.bucket) for e in train], threshold=0.0
    )
    await clf.warmup()
    if not clf.enabled:
        raise SystemExit("Stella warmup 失败,无法扫阈(见上方 warning)")

    print(f"\n{'='*60}")
    print(f"Stella 阈值扫描  train={len(train)}  held-out={len(held)}")
    print(f"{'threshold':>10} {'coverage':>10} {'precision':>10} {'accuracy':>10}")
    thresholds = [round(0.30 + 0.05 * i, 2) for i in range(11)]  # 0.30..0.80
    for t in thresholds:
        clf.threshold = t
        answered = 0
        correct = 0
        for e in held:
            got = await clf.classify(e.text, buckets)
            if got is not None:
                answered += 1
                if got == e.bucket:
                    correct += 1
        total = len(held)
        coverage = answered / total if total else 0.0
        precision = correct / answered if answered else 0.0
        accuracy = correct / total if total else 0.0
        print(f"{t:>10.2f} {coverage:>10.1%} {precision:>10.1%} {accuracy:>10.1%}")
    print(
        "\ncoverage=非 None 率(回退率=1-coverage), precision=答了的里对的比例,"
        " accuracy=对的/全部(None 计错)"
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="反应桶评测: qwen/stella 后端 held-out 对比")
    p.add_argument(
        "--backend", default="stella",
        choices=["qwen", "stella"],
        help="分类器后端 (default: stella)",
    )
    p.add_argument(
        "--model", default=None,
        help="模型覆盖,如 qwen2.5:3b,仅 qwen 后端 (默认读 reaction_classifier.yml)",
    )
    p.add_argument(
        "--sweep-threshold", action="store_true",
        help="Stella 阈值扫描 0.3-0.8 step 0.05,输出精度-覆盖率表(仅 stella 后端)",
    )
    p.add_argument(
        "--json", nargs="?", const="__auto__", default=None,
        help="结果 JSON 落盘(可选路径,默认 data/eval_<backend>_<timestamp>.json)",
    )
    return p.parse_args()


async def main() -> int:
    args = _parse_args()
    store = _store()

    entries = _load_csv(store)
    train, held = _split(entries)
    print(f"标注集 {len(entries)} 条 → train {len(train)} / held-out {len(held)} (seed={_SPLIT_SEED})")
    if len(held) < 50:
        print("⚠ held-out 不足 50 条:数字只是冒烟测试,不构成 A/B 结论")

    if args.sweep_threshold:
        if args.backend != "stella":
            raise SystemExit("--sweep-threshold 仅 stella 后端有意义,加 --backend stella")
        await _sweep_threshold(store, train, held)
        return 0

    result = await _run_1d(store, args.backend, args.model, train, held)

    if args.json:
        script_dir = Path(__file__).resolve().parent
        if args.json == "__auto__":
            ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
            out = script_dir / "data" / f"eval_{args.backend}_{ts}.json"
        else:
            out = Path(args.json)
        _dump_json(result, out, len(entries), len(train), len(held))

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
