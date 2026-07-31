"""开集审计诊断:openset.csv → stella 最高 cosine → 分源 coverage + 低分聚类 + 高分抽查。

见同级 SCRIPT.md 与 workstream bucket-taxonomy-openset-audit 的 FEATURE.md。
匹配库全量注入(不 split):开集语料与库天然不相交,量的是生产形态的覆盖。

用法:
  moss script run openset_audit
  moss script run openset_audit -- --near 0.60 --cluster-distance 0.45 --out report.md
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ghoshell_moss.contracts import LocalWorkspace
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.core.blueprint.environment import Environment

from framework.mindflow.hearing_nucleus.policy.config import StellaClassifierConfig
from framework.mindflow.hearing_nucleus.policy.reaction.stella import (
    ENTRIES_CONF_NAME,
    load_entries_csv,
)

_DATA = Path(__file__).parent / "data" / "openset.csv"
_SAMPLE_SEED = 20260731


def _store() -> YamlConfigStore:
    return YamlConfigStore(LocalWorkspace(Environment.find_workspace_path()).configs())


def _load_openset() -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    with open(_DATA, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (row.get("text") or "").strip()
            source = (row.get("source") or "").strip()
            if not text or not source:
                continue
            if text in seen:  # 三源合并后去重(FEATURE 语料纪律)
                continue
            seen.add(text)
            rows.append((text, source))
    if not rows:
        raise SystemExit(f"开集语料为空: {_DATA}")
    return rows


def _hist_line(scores: list[float]) -> str:
    edges = [0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 1.01]
    counts = [0] * (len(edges) - 1)
    for s in scores:
        for i in range(len(edges) - 1):
            if edges[i] <= s < edges[i + 1]:
                counts[i] += 1
                break
    labels = ["<.40", ".40-", ".45-", ".50-", ".55-", ".60-", ".65-", "≥.70"]
    return "  ".join(f"{l}:{c}" for l, c in zip(labels, counts))


def main() -> None:
    ap = argparse.ArgumentParser(description="反应桶开集审计诊断")
    ap.add_argument("--threshold", type=float, default=None, help="覆盖生产阈值(默认读 config)")
    ap.add_argument("--near", type=float, default=0.60, help="近阈带上界:低于此值的句子进聚类")
    ap.add_argument("--cluster-distance", type=float, default=0.45,
                    help="层次聚类 cosine 距离阈值(越小团越碎)")
    ap.add_argument("--sample-high", type=int, default=30, help="高分区抽查条数")
    ap.add_argument("--out", type=str, default=None, help="报告另存为 markdown 文件")
    args = ap.parse_args()

    store = _store()
    conf = store.get(StellaClassifierConfig)
    threshold = args.threshold if args.threshold is not None else conf.threshold

    entries = load_entries_csv(
        Path(store.get_config_path(ENTRIES_CONF_NAME)).with_suffix(".csv")
    )
    openset = _load_openset()

    print(
        f"开集 {len(openset)} 条(去重后) | 匹配库 {len(entries)} 条 | "
        f"model={conf.model_name} threshold={threshold:.2f} near={args.near:.2f}",
        file=sys.stderr,
    )

    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)  # 离线脚本,不在生产延迟预算内
    try:
        model = SentenceTransformer(conf.model_name, device=conf.device, local_files_only=True)
    except Exception:
        model = SentenceTransformer(conf.model_name, device=conf.device)

    lib_texts = [t for t, _ in entries]
    lib_codes = [c for _, c in entries]
    lib_vecs = model.encode(lib_texts, normalize_embeddings=True, show_progress_bar=False)
    open_texts = [t for t, _ in openset]
    open_sources = [s for _, s in openset]
    open_vecs = model.encode(open_texts, normalize_embeddings=True, show_progress_bar=False)

    sims = open_vecs @ lib_vecs.T  # (n_open, n_lib)
    best_idx = sims.argmax(axis=1)
    best_score = sims.max(axis=1)

    lines: list[str] = []
    w = lines.append

    w("# 开集审计诊断报告")
    w("")
    w(f"- 开集 {len(openset)} 条(去重后),匹配库 {len(entries)} 条,"
      f"threshold={threshold:.2f},near={args.near:.2f}")
    w(f"- 源分布:{dict(Counter(open_sources))}")
    w("")

    # ── 1. 分源 coverage ────────────────────────────────────────────
    w("## 1. 分源 coverage(低分 ≠ 全是缺陷,三分判定人工做)")
    w("")
    w("| source | n | coverage(≥thr) | 低分数 | median | 分数直方 |")
    w("|---|---|---|---|---|---|")
    by_src: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(open_sources):
        by_src[s].append(i)
    for src in sorted(by_src) + ["ALL"]:
        idx = by_src[src] if src != "ALL" else list(range(len(open_texts)))
        sc = [float(best_score[i]) for i in idx]
        low = sum(1 for x in sc if x < threshold)
        w(f"| {src} | {len(idx)} | {(len(idx)-low)/len(idx)*100:.1f}% | {low} "
          f"| {np.median(sc):.3f} | {_hist_line(sc)} |")
    w("")

    # ── 2. 低分聚类 ────────────────────────────────────────────────
    low_idx = [i for i in range(len(open_texts)) if best_score[i] < args.near]
    w(f"## 2. 低分区聚类(score < {args.near:.2f},共 {len(low_idx)} 条)")
    w("")
    if len(low_idx) >= 2:
        from sklearn.cluster import AgglomerativeClustering

        clu = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=args.cluster_distance,
            metric="cosine",
            linkage="average",
        ).fit(open_vecs[low_idx])
        groups: dict[int, list[int]] = defaultdict(list)
        for pos, label in zip(low_idx, clu.labels_):
            groups[int(label)].append(pos)
        w(f"聚成 {len(groups)} 团(距离阈值 {args.cluster_distance})。"
          f"逐团人工三分:(a) 兜底合理 (b) 归现有桶补条目 (c) 新桶候选。")
        w("")
        for rank, (label, members) in enumerate(
            sorted(groups.items(), key=lambda kv: -len(kv[1])), 1
        ):
            w(f"### 团 {rank}({len(members)} 条)")
            w("")
            for i in sorted(members, key=lambda i: best_score[i]):
                j = int(best_idx[i])
                w(f"- [{open_sources[i]}] {open_texts[i]}  "
                  f"(best {best_score[i]:.3f} → {lib_codes[j]}「{lib_texts[j]}」)")
            w("")
    elif low_idx:
        i = low_idx[0]
        w(f"仅 1 条:[{open_sources[i]}] {open_texts[i]}(best {best_score[i]:.3f})")
        w("")
    else:
        w("(无低分句)")
        w("")

    # ── 3. 高分抽查 ────────────────────────────────────────────────
    high_idx = [i for i in range(len(open_texts)) if best_score[i] >= threshold]
    rng = random.Random(_SAMPLE_SEED)
    sample = rng.sample(high_idx, min(args.sample_high, len(high_idx)))
    w(f"## 3. 高分区抽查({len(sample)}/{len(high_idx)} 条,seed={_SAMPLE_SEED})")
    w("")
    w("人工审:命中桶的垫话打在这句话上合理吗?「相似度高但反应不对」= 拆桶信号。")
    w("")
    for i in sorted(sample, key=lambda i: -best_score[i]):
        j = int(best_idx[i])
        w(f"- [{open_sources[i]}] {open_texts[i]}  "
          f"→ **{lib_codes[j]}** {best_score[i]:.3f}「{lib_texts[j]}」")
    w("")

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"\n报告已存: {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
