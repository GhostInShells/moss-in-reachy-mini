"""混合排序参数扫描 v2 — 外部查询文件 + 多维参数网格。

从 test_queries.txt 读取测试用例，扫描不同 α/BM25_SCALE/MIN_SCORE 组合，
输出排序结果对比和敏感度分析。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ── 路径 ──────────────────────────────────────────────────

HERE = Path(__file__).resolve().parent
ASSETS_ROOT = HERE.parents[3] / "assets"
QUERIES_FILE = HERE / "test_queries.txt"

# ── 素材加载 ──────────────────────────────────────────────

RESOURCE_SOURCES = {
    "pil-image": ASSETS_ROOT / "pil-images" / "pil-image.jsonl",
    "local-webm": ASSETS_ROOT / "videos" / "local-webm.jsonl",
    "local-video": ASSETS_ROOT / "videos" / "local-video.jsonl",
    "local-audio": ASSETS_ROOT / "audios" / "local-audio.jsonl",
}


def load_resources() -> list[dict]:
    resources = []
    for scheme, path in RESOURCE_SOURCES.items():
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                desc = item.get("description", "")
                if not desc:
                    continue
                locator = item.get("path", item.get("file_name", "?"))
                resources.append({
                    "scheme": scheme,
                    "locator": f"{scheme}://{locator}",
                    "description": desc,
                })
    return resources


# ── 测试用例加载 ──────────────────────────────────────────

@dataclass
class TestCase:
    query: str
    scheme_filter: str
    category: str
    expected_kw: str  # 空字符串 = 不做关键词验证


def load_test_cases(path: Path) -> list[TestCase]:
    cases = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("##"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 3:
                continue
            query = parts[0]
            scheme = parts[1]
            cat = parts[2]
            kw = parts[3] if len(parts) > 3 else ""
            cases.append(TestCase(query, scheme, cat, kw))
    return cases


# ── 排序器 ────────────────────────────────────────────────

class BM25Scorer:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self._k1 = k1
        self._b = b

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return [w.strip() for w in jieba.cut(text) if w.strip()]

    def score_all(self, query: str, candidates: list[dict]) -> list[float]:
        if not candidates:
            return []
        q_tokens = self.tokenize(query)
        if not q_tokens:
            return [0.0] * len(candidates)
        corpus = [self.tokenize(c["description"]) for c in candidates]
        bm25 = BM25Okapi(corpus, k1=self._k1, b=self._b)
        return [float(s) for s in bm25.get_scores(q_tokens)]


class EmbeddingScorer:
    def __init__(self, model: SentenceTransformer, doc_embeddings: np.ndarray):
        self._model = model
        self._doc = doc_embeddings  # (N, D) normalized

    def score_all(self, query: str) -> np.ndarray:
        q = self._model.encode([query], normalize_embeddings=True)[0]
        return q @ self._doc.T


# ── 混合排序 ──────────────────────────────────────────────

@dataclass
class ScoredHit:
    index: int
    scheme: str
    locator: str
    description: str
    bm25_raw: float
    emb_raw: float
    hybrid: float
    rank: int


def clamp_bm25(scores: list[float], scale: float) -> list[float]:
    return [min(max(s / scale, 0.0), 1.0) for s in scores]


def hybrid_rank(
    resources: list[dict],
    bm25_raw: list[float],
    emb_raw: np.ndarray,
    alpha: float,
    bm25_scale: float,
    min_score: float,
    max_hits: int,
    scheme_filter: str = "",
) -> list[ScoredHit]:
    bm25_cal = clamp_bm25(bm25_raw, bm25_scale)
    scored = []
    for i, r in enumerate(resources):
        if scheme_filter and r["scheme"] != scheme_filter:
            continue
        h = alpha * bm25_cal[i] + (1 - alpha) * emb_raw[i]
        if h >= min_score:
            scored.append(ScoredHit(
                index=i, scheme=r["scheme"], locator=r["locator"],
                description=r["description"],
                bm25_raw=bm25_raw[i], emb_raw=float(emb_raw[i]),
                hybrid=round(h, 4), rank=0,
            ))
    scored.sort(key=lambda x: x.hybrid, reverse=True)
    for rank, s in enumerate(scored[:max_hits], 1):
        s.rank = rank
    return scored[:max_hits]


# ── 评估 ──────────────────────────────────────────────────

def evaluate(tc: TestCase, hits: list[ScoredHit], alpha: float, scale: float, min_s: float) -> dict:
    issues = []
    top1 = hits[0] if hits else None

    # 1. 关键词验证（如果指定了 expected_kw）
    if tc.expected_kw:
        if top1 and tc.expected_kw not in top1.description:
            # 只在 A/B 组严格报错，其他组只记录
            if tc.category.startswith("A") or tc.category.startswith("B"):
                issues.append(f"期望关键词'{tc.expected_kw}'不在Top1")
            elif tc.category.startswith("G"):
                issues.append(f"期望关键词'{tc.expected_kw}'不在Top1(G组)")

    # 2. 区分度
    if top1 and len(hits) >= 2:
        gap = top1.hybrid - hits[1].hybrid
        if gap < 0.02 and tc.category.startswith("A"):
            issues.append(f"Top1-2区分度极低(gap={gap:.3f})")

    # 3. E 组过滤检查
    if tc.category.startswith("E"):
        if hits and top1 and top1.hybrid > 0.45:
            issues.append(f"无匹配查询Top1偏高({top1.hybrid:.3f})")

    # 4. 分类统计
    if top1:
        if top1.bm25_raw >= 5 and top1.emb_raw >= 0.70:
            stype = "双高"
        elif top1.bm25_raw >= 5:
            stype = "BM25主导"
        elif top1.emb_raw >= 0.70:
            stype = "Embed主导"
        else:
            stype = "双低"
    else:
        stype = "空结果"

    return {
        "status": "OK" if not issues else "WARN",
        "issues": issues,
        "top1_score": top1.hybrid if top1 else 0,
        "top1_bm25": top1.bm25_raw if top1 else 0,
        "top1_emb": top1.emb_raw if top1 else 0,
        "score_type": stype,
        "hit_count": len(hits),
        "gap_1_2": round(top1.hybrid - hits[1].hybrid, 4) if top1 and len(hits) >= 2 else 1.0,
    }


# ── 主流程 ────────────────────────────────────────────────

def main():
    print("=" * 90)
    print("  混合排序参数扫描 v2")
    print("=" * 90)

    # 1. 加载
    print("\n[1/4] 加载测试用例和素材...")
    test_cases = load_test_cases(QUERIES_FILE)
    print(f"  测试用例: {len(test_cases)} 条")
    for cat in sorted(set(tc.category for tc in test_cases)):
        n = sum(1 for tc in test_cases if tc.category == cat)
        print(f"    {cat}: {n}")

    resources = load_resources()
    print(f"  素材: {len(resources)} 条")
    for s in sorted(set(r["scheme"] for r in resources)):
        print(f"    {s}: {sum(1 for r in resources if r['scheme']==s)}")

    # 2. 模型
    print("\n[2/4] 加载模型...")
    t0 = time.time()
    model = SentenceTransformer("BAAI/bge-small-zh")
    print(f"  {time.time()-t0:.1f}s")

    t0 = time.time()
    descs = [r["description"] for r in resources]
    doc_emb = model.encode(descs, normalize_embeddings=True)
    print(f"  预编码 {len(descs)} 条: {time.time()-t0:.1f}s")

    bm25 = BM25Scorer()
    emb = EmbeddingScorer(model, doc_emb)

    # 3. 参数网格
    ALPHAS = [0.3, 0.4, 0.5, 0.6, 0.7]
    BM25_SCALES = [5.0, 8.0, 10.0, 12.0]
    MIN_SCORES = [0.20, 0.25, 0.28, 0.30, 0.35]
    MAX_HITS = 10

    print(f"\n[3/4] 参数扫描 ({len(ALPHAS)}α × {len(BM25_SCALES)}scale × {len(MIN_SCORES)}min = {len(ALPHAS)*len(BM25_SCALES)*len(MIN_SCORES)} 组合)...")
    t0 = time.time()

    # 预计算
    all_bm25 = {tc.query: bm25.score_all(tc.query, resources) for tc in test_cases}
    all_emb = {tc.query: emb.score_all(tc.query) for tc in test_cases}

    results: dict[tuple, list[dict]] = {}
    for alpha in ALPHAS:
        for scale in BM25_SCALES:
            for min_s in MIN_SCORES:
                combo = (alpha, scale, min_s)
                evals = []
                for tc in test_cases:
                    hits = hybrid_rank(
                        resources, all_bm25[tc.query], all_emb[tc.query],
                        alpha=alpha, bm25_scale=scale, min_score=min_s,
                        max_hits=MAX_HITS, scheme_filter=tc.scheme_filter,
                    )
                    ev = evaluate(tc, hits, alpha, scale, min_s)
                    ev["test"] = tc
                    ev["hits"] = hits
                    evals.append(ev)
                results[combo] = evals

    print(f"  {time.time()-t0:.1f}s")

    # 4. 分析
    print("\n[4/4] 结果分析\n")

    # ── 4a. 综合评分 ──
    print("=" * 90)
    print("  综合评分 (penalty 越低越好)")
    print("=" * 90)
    header_cats = sorted(set(tc.category.split("-")[0] for tc in test_cases))
    print(f"  {'α':>5} {'scl':>5} {'min':>5} | {'pen':>6} | " +
          " ".join(f"{c:>6}" for c in header_cats) + " | 典型问题")
    print(f"  {'-'*85}")

    combo_scores = {}
    for combo, evals in results.items():
        alpha, scale, min_s = combo
        penalty = 0

        cat_avgs: dict[str, float] = {}
        cat_counts: dict[str, int] = {}

        for ev in evals:
            cat_key = ev["test"].category.split("-")[0]
            cat_counts[cat_key] = cat_counts.get(cat_key, 0) + 1
            ts = ev.get("top1_score", 0) or 0
            cat_avgs[cat_key] = cat_avgs.get(cat_key, 0) + ts

            issues = ev.get("issues", [])
            tc_cat = ev["test"].category

            if issues:
                if tc_cat.startswith("A"):
                    penalty += 4  # 精确匹配失败最严重
                elif tc_cat.startswith("B"):
                    penalty += 2
                elif tc_cat.startswith("G"):
                    penalty += 1
                elif tc_cat.startswith("E"):
                    penalty += 2  # 噪音过滤失败

        for cat in cat_avgs:
            cat_avgs[cat] = round(cat_avgs[cat] / cat_counts[cat], 3)

        # E 组惩罚：平均分越高越差
        e_avg = cat_avgs.get("E", 0)
        if e_avg > 0.35:
            penalty += int((e_avg - 0.35) * 100)

        # B 组奖励：语义泛化应该被找到（但不应该以牺牲质量为代价）
        b_avg = cat_avgs.get("B", 0)
        if b_avg < 0.30:
            penalty += 3  # B 组全被过滤也不好

        combo_scores[combo] = penalty

        # 每组合挑一条典型问题
        typical = next((iss[0] for ev in evals for iss in [ev.get("issues", [])] if iss), "")

        print(f"  {alpha:>5.1f} {scale:>5.0f} {min_s:>5.2f} | {penalty:>6} | " +
              " ".join(f"{cat_avgs.get(c, 0):>6.2f}" for c in header_cats) +
              (f" | {typical[:60]}" if typical else ""))

    # ── 4b. Top 10 最佳组合 ──
    print(f"\n{'='*90}")
    print("  Top 10 最佳组合")
    print(f"{'='*90}")
    sorted_combos = sorted(combo_scores.items(), key=lambda x: x[1])
    for rank, (combo, pen) in enumerate(sorted_combos[:10], 1):
        a, s, m = combo
        print(f"  #{rank}  α={a:.1f}  BM25_SCALE={s:.0f}  MIN={m:.2f}  penalty={pen}")

    # ── 4c. 最佳组合的逐用例详情 ──
    best_combo, best_pen = sorted_combos[0]

    # 再选几个对比组合
    compare_combos = [
        ("最佳", best_combo),
    ]
    # 找 α 不同的最优组合
    for a_target in [0.5, 0.6]:
        found = None
        for (a, s, m), pen in sorted_combos:
            if a == a_target and found is None:
                found = ((a, s, m), pen)
                break
        if found and found[0] != best_combo:
            compare_combos.append((f"α={a_target}", found[0]))

    for label, combo in compare_combos:
        alpha, scale, min_s = combo
        evals = results[combo]

        print(f"\n{'='*90}")
        print(f"  [{label}] α={alpha:.1f}  BM25_SCALE={scale:.0f}  MIN={min_s:.2f}")
        print(f"{'='*90}")

        # 按分类聚合输出
        by_cat: dict[str, list[dict]] = {}
        for ev in evals:
            cat = ev["test"].category
            by_cat.setdefault(cat, []).append(ev)

        for cat in sorted(by_cat.keys()):
            cat_evals = by_cat[cat]
            ok = sum(1 for e in cat_evals if e["status"] == "OK")
            print(f"\n  ── {cat} ({ok}/{len(cat_evals)} OK) ──")

            for ev in cat_evals:
                tc = ev["test"]
                icon = "✓" if ev["status"] == "OK" else "⚠"
                if not ev["hits"]:
                    print(f"  {icon} {tc.query:20s} → 无结果")
                    continue
                top = ev["hits"][0]
                desc = top.description[:60]
                kw_match = ""
                if tc.expected_kw and tc.expected_kw in top.description:
                    kw_match = " ★"
                print(f"  {icon} {tc.query:20s} → h={top.hybrid:.4f} "
                      f"(b={top.bm25_raw:.1f} e={top.emb_raw:.3f}) "
                      f"[{ev.get('score_type','?')}]{kw_match}"
                      f"  {desc}")
                if ev["issues"]:
                    for iss in ev["issues"]:
                        print(f"     ⚠ {iss}")

    # ── 4d. α 敏感度 (fix scale=10, min=0.28) ──
    print(f"\n{'='*90}")
    print("  参数敏感度分析")
    print(f"{'='*90}")

    # α 敏感度
    print(f"\n  α 敏感度 (scale=10, min=0.28)")
    print(f"  {'α':>5} | " + " ".join(f"{c:>7}" for c in header_cats) + f" | {'penalty':>7}")
    print(f"  {'-'*60}")
    for alpha in ALPHAS:
        combo = (alpha, 10.0, 0.28)
        if combo in results:
            evals = results[combo]
            avgs = {}
            for ev in evals:
                cat = ev["test"].category.split("-")[0]
                avgs[cat] = avgs.get(cat, 0) + (ev.get("top1_score", 0) or 0)
            for cat in avgs:
                avgs[cat] = round(avgs[cat] / sum(1 for e in evals if e["test"].category.startswith(cat)), 3)
            pen = combo_scores.get(combo, 0)
            print(f"  {alpha:>5.1f} | " + " ".join(f"{avgs.get(c, 0):>7.3f}" for c in header_cats) + f" | {pen:>7}")

    # BM25_SCALE 敏感度
    print(f"\n  BM25_SCALE 敏感度 (α=0.7, min=0.28)")
    print(f"  {'scl':>5} | " + " ".join(f"{c:>7}" for c in header_cats) + f" | {'penalty':>7}")
    print(f"  {'-'*60}")
    for scale in BM25_SCALES:
        combo = (0.7, scale, 0.28)
        if combo in results:
            evals = results[combo]
            avgs = {}
            for ev in evals:
                cat = ev["test"].category.split("-")[0]
                avgs[cat] = avgs.get(cat, 0) + (ev.get("top1_score", 0) or 0)
            for cat in avgs:
                avgs[cat] = round(avgs[cat] / sum(1 for e in evals if e["test"].category.startswith(cat)), 3)
            pen = combo_scores.get(combo, 0)
            print(f"  {scale:>5.0f} | " + " ".join(f"{avgs.get(c, 0):>7.3f}" for c in header_cats) + f" | {pen:>7}")

    # MIN_SCORE 敏感度
    print(f"\n  MIN_SCORE 敏感度 (α=0.7, scale=10)")
    print(f"  {'min':>5} | " + " ".join(f"{c:>7}" for c in header_cats) + f" | {'penalty':>7}")
    print(f"  {'-'*60}")
    for min_s in MIN_SCORES:
        combo = (0.7, 10.0, min_s)
        if combo in results:
            evals = results[combo]
            avgs = {}
            for ev in evals:
                cat = ev["test"].category.split("-")[0]
                avgs[cat] = avgs.get(cat, 0) + (ev.get("top1_score", 0) or 0)
            for cat in avgs:
                avgs[cat] = round(avgs[cat] / sum(1 for e in evals if e["test"].category.startswith(cat)), 3)
            pen = combo_scores.get(combo, 0)
            print(f"  {min_s:>5.2f} | " + " ".join(f"{avgs.get(c, 0):>7.3f}" for c in header_cats) + f" | {pen:>7}")

    # ── 4e. 最终推荐 ──
    print(f"\n{'='*90}")
    print("  推荐参数")
    print(f"{'='*90}")
    best_a, best_s, best_m = best_combo
    print(f"  α          = {best_a:.1f}    (BM25 vs Embedding 权重)")
    print(f"  BM25_SCALE = {best_s:.0f}    (BM25 校准分母)")
    print(f"  MIN_SCORE  = {best_m:.2f}    (混合分数最低阈值)")
    print(f"  MAX_HITS   = 10      (最多返回条数)")

    # 验算几个关键场景
    print(f"\n  关键场景验算 (α={best_a:.1f}, scale={best_s:.0f}, min={best_m:.2f}):")
    print(f"  {'场景':<25} {'Top1 hybrid':>12} {'bm25':>8} {'emb':>8}")
    print(f"  {'-'*55}")
    key_queries = [
        ("李白月下独酌 → 月下独酌饮酒", "A"),
        ("诗人喝酒 → 月下独酌", "B"),
        ("渔夫划船 → 渔人独坐", "B"),
        ("乐器演奏 → 琵琶", "B"),
        ("恐龙 → 无匹配", "E"),
        ("吃火锅 → 无匹配", "E"),
        ("悲伤 → 情绪匹配", "F"),
        ("月光下的水面 → 夜景", "G"),
    ]
    for desc, cat in key_queries:
        # 找对应测试用例
        matched = [ev for ev in results[best_combo] if ev["test"].category.startswith(cat)]
        if matched:
            ev = matched[0]
            if ev["hits"]:
                top = ev["hits"][0]
                print(f"  {desc:<25} {top.hybrid:>12.4f} {top.bm25_raw:>8.1f} {top.emb_raw:>8.4f}")
            else:
                print(f"  {desc:<25} {'(已过滤)':>12}")

    print(f"\n{'='*90}")
    print("  扫描完成")
    print("=" * 90)


if __name__ == "__main__":
    main()
