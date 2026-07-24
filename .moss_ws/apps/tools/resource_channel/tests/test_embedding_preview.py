"""bge-small-zh 嵌入模型效果预览 — 在真实素材上测试语义匹配质量。

不依赖 MOSS 运行时，直接读 JSONL 资源索引测试。"""

from __future__ import annotations

import json
import time
from pathlib import Path

# ── 素材加载 ──────────────────────────────────────────────

ASSETS_ROOT = Path(__file__).resolve().parents[4] / "assets"

RESOURCE_SOURCES = {
    "pil-image": ASSETS_ROOT / "pil-images" / "pil-image.jsonl",
    "local-webm": ASSETS_ROOT / "videos" / "local-webm.jsonl",
    "local-video": ASSETS_ROOT / "videos" / "local-video.jsonl",
    "local-audio": ASSETS_ROOT / "audios" / "local-audio.jsonl",
}


def load_resources() -> list[dict]:
    """从 JSONL 加载所有资源，返回 [(scheme, locator, description), ...]."""
    resources = []
    for scheme, path in RESOURCE_SOURCES.items():
        if not path.exists():
            print(f"[SKIP] {path} not found")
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


# ── 测试查询 ──────────────────────────────────────────────

TEST_QUERIES = [
    # 精确相关 — 应该高分
    ("李白月下饮酒", "pil-image"),
    ("桃花源的景色", "pil-image"),
    ("机器狗的动作", "local-webm"),
    ("星空夜景", "local-webm"),
    ("安静的背景音乐", "local-audio"),
    ("宁静悠远的曲子", "local-audio"),

    # 语义相近 — 应该有合理分数
    ("诗人喝酒", "pil-image"),
    ("渔夫划船", "pil-image"),
    ("机器人行走", "local-webm"),
    ("夜晚的天空", "local-webm"),
    ("琵琶演奏", "local-audio"),
    ("轻柔的旋律", "local-audio"),

    # 跨类型查询 — 应该低分或无关
    ("月夜", ""),           # 全搜
    ("山水画", ""),         # 全搜
    ("悲伤的故事", ""),     # 全搜

    # 边缘/难查询 — 看看模型表现
    ("小动物", ""),
    ("吃东西", ""),
    ("下雨天", ""),
    ("热闹的场景", ""),
    ("紧张的音乐", "local-audio"),
    ("搞笑的视频", "local-webm"),
]


# ── 主流程 ────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  bge-small-zh 嵌入模型效果测试")
    print("=" * 80)

    # 1. 加载素材
    print("\n[1/4] 加载素材...")
    resources = load_resources()
    scheme_counts = {}
    for r in resources:
        scheme_counts[r["scheme"]] = scheme_counts.get(r["scheme"], 0) + 1
    for s, c in sorted(scheme_counts.items()):
        print(f"  {s}: {c} 条")
    print(f"  共 {len(resources)} 条有效资源")

    # 2. 加载模型
    print("\n[2/4] 加载 bge-small-zh 模型...")
    t0 = time.time()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-zh")
    print(f"  加载完成，耗时 {time.time() - t0:.1f}s")
    print(f"  向量维度: {model.get_sentence_embedding_dimension()}")

    # 3. 预编码所有 descriptions
    print("\n[3/4] 编码全部素材描述...")
    t0 = time.time()
    descriptions = [r["description"] for r in resources]
    doc_embeddings = model.encode(descriptions, normalize_embeddings=True)
    print(f"  编码 {len(descriptions)} 条，耗时 {time.time() - t0:.2f}s")

    # 4. 逐查询测试
    print("\n[4/4] 测试查询...")
    print("-" * 80)

    for query, scheme_filter in TEST_QUERIES:
        # 编码查询
        q_embed = model.encode([query], normalize_embeddings=True)[0]

        # 计算 cosine 相似度
        scores = (q_embed @ doc_embeddings.T)  # (1, N) -> (N,)

        # 组装结果
        scored = []
        for i, r in enumerate(resources):
            if scheme_filter and r["scheme"] != scheme_filter:
                continue
            scored.append((float(scores[i]), r))

        # 降序排列
        scored.sort(key=lambda x: x[0], reverse=True)

        # 输出（top 5）
        top_n = min(5, len(scored))
        filter_info = f" (scheme={scheme_filter})" if scheme_filter else " (全搜)"
        print(f"\n  Query: [{query}]{filter_info}  [候选: {len(scored)}]")
        print(f"  {'─' * 70}")

        if not scored:
            print("    (无匹配候选)")
            continue

        for rank, (score, r) in enumerate(scored[:top_n], 1):
            # 截断过长的描述
            desc = r["description"]
            if len(desc) > 80:
                desc = desc[:77] + "..."

            marker = "★" if rank == 1 else " "
            print(f"  {marker} #{rank} [{r['scheme']:12s}] score={score:.4f}")
            print(f"     {desc}")

        # 显示分数分布
        all_scores = [s for s, _ in scored]
        if all_scores:
            print(f"  {'─' * 70}")
            print(f"  Top1={all_scores[0]:.4f}  "
                  f"Top5={all_scores[min(4, len(all_scores)-1)]:.4f}  "
                  f"Median={_median(all_scores):.4f}  "
                  f"Min={all_scores[-1]:.4f}")

    print("\n" + "=" * 80)
    print("  测试完成")
    print("=" * 80)


def _median(values: list[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return values[n // 2]
    return (values[n // 2 - 1] + values[n // 2]) / 2.0


if __name__ == "__main__":
    main()
