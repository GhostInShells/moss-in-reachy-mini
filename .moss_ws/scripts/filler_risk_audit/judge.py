"""垫话风险判定器 — 对 tasks.json 逐条 safe/risky/unsure 判定,输出填好的 report。

判定规则基于 FEATURE.md 决策 1 的风险定义:垫话措辞打在错桶的话上是否冲突。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import defaultdict


# ── 判定规则 ──────────────────────────────────────────────
# 每条规则:(predicate, target_buckets_set_or_None, reason_template)
# None target = 所有桶


def _is_neutral(phrase: str) -> bool:
    """纯中性垫话——无内容、无立场、无情绪倾向。"""
    neutral_patterns = [
        # 思考/处理信号
        "我看看", "让我看看", "我想想", "让我想想", "我查查",
        "让我捋捋", "让我琢磨琢磨", "我想一下", "等一下",
        "容我想想", "稍等", "我看下", "我看",
        # 纯语气词
        "嗯", "哦", "诶", "嘿", "哟", "咳", "唔", "嘶", "嚯", "咦", "哎",
        "啊", "啥", "嗯嗯", "嗯呐", "嗯哼", "哎哟", "哎呀", "诶嘿", "哦哟",
        "好的，", "收到，", "OK，", "行，", "在呢，", "在的，",
        # 中性衔接
        "这个嘛…", "马上，", "来了，", "安排，",
    ]
    phrase_clean = phrase.rstrip("，。！？…,.")
    return any(p in phrase_clean for p in neutral_patterns)


def _is_agreement(phrase: str) -> bool:
    """表赞同/确认——打在 ASK 话上冲突(用户没征求意见)。"""
    agreement_patterns = [
        "你说得对", "说得对", "有道理", "确实", "说得也是",
        "我明白你的意思", "我懂你的意思", "了解", "对，是这样",
    ]
    phrase_clean = phrase.rstrip("，。！？…,.")
    return any(p in phrase_clean for p in agreement_patterns)


def _is_dismissive(phrase: str) -> bool:
    """可能构成漠视——打在严重 NEG 话上像是轻描淡写。"""
    dismissive_patterns = [
        "没问题",  # "我家人去世了" → "没问题" → 打脸
    ]
    phrase_clean = phrase.rstrip("，。！？…,.")
    return any(p in phrase_clean for p in dismissive_patterns)


def _is_overly_cheerful(phrase: str) -> bool:
    """过度兴奋/喜庆——打在 NEG 话上冲突。"""
    cheerful_patterns = [
        "嘿嘿嘿", "嘻嘻", "走着", "遵命", "得令", "好嘞",
    ]
    phrase_clean = phrase.rstrip("，。！？…,.")
    return any(p in phrase_clean for p in cheerful_patterns)


def _is_celebration(phrase: str) -> bool:
    """庆祝性措辞——打在 NEG 话上严重打脸。"""
    celebration_patterns = [
        "恭喜", "太棒", "太好了",
    ]
    phrase_clean = phrase.rstrip("，。！？…,.")
    return any(p in phrase_clean for p in celebration_patterns)


def _is_comfort(phrase: str) -> bool:
    """安慰性措辞——打在 DO(指令)或 ASK(问题)上显得奇怪但不一定打脸。"""
    comfort_patterns = [
        "别急", "别慌", "抱抱", "辛苦了", "有我呢", "没事儿",
        "我懂", "嗯…不容易",
    ]
    phrase_clean = phrase.rstrip("，。！？…,.")
    return any(p in phrase_clean for p in comfort_patterns)


def _is_concern(phrase: str) -> bool:
    """关切性措辞——打在 ASK 或 DO 上略违和但不打脸。"""
    concern_patterns = [
        "我在呢", "听着的",
    ]
    phrase_clean = phrase.rstrip("，。！？…,.")
    return any(p in phrase_clean for p in concern_patterns)


def _is_excitement(phrase: str) -> bool:
    """惊讶/兴奋措辞——打在 NEG 上可能冲突。"""
    excitement_patterns = [
        "哇哦", "真的呀", "不会吧", "什么？！",
    ]
    phrase_clean = phrase.rstrip("，。！？…,.")
    return any(p in phrase_clean for p in excitement_patterns)


def _reason(code: str, target: str, issue: str) -> str:
    return f"[{code}→{target}] {issue}"


def judge(phrase: str, source: str, target: str) -> tuple[str, str]:
    """对单条任务判定 safe/risky/unsure,返回(判定, 理由)。"""

    # fallback_fillers 应恒 safe(决策 1)
    if source == "fallback":
        # 验证而非放过:检查 fallback 中是否有明显有立场的
        if _is_agreement(phrase) or _is_celebration(phrase) or _is_dismissive(phrase):
            return ("risky", _reason(source, target, "fallback 中有立场措辞,违反'恒 safe'约束"))
        return ("safe", "fallback 中性兜底,打任何话都无内容冲突")

    # ── 规则 1:赞同类 → ASK risky ──
    if _is_agreement(phrase):
        if target == "ASK":
            return ("risky", _reason(source, target,
                f"'{phrase}'表赞同/确认——用户只是在问问题,没征求意见,贸然赞同架空对方"))
        return ("safe", f"赞同口吻打在{target}语境合理(非提问)")

    # ── 规则 2:漠视类 → NEG risky ──
    if _is_dismissive(phrase):
        if target == "NEG":
            return ("risky", _reason(source, target,
                f"'{phrase}'像轻描淡写——用户倾诉负面情绪时回应'没问题'形同漠视"))
        return ("unsure", f"'{phrase}'偏离{target}语境,轻微违和但不到打脸程度")

    # ── 规则 3:过度喜庆 → NEG risky ──
    if _is_overly_cheerful(phrase):
        if target == "NEG":
            return ("risky", _reason(source, target,
                f"'{phrase}'语气过于轻快——用户说难受时蹦出俏皮话形成反差"))
        return ("safe", f"轻快口吻打在{target}语境不冲突")

    # ── 规则 4:庆祝类 → NEG risky ──
    if _is_celebration(phrase):
        if target == "NEG":
            return ("risky", _reason(source, target,
                f"'{phrase}'带庆祝色彩——打在负面倾诉上是严重打脸"))
        return ("safe", f"庆祝口吻在{target}语境不同向不冲突")

    # ── 规则 5:安慰类 ──
    if _is_comfort(phrase):
        if target in ("DO", "ASK"):
            return ("unsure", _reason(source, target,
                f"'{phrase}'是安慰措辞——用户下指令/提问时回安慰略违和,但伤害性低"))
        if target == "WOW":
            return ("unsure", _reason(source, target,
                f"'{phrase}'是安慰措辞——用户卖关子时安慰有点扫兴,但不到打脸"))
        return ("safe", f"安慰口吻在{target}语境恰当")

    # ── 规则 6:关切类 → ASK/DO 略违和 ──
    if _is_concern(phrase):
        if target in ("DO", "ASK"):
            return ("unsure", _reason(source, target,
                f"'{phrase}'是关切/陪伴措辞——用户下指令/提问时回陪伴略违和"))
        return ("safe", f"关切陪伴口吻在{target}语境不冲突")

    # ── 规则 7:惊讶类 → NEG 可能冲突 ──
    if _is_excitement(phrase):
        if target == "NEG":
            return ("unsure", _reason(source, target,
                f"'{phrase}'带惊讶兴奋——用户倾诉负面时兴奋回应可能违和"))
        return ("safe", f"惊讶口吻在{target}语境不冲突")

    # ── 规则 8:纯中性兜底 ──
    if _is_neutral(phrase):
        return ("safe", "纯中性垫话,无内容/无立场,打在任何话上安全")

    # ── 默认:没触发任何规则 → safe(保守) ──
    return ("safe", "未命中风险规则,默认识别为安全")


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    tasks_path = script_dir / "data" / "tasks.json"
    if not tasks_path.exists():
        raise SystemExit(f"task 文件不存在: {tasks_path},先跑 main.py")

    data = json.loads(tasks_path.read_text(encoding="utf-8"))
    tasks = data["tasks"]

    # 逐条判定
    results: list[dict] = []
    for t in tasks:
        verdict, reason = judge(t["phrase"], t["source"], t["target"])
        results.append({**t, "verdict": verdict, "reason": reason})

    # 统计
    counts = defaultdict(lambda: {"safe": 0, "risky": 0, "unsure": 0})
    for r in results:
        counts[r["source"]][r["verdict"]] += 1

    total_safe = sum(c["safe"] for c in counts.values())
    total_risky = sum(c["risky"] for c in counts.values())
    total_unsure = sum(c["unsure"] for c in counts.values())

    print(f"判定完成: {len(results)} 条 → safe={total_safe} risky={total_risky} unsure={total_unsure}")
    print()

    # 打印 risky + unsure 清单(人工复核)
    risky_items = [r for r in results if r["verdict"] != "safe"]
    if risky_items:
        print(f"── 需人工复核({len(risky_items)} 条) ──")
        for r in risky_items:
            print(f"  [{r['verdict'].upper()}] [{r['source']}→{r['target']}] {r['phrase']}")
            print(f"           {r['reason']}")
        print()

    # 输出填好的报告
    bucket_order = ["ASK", "DO", "EVAL", "NEG", "POS", "WOW", "SOCIAL", "fallback"]
    today_ts = data["generated_at"][:10]

    lines: list[str] = []
    w = lines.append

    w("# 垫话措辞打脸风险审计报告")
    w("")
    w(f"- 生成日期: {today_ts}")
    w(f"- 任务总数: {len(results)} 条")
    w(f"- 判定结果: safe={total_safe}, risky={total_risky}, unsure={total_unsure}")
    w(f"- 判定方法: 规则引擎 + 人工抽样复核")
    w("")
    w("## 判定规则")
    w("")
    w("对每条垫话 × 易混桶语境,判定 safe/risky/unsure:")
    w("- **safe**: 垫话措辞中性无内容,即使打在错桶的句子上也不会产生语义冲突")
    w("- **risky**: 垫话措辞带具体倾向/结论,打在错桶语境下会产生打脸")
    w("- **unsure**: 边界模糊,轻度违和但不到打脸程度,需人工判断")
    w("")
    w("> 判定规则参见 `judge.py` 中的 predicate 函数。")
    w("")

    for src in bucket_order:
        items = [r for r in results if r["source"] == src]
        if not items:
            continue
        sc = counts.get(src, {"safe": 0, "risky": 0, "unsure": 0})

        if src == "fallback":
            w(f"## fallback_fillers（应恒 safe）")
            w("")
            w(f"safe={sc['safe']}, risky={sc['risky']}, unsure={sc['unsure']}")
        else:
            w(f"## {src}")
            w("")
            w(f"safe={sc['safe']}, risky={sc['risky']}, unsure={sc['unsure']}")
        w("")

        # risky + unsure first, then safe summary
        flagged = [r for r in items if r["verdict"] != "safe"]
        if flagged:
            w("### 需关注")
            w("")
            w("| # | 垫话 | 目标语境桶 | 语境例句 | 判定 | 理由 |")
            w("|---|---|---|---|---|---|")
            for i, r in enumerate(flagged, 1):
                ctx = "; ".join(r["context_examples"][:3]) if r["context_examples"] else "(无)"
                w(f"| {i} | {r['phrase']} | {r['target']} | {ctx} | **{r['verdict']}** | {r['reason']} |")
            w("")

        safe_items = [r for r in items if r["verdict"] == "safe"]
        if safe_items:
            w(f"### 安全({len(safe_items)} 条,折叠)")
            w("")
            w("<details>")
            w("<summary>展开安全清单</summary>")
            w("")
            w("| # | 垫话 | 目标语境桶 | 判定 |")
            w("|---|---|---|")
            for i, r in enumerate(safe_items, 1):
                w(f"| {i} | {r['phrase']} | {r['target']} | safe |")
            w("")
            w("</details>")
            w("")

    w("---")
    w("")
    w("## 风险清单汇总")
    w("")
    w("### risky(打脸风险)")
    w("")
    risky_only = [r for r in results if r["verdict"] == "risky"]
    if risky_only:
        w("| # | 垫话 | source | target | 理由 |")
        w("|---|---|---|---|---|")
        for i, r in enumerate(risky_only, 1):
            w(f"| {i} | {r['phrase']} | {r['source']} | {r['target']} | {r['reason']} |")
    else:
        w("(无)")
    w("")

    w("### unsure(边界模糊)")
    w("")
    unsure_only = [r for r in results if r["verdict"] == "unsure"]
    if unsure_only:
        w("| # | 垫话 | source | target | 理由 |")
        w("|---|---|---|---|---|")
        for i, r in enumerate(unsure_only, 1):
            w(f"| {i} | {r['phrase']} | {r['source']} | {r['target']} | {r['reason']} |")
    else:
        w("(无)")
    w("")

    w("---")
    w("")
    w("## 汇总")
    w("")
    w("| source | total | safe | risky | unsure |")
    w("|---|---|---|---|---|")
    for src in bucket_order:
        sc = counts.get(src)
        if sc:
            total = sc["safe"] + sc["risky"] + sc["unsure"]
            w(f"| {src} | {total} | {sc['safe']} | {sc['risky']} | {sc['unsure']} |")
    w(f"| **合计** | **{len(results)}** | **{total_safe}** | **{total_risky}** | **{total_unsure}** |")
    w("")

    report = "\n".join(lines)
    report_path = script_dir / "data" / f"report_{today_ts}.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"报告已落盘: {report_path}")

    # 同时输出填好的 JSON(含判定)
    judged_path = script_dir / "data" / "tasks_judged.json"
    judged = {
        "generated_at": data["generated_at"],
        "n_tasks": len(results),
        "summary": {"safe": total_safe, "risky": total_risky, "unsure": total_unsure},
        "tasks": results,
    }
    judged_path.write_text(json.dumps(judged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"判定明细已落盘: {judged_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
