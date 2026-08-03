"""垫话措辞打脸风险离线审计 — 步骤 ②:生成判定任务清单。

读入两后端 eval JSON(步骤①产出)、加载 reaction_buckets.yml,
计算易混桶对并集(eval 混淆对 ∪ 桶 desc 边界提示对),
为每条垫话 × 每个易混目标桶生成判定任务,输出 tasks.json +
report 模板 data/report_YYYY-MM-DD.md。

用法:
  .venv/bin/python .moss_ws/scripts/filler_risk_audit/main.py
  .venv/bin/python .moss_ws/scripts/filler_risk_audit/main.py \
    --qwen data/eval_qwen_20260803T141811.json \
    --stella data/eval_stella_20260803T142123.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import defaultdict
from pathlib import Path

from ghoshell_moss.contracts import LocalWorkspace
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.core.blueprint.environment import Environment

from framework.mindflow.hearing_nucleus.policy import ReactionBucketsConfig

# ── bucket desc 人工先验易混对(FEATURE.md 决策 1) ────
# 桶 desc 的"注意"段显式标注的跨桶边界,作为 eval 混淆对的补充
_PRIOR_CONFUSION_PAIRS: set[tuple[str, str]] = {
    ("DO", "ASK"),
    ("POS", "EVAL"),
    ("NEG", "EVAL"),
    ("WOW", "SOCIAL"),
    ("WOW", "ASK"),
}
# 二次提取:desc 中明确指出的其他易混对
_EXTRA_DESC_PAIRS: set[tuple[str, str]] = {
    ("ASK", "EVAL"),   # ASK desc: '我觉得这个好'是表态=EVAL
    ("POS", "NEG"),    # POS desc: 表面有'笨蛋'但整体在玩闹=POS不是NEG
    ("NEG", "ASK"),    # NEG desc: 求助=ASK
    ("EVAL", "DO"),    # EVAL desc: '帮我分析一下'=DO指令不是EVAL
    ("WOW", "POS"),    # WOW desc: 开心分享(没强调意外)=POS
    ("EVAL", "POS"),   # EVAL desc: '我觉得今天很开心'=POS分享情绪不是EVAL
}


def _store() -> YamlConfigStore:
    return YamlConfigStore(LocalWorkspace(Environment.find_workspace_path()).configs())


def _canonical(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _load_confusions(json_path: Path) -> set[tuple[str, str]]:
    """从 eval JSON 提取规范化混淆对(排除 <none>)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    pairs: set[tuple[str, str]] = set()
    for c in data.get("confusions", []):
        exp, got = c["expected"], c["got"]
        if exp == "<none>" or got == "<none>":
            continue
        pairs.add(_canonical(exp, got))
    return pairs


def _load_errors(json_path: Path) -> dict[tuple[str, str], list[str]]:
    """从 eval JSON 提取错例,按(期望,实际)分组."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for e in data.get("errors", []):
        exp, got, text = e["expected"], e["got"], e["text"]
        if got == "<none>":
            continue
        groups[(exp, got)].append(text)
    return dict(groups)


def _context_examples(
    errors: list[dict[tuple[str, str], list[str]]],
    target_bucket: str,
    max_n: int = 5,
) -> list[str]:
    """从多个 eval errors 源中取目标桶语境例句."""
    seen: set[str] = set()
    result: list[str] = []
    for err_map in errors:
        for (exp, got), texts in err_map.items():
            if exp != target_bucket:
                continue
            for t in texts:
                if t in seen:
                    continue
                seen.add(t)
                result.append(t)
                if len(result) >= max_n:
                    return result
    return result


def _generate_tasks(
    confusions: set[tuple[str, str]],
    buckets: dict,
    fallback_fillers: list[str],
    errors: list[dict[tuple[str, str], list[str]]],
) -> list[dict]:
    """生成判定任务清单:垫话 × 易混桶对 × 语境句."""
    bucket_codes = sorted(buckets.keys())
    tasks: list[dict] = []

    for code in bucket_codes:
        phrases = buckets[code].get("phrases", [])
        # 找出所有涉及本桶的易混对
        targets: set[str] = set()
        for a, b in confusions:
            if a == code and b != code:
                targets.add(b)
            elif b == code and a != code:
                targets.add(a)

        for phrase in phrases:
            for target in sorted(targets):
                ctx = _context_examples(errors, target)
                tasks.append({
                    "phrase": phrase,
                    "source": code,
                    "target": target,
                    "type": "bucket",
                    "context_examples": ctx,
                })

    # fallback_fillers: 应恒 safe(决策 1),但交叉全部 7 桶验证
    for phrase in fallback_fillers:
        for target in bucket_codes:
            ctx = _context_examples(errors, target)
            tasks.append({
                "phrase": phrase,
                "source": "fallback",
                "target": target,
                "type": "fallback",
                "context_examples": ctx,
            })

    return tasks


def _write_tasks_json(tasks: list[dict], path: Path) -> None:
    payload = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_tasks": len(tasks),
        "tasks": tasks,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"任务清单已落盘: {path} ({len(tasks)} 条)")


def _write_report_template(
    tasks: list[dict],
    confusion_sources: list[str],
    n_confusion_pairs: int,
    bucket_codes: list[str],
    path: Path,
) -> None:
    """生成 report_YYYY-MM-DD.md 模板,按桶分组,待判定回填."""
    today = datetime.date.today().isoformat()

    grouped: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        grouped[t["source"]].append(t)

    lines: list[str] = []
    w = lines.append
    w(f"# 垫话措辞打脸风险审计报告")
    w("")
    w(f"- 生成日期: {today}")
    w(f"- 任务总数: {len(tasks)} 条")
    w(f"- 易混桶对: {n_confusion_pairs} 对")
    w(f"- 混淆数据源: {', '.join(confusion_sources)}")
    w(f"- 判定方法: Claude Code 会话逐条判定,脚本不越权自动改盘")
    w("")
    w("## 判定规则")
    w("")
    w("对每条垫话 × 易混桶语境,判定 safe 或 risky:")
    w("- **safe**: 垫话措辞中性无内容,即使打在错桶的句子上也不会产生语义冲突")
    w("- **risky**: 垫话措辞带具体倾向/结论,打在错桶语境下会产生打脸(如用恭喜口吻回应负面倾诉)")
    w("- **unsure**: 边界模糊,需人工判断")
    w("")
    w("> fallback_fillers 按定义应恒 safe(决策 1)——审计即验证。")
    w("")

    for src in sorted(grouped):
        # 按 bucket 顺序(先 source bucket,最后 fallback)
        pass

    # 按 source 分组输出
    order = bucket_codes + ["fallback"]
    for src in order:
        items = grouped.get(src, [])
        if not items:
            continue
        if src == "fallback":
            w(f"## fallback_fillers(应恒 safe)")
        else:
            w(f"## {src}")
        w("")
        w("| # | 垫话 | 目标语境桶 | 语境例句 | 判定 | 理由 |")
        w("|---|---|---|---|---|---|")
        for i, t in enumerate(items, 1):
            ctx = t["context_examples"]
            ctx_str = "; ".join(ctx[:3]) if ctx else "(无)"
            w(f"| {i} | {t['phrase']} | {t['target']} | {ctx_str} | ⬜ | |")
        w("")

    w("---")
    w("")
    w("## 汇总")
    w("")
    w("| source | total | safe | risky | unsure |")
    w("|---|---|---|---|---|")
    for src in order:
        items = grouped.get(src, [])
        if items:
            w(f"| {src} | {len(items)} | | | |")
    w("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告模板已落盘: {path}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="垫话打脸风险审计 — 生成判定任务清单")
    eval_dir = Path(__file__).resolve().parent.parent / "filler_bucket_eval" / "data"
    p.add_argument(
        "--qwen", default=str(eval_dir / "eval_qwen_20260803T141811.json"),
        help="qwen 后端 eval JSON 路径",
    )
    p.add_argument(
        "--stella", default=str(eval_dir / "eval_stella_20260803T142123.json"),
        help="stella 后端 eval JSON 路径",
    )
    p.add_argument("--tasks-out", default=None, help="tasks JSON 输出路径(默认 data/tasks.json)")
    p.add_argument("--report-out", default=None, help="report 模板路径(默认 data/report_YYYY-MM-DD.md)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    script_dir = Path(__file__).resolve().parent

    qwen_path = Path(args.qwen)
    stella_path = Path(args.stella)
    for label, p in [("qwen", qwen_path), ("stella", stella_path)]:
        if not p.exists():
            raise SystemExit(f"{label} eval JSON 不存在: {p}")

    # 1. 加载混淆对并集
    qwen_conf = _load_confusions(qwen_path)
    stella_conf = _load_confusions(stella_path)
    eval_confusions = qwen_conf | stella_conf

    # 2. 合并桶 desc 人工先验易混对
    desc_pairs = _PRIOR_CONFUSION_PAIRS | _EXTRA_DESC_PAIRS
    all_confusions = eval_confusions | {_canonical(a, b) for a, b in desc_pairs}

    # 3. 加载错例句(两后端)
    errors = [
        _load_errors(qwen_path),
        _load_errors(stella_path),
    ]

    # 4. 加载垫话池
    store = _store()
    buckets_conf = store.get(ReactionBucketsConfig)
    buckets = buckets_conf.buckets
    bucket_codes = sorted(buckets.keys())
    fallback_fillers = list(buckets_conf.fallback_fillers)

    print(
        f"易混桶对: eval {len(eval_confusions)} 对 + desc {len(desc_pairs)} 对"
        f" → 并集 {len(all_confusions)} 对"
    )
    for a, b in sorted(all_confusions):
        srcs: list[str] = []
        if (a, b) in eval_confusions:
            srcs.append("eval")
        if _canonical(a, b) in {_canonical(x, y) for x, y in desc_pairs}:
            srcs.append("desc")
        print(f"  {a} ↔ {b}  ({', '.join(srcs)})")

    # 5. 生成任务
    tasks = _generate_tasks(all_confusions, buckets, fallback_fillers, errors)
    bucket_tasks = [t for t in tasks if t["type"] == "bucket"]
    fallback_tasks = [t for t in tasks if t["type"] == "fallback"]
    print(f"\n生成 {len(tasks)} 条判定任务(分桶 {len(bucket_tasks)} + fallback {len(fallback_tasks)})")

    # 6. 落盘
    tasks_out = Path(args.tasks_out) if args.tasks_out else script_dir / "data" / "tasks.json"
    _write_tasks_json(tasks, tasks_out)

    today = datetime.date.today().isoformat()
    report_out = (
        Path(args.report_out) if args.report_out
        else script_dir / "data" / f"report_{today}.md"
    )
    _write_report_template(
        tasks,
        confusion_sources=[str(qwen_path.name), str(stella_path.name)],
        n_confusion_pairs=len(all_confusions),
        bucket_codes=bucket_codes,
        path=report_out,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
