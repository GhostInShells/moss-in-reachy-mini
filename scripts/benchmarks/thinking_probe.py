"""thinking 方案端点探针: 对齐 lynn.py 的调用姿势, 在当前 ANTHROPIC_* 环境
指向的端点上对照 thinking 配置方案. 实验按"轮次"组织, 历史轮次保留可回放:

  .venv/bin/python scripts/benchmarks/thinking_probe.py           # 跑最新一轮
  .venv/bin/python scripts/benchmarks/thinking_probe.py round1    # 回放第一轮

== round1: budget vs effort 双方案对照 ==
问题: budget_tokens 在该端点是否生效? effort/adaptive 是否被接受?
结论 (deepseek-v4-pro 官方端点, 2026-07-11, N=3/组, 已记入 FEATURE.md):
  - budget_tokens 被忽略 (1024 与 16384 分布重叠, thinking_chars 中位
    11854 vs 15982) -> lynn 四档 budget 阶梯在 DeepSeek 上塌缩为一档;
  - disabled 真关思考 (0 events, ~1k tokens, 18s);
  - adaptive 被接受, effort=max 真实解锁更深思考 (~21k chars);
  - thinking 事件正常回传 handler -> _stream_thinking_to_session 外显有效;
  - max_tokens 是 thinking+正文总上限: effort=max 三次吃满 20000 全部截断.

== round2 (最新): effort 扫档 ==
问题: DeepSeek 的 effort 实档到底有几级?
文档说法: low/medium 折叠到 high, xhigh -> max, 默认 high. 用扫档证实/证伪:
  - 若 low/medium/high 三组分布重叠, xhigh/max 明显更长 -> 文档属实,
    服务端只有 high/max 两个实档;
  - 若各档单调分离 -> 文档过时, effort 是全阶梯旋钮.
统一 adaptive + anthropic_effort 姿势 (round1 已证 enabled+budget 与 adaptive
在 effort 下行为一致, 且 adaptive 才兼容 pydantic-ai 对新 Claude 模型的限制);
max_tokens 提到 32000 (round1 的 20000 被 effort=max 吃满, 三次截断).

观测: output_tokens / ThinkingPart 事件数 / thinking 字符数 / 正文字符数 /
首个 thinking token 耗时 / 首个正文 token 耗时 (语音场景 = TTS 可开始的
时刻, 即 thinking 全程结束后) / 总耗时.

对齐点 (照搬 lynn.py):
- AnthropicModel + AnthropicProvider, 配置全走 ANTHROPIC_* 环境变量;
- per-call model_settings, agent.run_stream(..., event_stream_handler=...) +
  stream_text(delta=True, debounce_by=None); stream.usage 是属性.
差异点 (实验需要): 显式大 max_tokens 排除截断干扰; 注入 AsyncAnthropic()
client (某些代理对 AnthropicProvider 自建 client 返回 401, 对 DeepSeek 官方
端点两种构造等价); 无 soul instructions / 历史 / tools; 任务跨组轮转
(round-robin) 派发, 让端点竞争均匀摊到所有组, 耗时的组间相对比较保持公平.
"""

import asyncio
import os
import statistics
import sys
import time

from anthropic import AsyncAnthropic
from anthropic.types.beta import (
    BetaThinkingConfigDisabledParam,
    BetaThinkingConfigEnabledParam,
)
from pydantic_ai import Agent
from pydantic_ai.messages import (
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    ThinkingPart,
    ThinkingPartDelta,
)
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.providers.anthropic import AnthropicProvider

N = 3
CONCURRENCY = 5

# 每轮: (max_tokens, [(组名, AnthropicModelSettings 增量), ...])
ROUNDS: dict[str, tuple[int, list[tuple[str, dict]]]] = {
    # round1: lynn 现行 budget 方案 vs effort 候选方案 (结论见模块 docstring)
    "round1": (20000, [
        ("lynn:none/flash(disabled)", {
            "anthropic_thinking": BetaThinkingConfigDisabledParam(type="disabled"),
        }),
        ("lynn:low(budget=1024)", {
            "anthropic_thinking": BetaThinkingConfigEnabledParam(type="enabled", budget_tokens=1024),
        }),
        ("lynn:max(budget=16384)", {
            "anthropic_thinking": BetaThinkingConfigEnabledParam(type="enabled", budget_tokens=16384),
        }),
        ("fix:max(budget+effort)", {
            "anthropic_thinking": BetaThinkingConfigEnabledParam(type="enabled", budget_tokens=16384),
            "anthropic_effort": "max",
        }),
        ("alt:max(adaptive+effort)", {
            "anthropic_thinking": {"type": "adaptive"},
            "anthropic_effort": "max",
        }),
    ]),
    # round2: effort 全档位扫描, 统一 adaptive 姿势
    "round2": (32000, [
        ("disabled(基线)", {
            "anthropic_thinking": BetaThinkingConfigDisabledParam(type="disabled"),
        }),
        *(
            (f"effort:{effort}", {
                "anthropic_thinking": {"type": "adaptive"},
                "anthropic_effort": effort,
            })
            for effort in ("low", "medium", "high", "xhigh", "max")
        ),
    ]),
}
LATEST = "round2"

PROMPT = (
    "在 5×5 的棋盘上最多能放置多少个互不攻击的马（国际象棋的马）？"
    "请严格证明上界，并给出达到该数量的具体构造。不要查资料，完整推理。"
)


async def one_run(
    agent: Agent, sem: asyncio.Semaphore, group: str, extra: dict, i: int, max_tokens: int
) -> dict:
    thinking_chars = 0
    thinking_events = 0
    first_think_s: float | None = None  # 首个 thinking token 到达时刻 (相对请求发出)
    first_text_s: float | None = None   # 首个正文 token 到达时刻 (语音场景 = TTS 可开始)
    t0 = 0.0

    # 镜像 LynnGhost._stream_thinking_to_session 的事件筛选逻辑
    async def handler(ctx, events) -> None:
        nonlocal thinking_chars, thinking_events, first_think_s
        async for event in events:
            if isinstance(event, PartStartEvent) and isinstance(event.part, ThinkingPart):
                thinking_events += 1
                thinking_chars += len(event.part.content or "")
                if first_think_s is None:
                    first_think_s = time.monotonic() - t0
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, ThinkingPartDelta):
                thinking_events += 1
                thinking_chars += len(event.delta.content_delta or "")
                if first_think_s is None:
                    first_think_s = time.monotonic() - t0
            elif isinstance(event, PartEndEvent) and isinstance(event.part, ThinkingPart):
                thinking_events += 1

    settings = AnthropicModelSettings(max_tokens=max_tokens, **extra)

    async with sem:
        t0 = time.monotonic()
        text_chars = 0
        try:
            async with agent.run_stream(
                user_prompt=PROMPT,
                model_settings=settings,
                event_stream_handler=handler,
            ) as stream:
                async for delta in stream.stream_text(delta=True, debounce_by=None):
                    if delta and first_text_s is None:
                        first_text_s = time.monotonic() - t0
                    text_chars += len(delta)
                usage = stream.usage  # 属性, 不是方法
        except Exception as e:
            print(f"  {group:<26} run={i} ERROR: {type(e).__name__}: {e}", flush=True)
            return {"group": group, "run": i, "error": f"{type(e).__name__}: {e}"}
        elapsed = time.monotonic() - t0

    rec = {
        "group": group,
        "run": i,
        "output_tokens": usage.output_tokens,
        "thinking_chars": thinking_chars,
        "thinking_events": thinking_events,
        "text_chars": text_chars,
        "first_think_s": round(first_think_s, 1) if first_think_s is not None else None,
        "first_text_s": round(first_text_s, 1) if first_text_s is not None else None,
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"  {group:<26} run={i} out_tokens={rec['output_tokens']:>6} "
        f"thinking_events={thinking_events:>4} thinking_chars={thinking_chars:>6} "
        f"text_chars={text_chars:>5} "
        f"1st_think={_fmt(rec['first_think_s']):>6} 1st_text={_fmt(rec['first_text_s']):>6} "
        f"{rec['elapsed_s']}s",
        flush=True,
    )
    return rec


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v}s"


def summarize(records: list[dict], groups: list[tuple[str, dict]]) -> None:
    print("\n== summary ==")
    for group, _ in groups:
        rows = [r for r in records if r["group"] == group]
        ok = [r for r in rows if "error" not in r]
        if not ok:
            err = rows[0]["error"] if rows else "no data"
            print(f"{group:<26}: 全部失败 ({err})")
            continue
        toks = [r["output_tokens"] for r in ok]
        ev = sum(r["thinking_events"] for r in ok)
        ch = [r["thinking_chars"] for r in ok]
        el = [r["elapsed_s"] for r in ok]
        ft = [r["first_text_s"] for r in ok if r["first_text_s"] is not None]
        first_text = f"{statistics.median(ft):.1f}s" if ft else "-"
        print(
            f"{group:<26}: n={len(ok)} out_tokens(min/med/max)="
            f"{min(toks)}/{statistics.median(toks):.0f}/{max(toks)} "
            f"thinking_chars(med)={statistics.median(ch):.0f} "
            f"events={ev} 1st_text(med)={first_text} "
            f"elapsed(med)={statistics.median(el):.0f}s"
        )


async def main() -> None:
    round_name = sys.argv[1] if len(sys.argv) > 1 else LATEST
    if round_name not in ROUNDS:
        print(f"未知轮次 {round_name!r}, 可选: {list(ROUNDS)}")
        raise SystemExit(2)
    max_tokens, groups = ROUNDS[round_name]

    model_name = os.environ["ANTHROPIC_MODEL"]
    print(f"endpoint={os.environ.get('ANTHROPIC_BASE_URL')} model={model_name}")
    print(f"round={round_name} groups={[g for g, _ in groups]} N={N} max_tokens={max_tokens}\n", flush=True)

    provider = AnthropicProvider(anthropic_client=AsyncAnthropic(timeout=900.0))
    model = AnthropicModel(model_name=model_name, provider=provider)
    agent = Agent(name="thinking-probe", model=model)

    sem = asyncio.Semaphore(CONCURRENCY)
    # 跨组轮转派发: 同一时刻在跑的请求来自不同组, 竞争均匀摊到所有组
    tasks = [
        one_run(agent, sem, group, extra, i, max_tokens)
        for i in range(1, N + 1)
        for group, extra in groups
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    records: list[dict] = []
    for r in results:
        if isinstance(r, BaseException):
            print(f"  UNEXPECTED: {type(r).__name__}: {r}", flush=True)
        else:
            records.append(r)
    summarize(records, groups)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
