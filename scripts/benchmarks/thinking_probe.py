"""thinking 方案端点探针: 对齐 lynn.py 的调用姿势, 在当前 ANTHROPIC_* 环境
指向的端点上对照两套 thinking 方案:

A. lynn 现行方案 (_thinking_settings 原样复刻):
   - none/flash -> anthropic_thinking disabled
   - low~max    -> anthropic_thinking enabled + budget_tokens (1024/16384)
B. effort 方案 (候选改法):
   - fix  = enabled + budget 之上叠加 anthropic_effort="max"
            (lynn 最小改动: 保留 budget 兼容老 Claude, effort 给 DeepSeek/新模型)
   - alt  = adaptive + anthropic_effort="max"
            (pydantic-ai 对 claude-fable-5 等新 Anthropic 模型的推荐姿势;
            DeepSeek 是否认 adaptive 正是要测的)

观测: output_tokens / ThinkingPart 事件数 / thinking 字符数 / 正文字符数 / 耗时.
判读:
  - budget 生效  -> lynn:low 组被压在 ~1024, lynn:max 组显著更长;
  - budget 忽略  -> lynn:low 与 lynn:max 分布重叠 (DeepSeek 官方文档的说法);
  - effort 生效  -> fix:max / alt:max 显著长于 lynn:low;
  - thinking 外显 -> thinking_events > 0 说明 _stream_thinking_to_session 有输入.

对齐点 (照搬 lynn.py):
- AnthropicModel + AnthropicProvider, 配置全走 ANTHROPIC_* 环境变量;
- per-call model_settings, agent.run_stream(..., event_stream_handler=...) +
  stream_text(delta=True, debounce_by=None); stream.usage 是属性.
差异点 (实验需要): 显式 max_tokens=20000 排除截断干扰; 注入 AsyncAnthropic()
client (某些代理对 AnthropicProvider 自建 client 返回 401, 对 DeepSeek 官方
端点两种构造等价); 无 soul instructions / 历史 / tools.

用法: 在目标终端 (确认 echo $ANTHROPIC_MODEL 是想测的模型) 里运行
  .venv/bin/python scripts/benchmarks/thinking_probe.py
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

MAX_TOKENS = 20000
N = 3
CONCURRENCY = 3

# (组名, AnthropicModelSettings 增量)
GROUPS: list[tuple[str, dict]] = [
    # A. lynn 现行方案原样
    ("lynn:none/flash(disabled)", {
        "anthropic_thinking": BetaThinkingConfigDisabledParam(type="disabled"),
    }),
    ("lynn:low(budget=1024)", {
        "anthropic_thinking": BetaThinkingConfigEnabledParam(type="enabled", budget_tokens=1024),
    }),
    ("lynn:max(budget=16384)", {
        "anthropic_thinking": BetaThinkingConfigEnabledParam(type="enabled", budget_tokens=16384),
    }),
    # B. effort 方案
    ("fix:max(budget+effort)", {
        "anthropic_thinking": BetaThinkingConfigEnabledParam(type="enabled", budget_tokens=16384),
        "anthropic_effort": "max",
    }),
    ("alt:max(adaptive+effort)", {
        "anthropic_thinking": {"type": "adaptive"},
        "anthropic_effort": "max",
    }),
]

PROMPT = (
    "在 5×5 的棋盘上最多能放置多少个互不攻击的马（国际象棋的马）？"
    "请严格证明上界，并给出达到该数量的具体构造。不要查资料，完整推理。"
)


async def one_run(agent: Agent, sem: asyncio.Semaphore, group: str, extra: dict, i: int) -> dict:
    thinking_chars = 0
    thinking_events = 0

    # 镜像 LynnGhost._stream_thinking_to_session 的事件筛选逻辑
    async def handler(ctx, events) -> None:
        nonlocal thinking_chars, thinking_events
        async for event in events:
            if isinstance(event, PartStartEvent) and isinstance(event.part, ThinkingPart):
                thinking_events += 1
                thinking_chars += len(event.part.content or "")
            elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, ThinkingPartDelta):
                thinking_events += 1
                thinking_chars += len(event.delta.content_delta or "")
            elif isinstance(event, PartEndEvent) and isinstance(event.part, ThinkingPart):
                thinking_events += 1

    settings = AnthropicModelSettings(max_tokens=MAX_TOKENS, **extra)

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
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"  {group:<26} run={i} out_tokens={rec['output_tokens']:>6} "
        f"thinking_events={thinking_events:>4} thinking_chars={thinking_chars:>6} "
        f"text_chars={text_chars:>5} {rec['elapsed_s']}s",
        flush=True,
    )
    return rec


def summarize(records: list[dict]) -> None:
    print("\n== summary ==")
    for group, _ in GROUPS:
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
        print(
            f"{group:<26}: n={len(ok)} out_tokens(min/med/max)="
            f"{min(toks)}/{statistics.median(toks):.0f}/{max(toks)} "
            f"thinking_chars(med)={statistics.median(ch):.0f} "
            f"events={ev} elapsed(med)={statistics.median(el):.0f}s"
        )


async def main() -> None:
    model_name = os.environ["ANTHROPIC_MODEL"]
    print(f"endpoint={os.environ.get('ANTHROPIC_BASE_URL')} model={model_name}")
    print(f"groups={[g for g, _ in GROUPS]} N={N} max_tokens={MAX_TOKENS}\n", flush=True)

    provider = AnthropicProvider(anthropic_client=AsyncAnthropic(timeout=900.0))
    model = AnthropicModel(model_name=model_name, provider=provider)
    agent = Agent(name="thinking-probe", model=model)

    sem = asyncio.Semaphore(CONCURRENCY)
    tasks = [
        one_run(agent, sem, group, extra, i)
        for group, extra in GROUPS
        for i in range(1, N + 1)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    records: list[dict] = []
    for r in results:
        if isinstance(r, BaseException):
            print(f"  UNEXPECTED: {type(r).__name__}: {r}", flush=True)
        else:
            records.append(r)
    summarize(records)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
