#!/usr/bin/env python3
"""Parse MOSS debug snapshots into ghost-consistent context documents.

A snapshot JSON contains framework internals (nested dicts, field names, state
variables).  The ghost never sees those — its entire context is natural language
and CTML.  This tool extracts exactly what the ghost received (and produced) in
a given turn and formats it as a clean, readable text document.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_GHOST = "lynn"
DEFAULT_SNAPSHOT_DIR = ".moss_ws/runtime/debug_snapshots"


# ---------------------------------------------------------------------------
# Resolve snapshot paths
# ---------------------------------------------------------------------------


def _snapshot_dir(ghost: str) -> Path:
    return Path(DEFAULT_SNAPSHOT_DIR) / ghost


def _snapshot_path(ghost: str, turn_index: int) -> Path:
    return _snapshot_dir(ghost) / f"{turn_index:06d}.json"


def _all_snapshots(ghost: str) -> list[Path]:
    d = _snapshot_dir(ghost)
    if not d.is_dir():
        return []
    return sorted(p for p in d.glob("*.json") if p.name != "_counter")


def _resolve(args: argparse.Namespace) -> list[Path]:
    """Resolve CLI arguments to a list of snapshot file paths."""
    if args.last is not None:
        all_snaps = _all_snapshots(args.ghost)
        return all_snaps[-args.last :]

    if args.turn is not None:
        p = _snapshot_path(args.ghost, args.turn)
        if not p.exists():
            print(f"Snapshot not found: {p}", file=sys.stderr)
            sys.exit(1)
        return [p]

    # Direct file paths
    paths = [Path(a) for a in args.snapshots]
    for p in paths:
        if not p.exists():
            print(f"Snapshot not found: {p}", file=sys.stderr)
            sys.exit(1)
    return paths


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _h1(text: str) -> str:
    return f"\n=== {text} ===\n"


def _h2(text: str) -> str:
    return f"\n--- {text} ---\n"


def _boundary(text: str) -> str:
    return f"\n{text}\n"


def _load(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def _format_usage(usage: dict | None) -> str:
    if not usage:
        return "usage: N/A"
    return (
        f"input={usage.get('input_tokens', '?')}  "
        f"output={usage.get('output_tokens', '?')}  "
        f"total={usage.get('total_tokens', '?')}"
    )


def _format_history(snap: dict, max_turns: int | None) -> str:
    history = snap.get("history", [])
    if not history:
        return "(no history)\n"

    parts: list[str] = []
    message_count = len(history)
    display_count = message_count if max_turns is None else min(message_count, max_turns * 2)
    skip_front = message_count - display_count

    if skip_front > 0:
        parts.append(f"(... {skip_front} earlier messages omitted ...)\n")

    start = skip_front
    for i in range(start, message_count):
        msg = history[i]
        role = msg.get("role", "?")
        msg_parts = msg.get("parts", [])
        parts.append(f"--- Turn {i // 2} ({role}) ---")
        for part in msg_parts:
            if part.get("kind") == "text":
                content = part.get("content", "")
                parts.append(content)
        parts.append("")
    return "\n".join(parts)


def _format_current_input(snap: dict) -> str:
    """Format current_request.request.parts — the assembled user message."""
    request = snap.get("current_request", {}).get("request", {})
    raw_parts = request.get("parts", [])

    if not raw_parts:
        return "(no current input)\n"

    parts: list[str] = []
    parts.append(f"({len(raw_parts)} parts)\n")
    for i, part in enumerate(raw_parts):
        if part.get("kind") == "text":
            content = part.get("content", "")
            parts.append(f"[part {i}]")
            parts.append(content)
            parts.append("")
    return "\n".join(parts)


def _format_output(snap: dict) -> str:
    parts: list[str] = []

    thinking = snap.get("thinking") or ""
    parts.append("--- Thinking ---")
    parts.append(thinking if thinking.strip() else "(none)")

    tool_calls = snap.get("tool_calls") or []
    parts.append("--- Tool Calls ---")
    if tool_calls:
        parts.append(json.dumps(tool_calls, indent=2, ensure_ascii=False))
    else:
        parts.append("(none)")

    response = snap.get("response") or ""
    parts.append("--- Response ---")
    parts.append(response if response.strip() else "(none)")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Single snapshot formatting
# ---------------------------------------------------------------------------


def format_snapshot(
    snap: dict,
    *,
    include_system_prompt: bool = True,
    include_memento: bool = True,
    include_history: bool = True,
    include_current_input: bool = True,
    include_output: bool = True,
    max_history_turns: int | None = None,
) -> str:
    """Format a single snapshot as a ghost-consistent context document."""
    sections: list[str] = []

    # Metadata header
    ti = snap.get("turn_index", "?")
    ts = snap.get("timestamp", "?")
    ghost = snap.get("ghost_name", "?")
    model = snap.get("model_name", "?")
    usage = _format_usage(snap.get("usage"))
    error = snap.get("error")
    interrupted = snap.get("interrupted", False)

    header = (
        f"=== SNAPSHOT #{ti} ===\n"
        f"timestamp: {ts}\n"
        f"ghost: {ghost}  model: {model}\n"
        f"{usage}\n"
        f"error: {error}  interrupted: {interrupted}"
    )
    sections.append(header)

    # System prompt
    if include_system_prompt:
        sp = snap.get("system_prompt") or ""
        sections.append(_h1("SYSTEM PROMPT"))
        sections.append(sp)
    else:
        sections.append(_h1("SYSTEM PROMPT"))
        sections.append("(omitted — use --no-system-prompt to skip)")

    # Memento preamble
    if include_memento:
        mp = snap.get("memento_preamble") or ""
        sections.append(_h1("MEMENTO PREAMBLE"))
        sections.append(mp if mp.strip() else "(none)")
    else:
        sections.append(_h1("MEMENTO PREAMBLE"))
        sections.append("(omitted)")

    # History
    if include_history:
        history = snap.get("history", [])
        msg_count = len(history)
        sections.append(_h1(f"HISTORY ({msg_count} messages, {msg_count // 2} turns)"))
        sections.append(_format_history(snap, max_history_turns))
    else:
        sections.append(_h1("HISTORY"))
        sections.append("(omitted)")

    # Current input
    if include_current_input:
        sections.append(_h1("CURRENT INPUT"))
        sections.append(_format_current_input(snap))
    else:
        sections.append(_h1("CURRENT INPUT"))
        sections.append("(omitted)")

    # Output
    if include_output:
        sections.append(_h1("GHOST OUTPUT"))
        sections.append(_format_output(snap))

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Summary (multi-snapshot comparison)
# ---------------------------------------------------------------------------


def _response_preview(snap: dict, max_len: int = 120) -> str:
    resp = (snap.get("response") or "").replace("\n", " ")
    return resp[:max_len] + ("..." if len(resp) > max_len else "")


def _error_flag(snap: dict) -> str:
    flags = []
    if snap.get("error"):
        flags.append("ERR")
    if snap.get("interrupted"):
        flags.append("INT")
    return ",".join(flags) if flags else "OK"


def format_summary(snapshots: list[dict]) -> str:
    """Format a comparison table for multiple snapshots."""
    parts: list[str] = []
    indices = [s.get("turn_index", "?") for s in snapshots]
    parts.append(f"=== SNAPSHOT SUMMARY: {', '.join(f'#{i}' for i in indices)} ===\n")

    header = f"{'#':>5s}  {'time':>20s}  {'tokens in':>9s}  {'tokens out':>10s}  {'resp len':>8s}  {'status':>6s}  preview"
    parts.append(header)
    parts.append("-" * len(header))

    for snap in snapshots:
        ti = snap.get("turn_index", "?")
        ts = (snap.get("timestamp") or "")[11:19]  # HH:MM:SS
        usage = snap.get("usage") or {}
        inp = str(usage.get("input_tokens", "?"))
        out = str(usage.get("output_tokens", "?"))
        resp_len = len(snap.get("response") or "")
        status = _error_flag(snap)
        preview = _response_preview(snap, 60)
        parts.append(
            f"{ti:>5d}  {ts:>20s}  {inp:>9s}  {out:>10s}  {resp_len:>8d}  {status:>6s}  {preview}"
        )

    parts.append("")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse MOSS debug snapshots into ghost-consistent context documents",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "snapshots", nargs="*", default=[],
        help="One or more snapshot JSON file paths",
    )
    group.add_argument(
        "--last", type=int, metavar="N",
        help="Load the last N snapshots for the ghost",
    )
    group.add_argument(
        "--turn", type=int, metavar="N",
        help="Load a specific turn by index",
    )
    parser.add_argument(
        "--ghost", type=str, default=DEFAULT_GHOST,
        help=f"Ghost name (default: {DEFAULT_GHOST})",
    )
    parser.add_argument(
        "--no-system-prompt", action="store_true",
        help="Omit the system prompt from output",
    )
    parser.add_argument(
        "--no-memento", action="store_true",
        help="Omit the memento preamble from output",
    )
    parser.add_argument(
        "--no-history", action="store_true",
        help="Omit history messages from output",
    )
    parser.add_argument(
        "--no-current-input", action="store_true",
        help="Omit the current turn input from output",
    )
    parser.add_argument(
        "--no-output", action="store_true",
        help="Omit the ghost output (thinking/response) from output",
    )
    parser.add_argument(
        "--max-history", type=int, metavar="N",
        help="Limit history to the last N turns (default: all)",
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Output a summary table only (for multi-snapshot comparison)",
    )
    parser.add_argument(
        "--output", type=str, metavar="PATH",
        help="Write output to a file instead of stdout",
    )

    args = parser.parse_args()

    if not args.snapshots and args.last is None and args.turn is None:
        parser.print_help()
        sys.exit(1)

    paths = _resolve(args)
    snapshots = [_load(p) for p in paths]

    # Route output
    out = open(args.output, "w") if args.output else sys.stdout
    try:
        if args.summary:
            out.write(format_summary(snapshots))
        elif len(snapshots) == 1:
            out.write(format_snapshot(
                snapshots[0],
                include_system_prompt=not args.no_system_prompt,
                include_memento=not args.no_memento,
                include_history=not args.no_history,
                include_current_input=not args.no_current_input,
                include_output=not args.no_output,
                max_history_turns=args.max_history,
            ))
            out.write("\n")
        else:
            # Multi-snapshot: summary first, then each full context
            out.write(format_summary(snapshots))
            for snap in snapshots:
                out.write("\n")
                out.write(format_snapshot(
                    snap,
                    include_system_prompt=not args.no_system_prompt,
                    include_memento=not args.no_memento,
                    include_history=not args.no_history,
                    include_current_input=not args.no_current_input,
                    include_output=not args.no_output,
                    max_history_turns=args.max_history,
                ))
                out.write("\n")
    finally:
        if args.output:
            out.close()


if __name__ == "__main__":
    main()
