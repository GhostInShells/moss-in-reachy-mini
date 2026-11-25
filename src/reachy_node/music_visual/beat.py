"""Beat view — turn beat_times + playback position into the beat position the page needs.

Pure functions: no IO and no dependency on Music. The analyzed beat_times may be empty,
or non-monotonic due to librosa's estimation error; all of that is handled here so the
page does not need its own error tolerance.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence

# Beats per bar within a measure (4/4). Only used to determine "where the downbeat is", not for time calculation.
BEATS_PER_BAR = 4


def _fallback_interval(bpm: int | float) -> float:
    return 60.0 / float(bpm) if bpm and bpm > 0 else 0.0


def beat_view(
    beat_times: Sequence[float] | None,
    position_s: float,
    *,
    bpm: int | float = 0,
) -> dict:
    """Current beat position.

    - ``beat_index``: index of the last beat that has passed; -1 before the first beat.
    - ``beat_in_bar``: 0 = downbeat; -1 before the first beat starts (the page uses this to skip the dot).
    - ``since_beat`` / ``next_beat_in``: seconds since the previous beat / until the next beat; the page interpolates with these.
    - ``beat_interval``: current beat length; falls back to ``60/bpm`` when missing.

    When the timeline is dirty (non-monotonic, NaN), it handles it as "beat length falls
    back to bpm, beat position falls back to before the start" and never raises.
    """
    pos = float(position_s) if position_s and position_s > 0 else 0.0
    fallback = _fallback_interval(bpm)

    times: list[float] = []
    if beat_times:
        last = float("-inf")
        for t in beat_times:
            try:
                f = float(t)
            except (TypeError, ValueError):
                continue
            if f != f:  # NaN
                continue
            if f < last:  # Non-monotonic: drop backtracking points to keep bisect usable
                continue
            times.append(f)
            last = f

    if not times:
        return {
            "beat_index": -1,
            "beat_in_bar": -1,
            "since_beat": 0.0,
            "beat_interval": round(fallback, 4),
            "next_beat_in": 0.0,
        }

    idx = bisect.bisect_right(times, pos) - 1

    if idx < 0:
        # Before the first beat (intro).
        return {
            "beat_index": -1,
            "beat_in_bar": -1,
            "since_beat": 0.0,
            "beat_interval": round(times[1] - times[0], 4) if len(times) > 1
            else round(fallback, 4),
            "next_beat_in": round(max(0.0, times[0] - pos), 4),
        }

    since = max(0.0, pos - times[idx])
    if idx + 1 < len(times):
        interval = times[idx + 1] - times[idx]
        nxt = max(0.0, times[idx + 1] - pos)
    elif idx > 0:
        interval = times[idx] - times[idx - 1]
        nxt = 0.0
    else:
        interval = fallback
        nxt = 0.0
    if interval <= 0:
        interval = fallback

    return {
        "beat_index": idx,
        "beat_in_bar": idx % BEATS_PER_BAR,
        "since_beat": round(since, 4),
        "beat_interval": round(interval, 4),
        "next_beat_in": round(nxt, 4),
    }
