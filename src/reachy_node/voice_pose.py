"""Listening feedback — clause + thinking topics drive the head's idle pose.

**Same origin and same method as the core** (`nodes/bodies/avatar/src/mood.py`, the star core):
the same windows, the same watermarks, the same priority, only the sink differs — the star core
pushes its conclusion to the orb on screen (color + stardust), whereas here it is pushed to the
body's head and antennas (idle pose). Both sides share the same hardware-tuned watermark
parameters (1.2s tail / 4.5 chars per second / clamped to [1.5, 15] seconds); change one and
check the other.

## Three input axes

| Axis | Source | Form |
|---|---|---|
| listen | the listener node's `ClauseTopic(role="user")` | window |
| speak | **this process**'s own TTS clause splitting (`Speech.on_clause`) | local bookkeeping |
| think | the host's `ThinkingTopic` | window |

Why the speaking side goes local instead of the bus's `role="ghost"`: that path is published by
the framework's `InterleavedVoice`, which bridges the **Speech inside the host container**; this
mode's mouth lives in the **node process** (see the header of main.py), and the host one never
speaks — there will be no ghost clause on the bus. Subscribing to `Speech.on_clause` in this
process gives the same semantics: the callback fires only after that clause has **actually finished playing**.

## Priority (high → low): speak > listen > think > idle

"speak > listen" is a hard rule (the user's ruling on the star core on 2026-09-24); on the body
it guards one more layer — the speaker and the onboard mic share the same chassis, so if the
listening side could outrank the speaking side, I would strike a listening pose while talking myself.

## Two layers of input: onset uses sound pressure, semantics use clauses (added after hardware measurement on 2026-09-28)

Using clauses alone as the pose criterion produced two problems measured on the real robot
(five pose cycles within the 58 seconds at 14:50):

1. **Slow onset** — a clause is a **finalized event** (server-side VAD sentence lock + cloud round trips),
   so it takes several seconds from speaking to the first finalized clause; yet the body pose means
   "movement in front of me", which people expect to be immediate.
2. **Drops mid-speech** — the watermark is estimated from character count (`1.2s + chars/4.5`), while the
   gap between two finalized clauses can be longer, so the pose falls back to breathing mid-sentence and
   returns on the next finalized clause (measured five holds of 9.2 / 6.8 / 8.4 / 18.4 / 6.8 seconds,
   all matching `1.2 + chars/4.5`).

So the pose input has two layers, and `eval(sound_active=...)` combines them:

- **onset and hold** = sound pressure of local mic frames (criteria in `src/sound_onset.py`:
  **adaptive noise floor** + onset debounce + release hysteresis — the capture layer's fixed
  -50 dBFS `meta.is_silent` cannot be used, because on the real robot the room noise floor sits
  above it and the pose would stay stuck in listening): fast, and does not drop during speech;
- **who speaks / thinking** = clauses and `ThinkingTopic` (the speaking side is still a hard rule:
  while I am not speaking I must never be dragged into listening by my own voice).

The cost is stated plainly: sound pressure cannot tell "who is speaking" — any noise in front
triggers the pose. For a body's pose this is an acceptable trade-off: it should reflect the
movement in front of this body anyway.

## Watermark and self-wakeup

A clause is a **point event** (sent as soon as finalized, with no duration field), while the pose
needs the time surface of "this sentence is not finished yet", so the duration is estimated from
character count; and we only **stamp when the newest clause changes speaker** — other windows
churning also trigger recomputation, and if we re-stamped at the current time every round, the
speaking watermark would be extended indefinitely during speech and never fall back.

The consumer must schedule a timer by `pending_expiry()`: after a sentence finishes no further
topic will call us to recompute, and without this timer the head would stay frozen on the last pose
(the star core measured this bug: the speech ended long ago, yet it kept showing "speaking").
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

#: Pose names — same names and meanings as the core's moods, only the sink differs.
SPEAKING = "speaking"
LISTENING = "listening"
THINKING = "thinking"
IDLE = "idle"

#: The clause "still speaking" watermark: 1.2s tail margin + chars / 4.5 chars per second, clamped to [1.5, 15] seconds.
#: Too short → long sentences drop back to idle halfway; too long → the previous sentence glues the pose, making it sluggish.
_CLAUSE_TAIL = 1.2
_CLAUSE_CHARS_PER_SEC = 4.5
_CLAUSE_HOLD_MIN = 1.5
_CLAUSE_HOLD_MAX = 15.0

#: Same for gaps between thinking segments (interleaved segment gaps / reply generation gaps): no flicker.
_THINKING_HOLDOFF = 2.0


def clause_hold(text: str) -> float:
    """The "still speaking" watermark (seconds) of one clause — estimated from character count."""
    estimate = _CLAUSE_TAIL + len(text) / _CLAUSE_CHARS_PER_SEC
    return min(_CLAUSE_HOLD_MAX, max(_CLAUSE_HOLD_MIN, estimate))


class VoicePoseEvaluator:
    """clause / thinking two-way input → one pose string.

    Not a pure function — the two watermarks are time state carried across calls; apart from
    that it holds nothing: `eval()`'s return value is fully determined by window contents +
    stamp history, so it is unit-testable (construct a fake window implementing
    `values()` / `changed_at()`).

    **Threading contract**: `note_ghost_clause` may be called from any thread (the speaking-side
    callback runs on the audio worker thread); all other methods are called only on the consumer's
    event loop.
    """

    def __init__(self, clause_window: Any = None, thinking_window: Any = None) -> None:
        self.clause_window = clause_window
        self.thinking_window = thinking_window
        self._seen_clause: Any = None  # the newest clause seen last time (identity comparison, prevents duplicate stamping)
        self._local_ghost: deque[tuple[str, float]] = deque()  # speaking-side clauses from this process
        self._speaking_until = 0.0  # speak: watermark deadline (monotonic)
        self._listening_until = 0.0  # listen: watermark deadline
        self._last_thinking_at = 0.0

    # ── stamping ───────────────────────────────────────────────────────

    def note_ghost_clause(self, text: str, at: float | None = None) -> None:
        """One speaking-side clause from this process — call only after it has **actually finished playing**. May be called from any thread."""
        self._local_ghost.append((text, time.monotonic() if at is None else at))

    def _absorb_local_ghost(self) -> None:
        while self._local_ghost:
            text, at = self._local_ghost.popleft()
            self._speaking_until = max(self._speaking_until, at + clause_hold(text))

    def _absorb_clause_window(self) -> None:
        """Newest clause in the window → one watermark.

        Stamp only when **the newest one changes speaker** — any churn in the window triggers
        recomputation, and if we re-stamped at the current time every round, the watermark would be
        extended indefinitely during speech and never fall back. The arrival time uses the window's
        own `changed_at()` (which records the **actual arrival**, not this eval's timestamp).
        """
        if self.clause_window is None:
            return
        clauses = self.clause_window.values()
        if not clauses:
            return
        newest = clauses[-1]
        if newest is self._seen_clause:
            return
        self._seen_clause = newest
        role = getattr(newest, "role", "")
        at = self.clause_window.changed_at() or time.monotonic()
        until = at + clause_hold(getattr(newest, "text", ""))
        # Take max rather than overwrite: the speaking side may have both local bookkeeping and the
        # window at once, and whichever is processed later must not shorten the later watermark of the other.
        if role == "ghost":
            self._speaking_until = max(self._speaking_until, until)
        elif role == "user":
            self._listening_until = max(self._listening_until, until)

    def _thinking_active(self, now: float) -> bool:
        """Thinking path: newest is started → thinking (and keep the holdoff alive, no flicker between segments)."""
        if self.thinking_window is None:
            return False
        for topic in reversed(self.thinking_window.values()):
            if getattr(topic, "kind", "") == "started":
                self._last_thinking_at = now
                return True
            break  # newest is ended, release priority and fall through
        return (
            self._last_thinking_at > 0
            and now - self._last_thinking_at < _THINKING_HOLDOFF
        )

    # ── resolution ─────────────────────────────────────────────────────

    def eval(self, *, sound_active: bool = False) -> str:
        """Compute the pose once.

        ``sound_active``: the sound-pressure window of local mic frames (see "Two layers of input" in
        the module header) — it makes onset immediate and prevents drops during speech; the speaking
        watermark can still outrank it.
        """
        self._absorb_local_ghost()
        self._absorb_clause_window()
        now = time.monotonic()

        # 1) speaking — speaking wins. The listening side always yields during speech (hard rule).
        if now < self._speaking_until:
            return SPEAKING
        # 2) listening — sound pressure (fast) or user clause watermark (accurate), whichever holds.
        if sound_active or now < self._listening_until:
            return LISTENING
        # 3) thinking — preserved as-is, does not steal from speaking or listening.
        if self._thinking_active(now):
            return THINKING
        return IDLE

    def pending_expiry(self) -> float | None:
        """The earliest moment at which the current watermarks expire (`time.monotonic()`); None = will not change on its own.

        Used by the consumer to schedule an "expiry self-wakeup" — a clause is a point event, so after
        speaking finishes no further topic will call us to recompute.
        """
        now = time.monotonic()
        candidates = [
            t
            for t in (
                self._speaking_until,
                self._listening_until,
                (self._last_thinking_at + _THINKING_HOLDOFF)
                if self._last_thinking_at
                else 0.0,
            )
            if t > now
        ]
        return min(candidates) if candidates else None
