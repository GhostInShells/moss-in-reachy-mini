"""Local mic frames → "someone in front of me is talking right now" — adaptive noise level + onset debounce + release hysteresis.

## Why not the capture layer's `meta.is_silent`

That is a **fixed** threshold for turn-taking/key-tap detection
(`body_mic_capture._SILENCE_THRESHOLD_DB = -50 dBFS`). Using it as the onset criterion for the
pose is far too sensitive: on the real robot room noise, fans and keyboards all sit above
-50, so the head stayed stuck in "listening" (the user's own words during a 2026-09-28 hardware
test: "he feels way too sensitive, feels like he's always in listening feedback").

## Criteria

This module serves one thing only — **body presentation** — so what it needs is "clearly louder
than when I am quiet", not absolute calibration. The threshold = **noise level + `margin_db`**,
where the noise level is estimated as follows:

- **Only frames that "don't look like voice" update it** (only frames below the current threshold
  qualify) — voice cannot push it up, so a long conversation never turns its own speech into
  "background";
- **Symmetric exponential average** (`floor_tau_s`) — tracks the **normal state**.
  Both earlier mistakes are recorded here: the first version took the minimum (only falls, never
  rises), and hardware immediately exposed it — measured `[rms=-57.8 floor=-66.7]`, where the room
  normal was -58 but the floor settled at -66.7, making the threshold only 1 dB above normal, so
  one soft sound crossed it; the second version's "sink fast, rise slow" likewise pushed the
  equilibrium close to the minimum (alternating -66/-58 converges to ≈ -65). **The equilibrium of a
  symmetric average is the normal state itself.**
- **Onset debounce**: only recognized after staying above the threshold for `onset_ms` straight — a
  single key press or a sharp click is not enough;
- **Release hysteresis**: drops only `hold_s` seconds after the last "sound" — breathing pauses
  between sentences do not flicker.

## Known boundaries (deliberate trade-offs)

A sound source that stays above the threshold (**fan, music, air conditioner**) cannot be told
apart from "a person" at this layer and counts as "speaking", leaving the pose stuck in listening.
That is the limit of this layer — distinguishing speakers needs voiceprints. What should really
backstop this is the layer above: **sound pressure only handles onset; long holds should be
corroborated by clauses (ASR finalization)** — that step is not done yet.
"""

from __future__ import annotations

import math
from typing import Optional

__all__ = ["SoundOnset"]


class SoundOnset:
    """Small stateful criterion: feed it once per frame and ask at any time "does this count as someone speaking now?".

    **Threading contract**: `feed` runs on the capture thread, while `active` / properties are read
    on the event loop — only scalars are shared, the reader tolerates one frame of lag, and no lock is used.
    """

    def __init__(
        self,
        *,
        margin_db: float = 12.0,
        floor_tau_s: float = 1.0,
        onset_ms: float = 80.0,
        hold_s: float = 1.0,
    ) -> None:
        self.margin_db = margin_db
        self.floor_tau_s = floor_tau_s
        self.onset_s = onset_ms / 1000.0
        self.hold_s = hold_s
        self._noise_db: Optional[float] = None  # None = not calibrated yet (the first frame calibrates it)
        self._over_since: Optional[float] = None  # start of the current "above threshold" run
        self._last_active = 0.0
        self._last_feed = 0.0
        self.level_db = 0.0                     # level of the most recent frame (for diagnostics)
        self._peak_db = -math.inf               # peak since the last reset_peak (for threshold tuning)

    # ── feeding (capture thread) ──

    def feed(self, rms_db: float, now: float) -> None:
        self.level_db = rms_db
        if rms_db > self._peak_db:
            self._peak_db = rms_db
        dt = max(0.0, min(now - self._last_feed, 1.0)) if self._last_feed else 0.0
        self._last_feed = now

        if self._noise_db is None:
            self._noise_db = rms_db       # first frame calibrates; this frame does not decide onset
            return

        above = rms_db > self.threshold_db

        if not above:
            # Track the noise level only on frames that "don't look like voice"; symmetric average → the equilibrium is the normal state itself.
            alpha = min(1.0, dt / self.floor_tau_s) if dt > 0 else 0.0
            self._noise_db += (rms_db - self._noise_db) * alpha

        # Onset debounce: counts as "sound right now" only after staying above the threshold for onset_s.
        if above:
            if self._over_since is None:
                self._over_since = now
            if now - self._over_since >= self.onset_s:
                self._last_active = now
        else:
            self._over_since = None

    # ── resolution (event loop) ──

    def active(self, now: float) -> bool:
        """Whether it counts as "someone in front of me is speaking" right now (including the hold release hysteresis)."""
        return self._last_active > 0 and now - self._last_active < self.hold_s

    @property
    def floor_db(self) -> float:
        """Current noise level (dBFS); returns 0 before any frame has been fed."""
        return self._noise_db if self._noise_db is not None else 0.0

    @property
    def threshold_db(self) -> float:
        """Current onset threshold (dBFS) = noise level + margin."""
        return self.floor_db + self.margin_db

    def reset_peak(self) -> float:
        """Take the "highest level since the last call" and reset it — used for "how high did this listening window peak".

        It is the **sole evidence for tuning the threshold**: compare the peak of real speech against
        the noise level and there is no need to guess how large the margin should be.
        """
        peak, self._peak_db = self._peak_db, -math.inf
        return peak if peak > -math.inf else 0.0
