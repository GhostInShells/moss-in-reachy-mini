"""Body-agnostic choreography engine.

The engine coordinates ChoreographyPerformer instances discovered at
runtime.  It knows nothing about specific body parts — each performer
decides its own mood→action mapping and execution strategy.
"""

import asyncio
import logging
import random
from dataclasses import dataclass, field
from typing import Protocol

from ghoshell_moss.core.concepts.channel import ChannelRuntime

logger = logging.getLogger(__name__)

# Shared mood vocabulary.  Ghost outputs section names with optional
# "_energy" suffix; performers declare which moods they respond to.
VALID_MOODS = {
    "intro", "verse", "chorus", "bridge", "outro",
}


@dataclass
class BeatInfo:
    bar_index: int
    beat_in_bar: int       # 0–3, which beat in the 4-beat bar
    beat_duration: float    # seconds per beat
    bpm: int


def _resolve_mood(label: str) -> str:
    """Strip energy suffix and validate.  Falls back to 'verse'."""
    for mood in VALID_MOODS:
        if label.startswith(mood):
            return mood
    return "verse"


# ---------------------------------------------------------------------------
# Performer protocol
# ---------------------------------------------------------------------------

class ChoreographyPerformer(Protocol):
    """Contract that every body module must fulfil to participate in choreography."""

    name: str

    def is_available(self) -> bool:
        """Return True if this performer's hardware is present and ready."""
        ...

    def get_available_moods(self) -> set[str]:
        """Return the set of mood names (from VALID_MOODS) this performer handles."""
        ...

    def wants_to_act(self, mood: str, beat: BeatInfo) -> bool:
        """Return True if the performer wants to act this bar.

        Each performer maintains its own probability tables per mood.
        The engine calls this once per bar.
        """
        ...

    async def act(self, mood: str, beat: BeatInfo, runtime: ChannelRuntime) -> None:
        """Execute one or more actions via the Shell command queue.

        Implementations MUST use runtime.execute_command() — never
        directly call hardware APIs.
        """
        ...


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

@dataclass
class _EngineState:
    performers: list[ChoreographyPerformer] = field(default_factory=list)
    last_action: dict[str, str] = field(default_factory=dict)  # perf_name → last name
    cancelled: bool = False
    runtime: ChannelRuntime | None = None


class ChoreographyEngine:
    """Beat-synchronised dispatcher — body-agnostic."""

    def __init__(self, performers: list[ChoreographyPerformer] | None = None):
        self._performers: list[ChoreographyPerformer] = performers or []

    # -- public ---------------------------------------------------------------

    async def run(
        self,
        bpm: int,
        duration_s: float,
        mood_map: list[dict] | None = None,
        runtime: ChannelRuntime | None = None,
    ) -> None:
        """Main loop: divide song into 4-beat bars, ask each available performer per bar.

        *mood_map* is an optional list of ``{"mood": str, "end_beat": int}``
        sections produced by Ghost.  The engine resolves the current mood
        from the bar's position in the song.  When absent, a simple default
        progression based on song duration is used.

        *runtime* is the MOSS ChannelRuntime used to execute motor commands
        through the serialised command queue, preventing motor conflicts.
        """
        beat_dur = 60.0 / bpm if bpm > 0 else 0.5
        bar_dur = beat_dur * 4
        total_beats = int(duration_s / beat_dur) if beat_dur > 0 else 0

        available = [p for p in self._performers if p.is_available()]
        if not available:
            return

        state = _EngineState(performers=available, runtime=runtime)

        bar_index = 0
        try:
            while not state.cancelled:
                current_beat = int(bar_index * 4)
                if current_beat >= total_beats:
                    break

                mood = self._resolve_mood(current_beat, mood_map)
                beat = BeatInfo(
                    bar_index=bar_index,
                    beat_in_bar=bar_index % 4,
                    beat_duration=beat_dur,
                    bpm=bpm,
                )

                for perf in available:
                    if mood not in perf.get_available_moods():
                        continue
                    if perf.wants_to_act(mood, beat):
                        try:
                            await perf.act(mood, beat, state.runtime)
                        except Exception:
                            logger.exception(
                                "Performer %s failed during act() — mood=%s", perf.name, mood
                            )

                await asyncio.sleep(bar_dur)
                bar_index += 1

        except asyncio.CancelledError:
            pass
        finally:
            state.cancelled = True

    @staticmethod
    def _resolve_mood(beat: int, mood_map: list[dict] | None) -> str:
        if not mood_map:
            return _default_mood(beat)
        section = "verse"
        for entry in mood_map:
            if beat < entry["end_beat"]:
                section = entry.get("mood", "verse")
                break
            section = entry.get("mood", "verse")
        return _resolve_mood(section)

    # -- performer management -------------------------------------------------

    def add_performer(self, performer: ChoreographyPerformer) -> None:
        self._performers.append(performer)

    @property
    def performers(self) -> list[ChoreographyPerformer]:
        return list(self._performers)


# ---------------------------------------------------------------------------
# Default mood progression (used when Ghost provides no mood_map)
# ---------------------------------------------------------------------------

def _default_mood(beat: int) -> str:
    """Simple proportional progression: intro → verse → chorus → bridge → outro."""
    if beat < 32:           # ~ 0–16 s  at 120 BPM
        return "intro"
    elif beat < 128:         # ~ 16–64 s
        return "verse"
    elif beat < 192:         # ~ 64–96 s
        return "chorus"
    elif beat < 256:         # ~ 96–128 s
        return "bridge"
    else:
        return "outro"
