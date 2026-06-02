"""Choreography performers for each body module.

Each performer implements the ChoreographyPerformer protocol defined in
music_engine.py.  When a new body module is added (robot arm, robot dog,
etc.), write a performer class for it and register it in Music.__init__.
The engine needs zero changes.
"""

import asyncio
import logging
import random

from ghoshell_moss.core.concepts.channel import ChannelRuntime
from moss_in_reachy_mini.components.music_engine import BeatInfo, VALID_MOODS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _pick(pool: list[str], avoid: str | None = None) -> str:
    """Pick from *pool*, avoiding *avoid* when the pool has alternatives."""
    if not pool:
        return ""
    if len(pool) == 1:
        return pool[0]
    candidates = [x for x in pool if x != avoid]
    return random.choice(candidates) if candidates else random.choice(pool)


def _die_roll(prob: float) -> bool:
    return random.random() < prob


# ---------------------------------------------------------------------------
# Body — dance + emotion
# ---------------------------------------------------------------------------

_INTRO_DANCES = ["side_to_side_sway", "head_tilt_roll", "pendulum_swing"]
_VERSE_DANCES = ["groovy_sway_and_roll", "simple_nod", "uh_huh_tilt", "side_glance_flick"]
_CHORUS_DANCES = ["headbanger_combo", "chicken_peck", "neck_recoil", "grid_snap", "sharp_side_tilt", "chin_lead"]
_BRIDGE_DANCES = ["side_glance_flick", "uh_huh_tilt", "simple_nod", "pendulum_swing", "grid_snap"]
_OUTRO_DANCES = ["side_to_side_sway", "pendulum_swing", "simple_nod", "head_tilt_roll"]

_DANCE_POOLS: dict[str, list[str]] = {
    "intro": _INTRO_DANCES,
    "verse": _VERSE_DANCES,
    "chorus": _CHORUS_DANCES,
    "bridge": _BRIDGE_DANCES,
    "outro": _OUTRO_DANCES,
}

_INTRO_EMOTIONS = ["🧘", "😊", "🤔", "👀", "😶", "🧏"]
_VERSE_EMOTIONS = ["😊", "😎", "😏", "🎵", "✨", "🎶", "😌", "🤗"]
_CHORUS_EMOTIONS = ["😲", "🤩", "⚡", "🔥", "🥳", "💀", "😤", "🫨"]
_BRIDGE_EMOTIONS = ["😐", "😟", "🤔", "🧘", "😌", "🙄", "😏"]
_OUTRO_EMOTIONS = ["😌", "🧘", "🙏", "✨", "😊", "😴"]

_EMOTION_POOLS: dict[str, list[str]] = {
    "intro": _INTRO_EMOTIONS,
    "verse": _VERSE_EMOTIONS,
    "chorus": _CHORUS_EMOTIONS,
    "bridge": _BRIDGE_EMOTIONS,
    "outro": _OUTRO_EMOTIONS,
}

# Per-mood probabilities for dance and emotion
_DANCE_PROB: dict[str, float] = {
    "intro": 0.15, "verse": 0.45, "chorus": 0.65, "bridge": 0.35, "outro": 0.15,
}
_EMOTION_PROB: dict[str, float] = {
    "intro": 0.30, "verse": 0.25, "chorus": 0.50, "bridge": 0.35, "outro": 0.45,
}
_CHAIN_EMOTION_PROB: dict[str, float] = {
    "intro": 0.0, "verse": 0.05, "chorus": 0.30, "bridge": 0.10, "outro": 0.05,
}


class BodyPerformer:
    name = "body"

    def __init__(self, body):
        self._body = body
        self._last_dance: str | None = None
        self._last_emotion: str | None = None

    def is_available(self) -> bool:
        return self._body is not None

    def get_available_moods(self) -> set[str]:
        return VALID_MOODS

    def wants_to_act(self, mood: str, beat: BeatInfo) -> bool:
        return _die_roll(_DANCE_PROB.get(mood, 0.3)) or _die_roll(_EMOTION_PROB.get(mood, 0.3))

    async def act(self, mood: str, beat: BeatInfo, runtime: ChannelRuntime) -> None:
        if self._body is None:
            return

        if _die_roll(_DANCE_PROB.get(mood, 0.3)):
            await self._do_dance(mood, runtime)
        elif _die_roll(_EMOTION_PROB.get(mood, 0.3)):
            count = 1
            if _die_roll(_CHAIN_EMOTION_PROB.get(mood, 0.1)):
                count = 2
            for _ in range(count):
                await self._do_emotion(mood, runtime)

    async def _do_dance(self, mood: str, runtime: ChannelRuntime) -> None:
        pool = _DANCE_POOLS.get(mood, _VERSE_DANCES)
        name = _pick(pool, self._last_dance)
        self._last_dance = name
        try:
            await runtime.execute_command("dance", kwargs={"name": name})
        except Exception:
            logger.exception("BodyPerformer dance(%s) failed", name)

    async def _do_emotion(self, mood: str, runtime: ChannelRuntime) -> None:
        pool = _EMOTION_POOLS.get(mood, _VERSE_EMOTIONS)
        emoji = _pick(pool, self._last_emotion)
        self._last_emotion = emoji
        try:
            await runtime.execute_command("emotion", kwargs={"emoji": emoji})
        except Exception:
            logger.exception("BodyPerformer emotion(%s) failed", emoji)


# ---------------------------------------------------------------------------
# Head — head_move (yaw / pitch)
# ---------------------------------------------------------------------------

_HEAD_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "intro":   {"yaw": (-15, 15), "pitch": (-10, 10)},
    "verse":   {"yaw": (-30, 30), "pitch": (-20, 15)},
    "chorus":  {"yaw": (-50, 50), "pitch": (-35, 30)},
    "bridge":  {"yaw": (-35, 35), "pitch": (-25, 20)},
    "outro":   {"yaw": (-15, 15), "pitch": (-10, 10)},
}
_HEAD_PROB: dict[str, float] = {
    "intro": 0.35, "verse": 0.45, "chorus": 0.55, "bridge": 0.50, "outro": 0.30,
}


class HeadPerformer:
    name = "head"

    def __init__(self, head):
        self._head = head

    def is_available(self) -> bool:
        return self._head is not None

    def get_available_moods(self) -> set[str]:
        return VALID_MOODS

    def wants_to_act(self, mood: str, beat: BeatInfo) -> bool:
        return _die_roll(_HEAD_PROB.get(mood, 0.4))

    async def act(self, mood: str, beat: BeatInfo, runtime: ChannelRuntime) -> None:
        if self._head is None:
            return
        r = _HEAD_RANGES.get(mood, _HEAD_RANGES["verse"])
        yaw = round(random.uniform(*r["yaw"]), 1)
        pitch = round(random.uniform(*r["pitch"]), 1)
        dur = round(beat.beat_duration * 2, 2)
        try:
            await runtime.execute_command("head_move", kwargs={"yaw": yaw, "pitch": pitch, "duration": dur})
        except Exception:
            logger.exception("HeadPerformer move failed")


# ---------------------------------------------------------------------------
# Antennas — antennas_move
# ---------------------------------------------------------------------------

_ANTENNAS_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "intro":   {"left": (0, 0.3), "right": (0, 0.3)},
    "verse":   {"left": (0, 0.6), "right": (0, 0.6)},
    "chorus":  {"left": (0, 1.0), "right": (0, 1.0)},
    "bridge":  {"left": (0, 0.7), "right": (0, 0.7)},
    "outro":   {"left": (0, 0.3), "right": (0, 0.3)},
}
_ANTENNAS_PROB: dict[str, float] = {
    "intro": 0.40, "verse": 0.50, "chorus": 0.60, "bridge": 0.55, "outro": 0.35,
}


class AntennasPerformer:
    name = "antennas"

    def __init__(self, antennas):
        self._antennas = antennas

    def is_available(self) -> bool:
        return self._antennas is not None

    def get_available_moods(self) -> set[str]:
        return VALID_MOODS

    def wants_to_act(self, mood: str, beat: BeatInfo) -> bool:
        return _die_roll(_ANTENNAS_PROB.get(mood, 0.5))

    async def act(self, mood: str, beat: BeatInfo, runtime: ChannelRuntime) -> None:
        if self._antennas is None:
            return
        r = _ANTENNAS_RANGES.get(mood, _ANTENNAS_RANGES["verse"])
        left = round(random.uniform(*r["left"]), 2)
        right = round(random.uniform(*r["right"]), 2)
        dur = round(beat.beat_duration * 2, 2)
        try:
            await runtime.execute_command("antennas_move", kwargs={"left": left, "right": right, "duration": dur})
        except Exception:
            logger.exception("AntennasPerformer move failed")


# ---------------------------------------------------------------------------
# RGB — WS2812 bpm_flash
# ---------------------------------------------------------------------------

_RGB_MODES: dict[str, list[str]] = {
    "intro":   ["running", "chase_clear", "bounce", "gradient", "fire"],
    "verse":   ["gradient", "alter", "cylon", "fire", "rainbow_pulse"],
    "chorus":  ["all", "disco", "strobe", "meteor", "sparkle", "rainbow_pulse", "running"],
    "bridge":  ["heartbeat", "rainbow_pulse", "fire", "gradient", "cylon"],
    "outro":   ["fire", "gradient", "rainbow_pulse", "chase_clear", "running"],
}
_RGB_PROB: dict[str, float] = {
    "intro": 0.40, "verse": 0.55, "chorus": 0.85, "bridge": 0.60, "outro": 0.35,
}


class RGBPerformer:
    name = "rgb"

    def __init__(self, rgb_channel=None):
        self._rgb = rgb_channel

    def is_available(self) -> bool:
        return self._rgb is not None

    def get_available_moods(self) -> set[str]:
        return VALID_MOODS

    def wants_to_act(self, mood: str, beat: BeatInfo) -> bool:
        # Only fire RGB on the first beat of each bar to avoid flickering
        if beat.beat_in_bar != 0:
            return False
        return _die_roll(_RGB_PROB.get(mood, 0.5))

    async def act(self, mood: str, beat: BeatInfo, runtime: ChannelRuntime) -> None:
        if self._rgb is None:
            return
        pool = _RGB_MODES.get(mood, _RGB_MODES["verse"])
        mode = random.choice(pool)
        dur = round(beat.beat_duration * 12, 1)  # ~3 bars
        try:
            await runtime.execute_command("bpm_flash", kwargs={"bpm": beat.bpm, "mode": mode, "duration": dur})
        except Exception:
            logger.exception("RGBPerformer bpm_flash(%s) failed", mode)
