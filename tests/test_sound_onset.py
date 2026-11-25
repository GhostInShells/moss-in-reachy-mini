"""Contract of the onset criterion — adaptive noise floor / onset debounce / release hysteresis.

These assertions guard the fix for the real-device feedback from 2026-09-28
("feels too sensitive, seems to be listening constantly"):

1. **Room fluctuation must not trigger** — on the real device the room fluctuates between
   -66..-58 dBFS; the noise floor must track the "typical" level (around -60), not drop to the
   quietest instant (the first version took the minimum, so the floor landed at -66.7 and the
   threshold was only 1dB above typical — a faint sound crossed it, still "constantly listening");
2. Only clearly louder than typical triggers, and it must be **continuous** for `onset_ms`
   (a single keystroke / one crisp click isn't enough);
3. After stopping there is still `hold_s` hysteresis — breaths between sentences don't cause flicker;
4. **A long conversation must not lift the noise floor**: while speech stays above the threshold
   it must not be updated (otherwise a long talk would turn itself into "background noise" and
   the pose would drop mid-way).
"""

import pytest

from reachy_node.sound_onset import SoundOnset

_SILENT = -66.0   # quiet room (lowest real-device level)
_AMBIENT = -58.0  # typical room (measured on real device)
_SPEECH = -32.0   # speech


def _feed_n(
    onset: SoundOnset, db: float, *, start: float, seconds: float, step: float = 0.05
) -> float:
    """Feed one frame every `step` seconds for `seconds` seconds, returning the end time."""
    now = start
    end = start + seconds
    while now < end:
        onset.feed(db, now)
        now += step
    return now


def test_fluctuating_ambient_never_trips():
    """Regression: room fluctuates between -66..-58 → noise floor tracks typical, threshold above typical, no trigger."""
    onset = SoundOnset()
    now = 100.0
    for _ in range(40):                      # 4 seconds of fluctuation
        onset.feed(_AMBIENT, now)
        now += 0.05
        onset.feed(_SILENT, now)
        now += 0.05

    assert onset.floor_db == pytest.approx(-62.0, abs=3.0)   # tracks the typical (mean), not the minimum
    assert onset.threshold_db > _AMBIENT + 4.0               # threshold stays above typical
    assert onset.active(now) is False

    # a blip 3dB louder than typical (the old version went into listening)
    now = _feed_n(onset, -55.0, start=now, seconds=0.3)
    assert onset.active(now) is False

    # only speech is recognized
    now = _feed_n(onset, _SPEECH, start=now, seconds=0.3)
    assert onset.active(now) is True


def test_steady_ambient_never_trips():
    onset = SoundOnset()
    end = _feed_n(onset, -52.0, start=100.0, seconds=3.0)
    assert onset.active(end) is False
    assert onset.floor_db == pytest.approx(-52.0, abs=0.5)


def test_speech_above_floor_trips_after_onset():
    onset = SoundOnset()
    now = _feed_n(onset, -52.0, start=100.0, seconds=1.0)
    assert onset.active(now) is False

    # onset: threshold = noise floor + 12dB, speech is 20dB above it — but must hold for 80ms straight
    onset.feed(-32.0, now)
    assert onset.active(now) is False            # one frame isn't enough
    onset.feed(-32.0, now + 0.05)
    assert onset.active(now + 0.05) is False     # 50ms still not enough
    onset.feed(-32.0, now + 0.10)
    assert onset.active(now + 0.10) is True      # 100ms continuous → recognized


def test_single_click_does_not_trip():
    """A single crisp click (shorter than the onset debounce) does not trigger."""
    onset = SoundOnset()
    now = _feed_n(onset, -52.0, start=100.0, seconds=0.5)
    onset.feed(-10.0, now)                       # single-frame spike
    assert onset.active(now) is False
    now = _feed_n(onset, -52.0, start=now + 0.05, seconds=0.3)
    assert onset.active(now) is False


def test_hold_keeps_active_then_releases():
    """For hold_s after stopping it still counts as "speaking"; it only falls afterward."""
    onset = SoundOnset(hold_s=1.0)
    now = _feed_n(onset, -52.0, start=100.0, seconds=0.5)
    now = _feed_n(onset, -32.0, start=now, seconds=1.0)
    assert onset.active(now) is True

    assert onset.active(now + 0.9) is True       # within hysteresis (breaths don't flicker)
    assert onset.active(now + 1.1) is False


def test_loud_monologue_does_not_raise_the_noise_level():
    """Long conversation: speech stays above the threshold → noise floor is frozen, sensitivity isn't lost over a long talk."""
    onset = SoundOnset()
    now = _feed_n(onset, -52.0, start=100.0, seconds=1.0)
    floor_before = onset.floor_db

    end = _feed_n(onset, _SPEECH, start=now, seconds=30.0)
    assert onset.floor_db == pytest.approx(floor_before, abs=1e-6)
    assert onset.active(end) is True             # still "speaking" at the 30th second


def test_quieter_room_lowers_the_noise_level():
    """Room quiets down → noise floor sinks accordingly (sensitivity restored)."""
    onset = SoundOnset()
    now = _feed_n(onset, -40.0, start=100.0, seconds=2.0)
    assert onset.threshold_db == pytest.approx(-28.0, abs=0.5)

    now = _feed_n(onset, _SILENT, start=now, seconds=3.0)
    assert onset.floor_db < -60.0                              # it followed down

    # after sinking, even a much quieter sound than before can trigger
    now = _feed_n(onset, -45.0, start=now, seconds=0.3)
    assert onset.active(now) is True


def test_sustained_loud_source_reads_as_speech():
    """Known boundary (a deliberate trade-off): this layer cannot tell whether a source that
    stays above the threshold (fan/music) is a person — it always counts as "speaking" and the
    pose stays in listening. Telling people apart needs voiceprints; a fallback should come from
    upstream clause corroboration (not done yet)."""
    onset = SoundOnset()
    now = _feed_n(onset, _SILENT, start=100.0, seconds=1.0)
    noise_before = onset.floor_db

    now = _feed_n(onset, _SPEECH, start=now, seconds=5.0)
    assert onset.floor_db == pytest.approx(noise_before, abs=1e-6)   # noise floor is frozen
    assert onset.active(now) is True                                 # thus it manifests as "speaking"


def test_first_frame_sets_the_noise_level_without_tripping():
    """The first frame calibrates directly and doesn't count as onset (otherwise the boot frame would enter listening)."""
    onset = SoundOnset()
    onset.feed(_SPEECH, 100.0)
    assert onset.active(100.0) is False
    assert onset.floor_db == pytest.approx(_SPEECH, abs=1e-6)
