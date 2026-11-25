"""Sound's synchronous playback status surface — this is what the groove screen reads.

Why this test exists: `playback_status()` once omitted the call parentheses
(`self._player.status` resolved to a bound method instead of the status object), so the
groove page always read state=idle / position=0. The music-side tests mocked this method,
leaving the boundary untested — so a boundary test is pinned here.
"""

from unittest.mock import MagicMock

from reachy_node.audio.file_player import AudioPlaybackStatus
from reachy_node.components.sound import Sound


class _FakePlayer:
    def __init__(self):
        self.calls = 0
        self._status = AudioPlaybackStatus(state="playing", position_s=12.5, duration_s=60.0)

    def status(self) -> AudioPlaybackStatus:
        self.calls += 1
        return self._status


def _sound(player) -> Sound:
    return Sound(MagicMock(), player, MagicMock(), MagicMock())


def test_playback_status_calls_the_player_method():
    player = _FakePlayer()
    status = _sound(player).playback_status()
    assert player.calls == 1, "status 是方法，必须调用——取 bound method 会静默退化成 idle"
    assert status.state == "playing"
    assert status.position_s == 12.5


def test_playback_status_is_live_not_snapshotted():
    player = _FakePlayer()
    sound = _sound(player)
    assert sound.playback_status().position_s == 12.5
    player._status = AudioPlaybackStatus(state="paused", position_s=30.0)
    assert sound.playback_status().position_s == 30.0
