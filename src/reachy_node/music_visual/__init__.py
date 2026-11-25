"""Music groove screen — a read-only HTTP surface exposed by reachy_mini (passive display surface).

The page only reads playback state (player.position_s + the track's beat_times) and
accepts no CTML; it does not participate in orchestration: switching songs / pausing /
stopping is reflected automatically. Body motions always go through save_ctml choreography,
and the two sides are unaware of each other.

Zero new dependencies: the same stdlib ThreadingHTTPServer as ``vision/stream_server.py``.
"""
