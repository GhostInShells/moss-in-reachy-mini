"""ReachyMini speaker player — this node's own ``StreamAudioPlayer`` implementation.

TTS is synthesized inside this process (see the Speech wiring in main.py). ``add()`` is delegated
entirely to the framework's ``BaseAudioStreamPlayer`` — format conversion, resampling and enqueueing
are its contract (``stream_id`` / ``fragment_id`` / ``text`` are passed through to the playback sample
with each fragment), so we do not duplicate a copy in this class. This player occupies only one seam,
``_audio_stream_write``: int16 → float32 → expand to stereo → advance the mixer's "tts" track, and the
mixer mixes it with music/sound effects before writing to the ReachyMini speaker.
Playback state is no longer published — the speaking and listening sides both live in this node, so
no bus synchronization is needed.
"""

import numpy as np
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.core.speech.base_player import BaseAudioStreamPlayer
from reachy_mini import ReachyMini

from reachy_node.audio.mixer import AudioMixer


class ReachyMiniStreamPlayer(BaseAudioStreamPlayer):
    def __init__(
        self,
        mini: ReachyMini,
        mixer: AudioMixer,
        *,
        logger: LoggerItf | None = None,
        safety_delay: float = 0.5,
    ):
        self.mini = mini
        self.mixer = mixer
        super().__init__(
            sample_rate=self.mini.media.get_output_audio_samplerate(),
            channels=self.mini.media.get_output_channels(),
            logger=logger,
            safety_delay=safety_delay,
        )

    async def clear(self) -> None:
        # The base clear only clears the player's own _audio_queue; but worker threads have already
        # popped chunks and pushed them into the mixer's "tts" track (see _audio_stream_write). On
        # interruption the mixer's tts buffer must be flushed too, otherwise the mixer would keep
        # playing the old audio to the end — showing up as "the new turn responds, the previous one
        # never stops". source_id is aligned with the push in _audio_stream_write.
        await super().clear()
        self.mixer.clear("tts")

    def _audio_stream_start(self):
        # The mixer owns the output lifecycle for every source. Starting the
        # SDK here as well would reset GStreamer's timeline during music playback.
        self.mixer.start()

    def _audio_stream_stop(self):
        return

    def _audio_stream_write(self, data: np.ndarray):
        # The base add() hands over resampled int16 PCM; the mixer takes float32 [-1, 1],
        # so this is the final conversion, expanded to stereo to match the mixer's channel count.
        audio = data.astype(np.float32) / 32768.0
        if audio.ndim == 1:
            audio = np.column_stack((audio, audio))
        self.mixer.push(
            "tts",
            audio,
            rate=self.sample_rate,
            channels=int(audio.shape[1]),
        )
