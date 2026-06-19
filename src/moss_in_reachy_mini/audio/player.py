import time

import numpy as np
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.contracts.speech import AudioFormat
from ghoshell_moss.core.speech.base_player import BaseAudioStreamPlayer
from reachy_mini import ReachyMini

from moss_in_reachy_mini.audio.mixer import AudioMixer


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

    def add(
        self,
        chunk: np.ndarray,
        *,
        audio_type: AudioFormat,
        rate: int,
        channels: int = 1,
    ) -> float:
        if self._closed:
            return time.time()

        if audio_type == AudioFormat.PCM_F32LE:
            audio_data = (chunk * 32767).astype(np.int16)
        else:
            audio_data = chunk.astype(np.int16)

        audio_data = self.resample(audio_data, origin_rate=rate, target_rate=self.sample_rate)

        audio_f32 = audio_data.astype(np.float32) / 32768.0
        audio_data = np.column_stack((audio_f32, audio_f32))

        duration = audio_data.shape[0] / self.sample_rate

        self._audio_queue.put_nowait(audio_data)
        self._play_done_event.clear()

        current_time = time.time()
        if current_time > self._estimated_end_time:
            self._estimated_end_time = current_time + duration
        else:
            self._estimated_end_time += duration
        return self._estimated_end_time

    def _audio_stream_start(self):
        self.mini.media.start_playing()

    def _audio_stream_stop(self):
        return

    def _audio_stream_write(self, data: np.ndarray):
        self.mixer.push(
            "tts",
            data,
            rate=self.sample_rate,
            channels=int(data.shape[1]) if data.ndim == 2 else 1,
        )


from ghoshell_container import IoCContainer, Provider
from ghoshell_moss.contracts.speech import StreamAudioPlayer


class ReachyMiniStreamPlayerProvider(Provider[StreamAudioPlayer]):

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> StreamAudioPlayer:
        logger = con.force_fetch(LoggerItf)
        mini = con.force_fetch(ReachyMini)
        mixer = con.force_fetch(AudioMixer)
        return ReachyMiniStreamPlayer(mini, mixer, logger=logger)
