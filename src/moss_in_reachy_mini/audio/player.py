import time

import numpy as np
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.contracts.speech import AudioFormat
from ghoshell_moss.core.speech.player.base_player import BaseAudioStreamPlayer
from reachy_mini import ReachyMini

from moss_in_reachy_mini.video.recorder_worker import VideoRecorderWorker
from moss_in_reachy_mini.audio.mixer import AudioMixer


class ReachyMiniStreamPlayer(BaseAudioStreamPlayer):
    def __init__(
        self,
        mini: ReachyMini,
        recorder: VideoRecorderWorker,
        mixer: AudioMixer,
        *,
        logger: LoggerItf | None = None,
        safety_delay: float = 0.5,
    ):
        self.mini = mini
        self._mixer = mixer
        self._recorder = recorder
        super().__init__(
            sample_rate=self.mini.media.get_output_audio_samplerate(),
            channels=self.mini.media.get_output_channels(),
            logger=logger,
            safety_delay=safety_delay,
        )

    def _sync_output_format(self) -> None:
        audio = getattr(self.mini.media, "audio", None)
        stream = None if audio is None else getattr(audio, "_output_stream", None)
        if stream is not None:
            try:
                sr = getattr(stream, "samplerate", None)
                if sr is not None:
                    self.sample_rate = int(sr)
            except Exception:
                pass

        try:
            ch = int(self.mini.media.get_output_channels())
            if ch > 0:
                self.channels = ch
        except Exception:
            pass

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
        pass

    def _audio_stream_stop(self):
        return

    def _audio_stream_write(self, data: np.ndarray):
        if self._recorder is not None:
            try:
                out_channels = int(self.mini.media.get_output_channels())
                if out_channels <= 0:
                    out_channels = 2

                arr = np.asarray(data)
                if arr.ndim == 1:
                    if out_channels > 1:
                        arr = np.column_stack((arr,) * out_channels)
                elif arr.ndim == 2:
                    if arr.shape[1] > arr.shape[0]:
                        arr = arr.T

                    if arr.shape[1] < out_channels:
                        arr = np.column_stack((arr[:, 0],) * out_channels)
                    elif arr.shape[1] > out_channels:
                        arr = arr[:, :out_channels]
                else:
                    arr = None

                if arr is not None:
                    if arr.dtype == np.int16:
                        audio_i16 = arr
                    else:
                        audio_f32 = arr.astype(np.float32, copy=False)
                        audio_f32 = np.clip(audio_f32, -1.0, 1.0)
                        audio_i16 = (audio_f32 * 32767.0).astype(np.int16)

                    audio_i16 = np.ascontiguousarray(audio_i16.astype("<i2", copy=False))
                    self._recorder.push_output_audio(audio_i16.tobytes())
            except Exception:
                self.logger.warning("Failed to record output audio")

        self._mixer.push(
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
        mini = ReachyMini()
        mixer = AudioMixer(mini, logger=logger)
        return ReachyMiniStreamPlayer(mini, recorder=None, mixer=mixer, logger=logger)
