import threading
import time

import numpy as np
from ghoshell_moss.contracts import LoggerItf
from ghoshell_moss.contracts.speech import AudioFormat
from ghoshell_moss.core.speech.base_player import BaseAudioStreamPlayer
from ghoshell_moss.host.speech.capture.audio_transport import AudioTransport
from ghoshell_moss.topics.audio import AudioRuntimeTopic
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
        transport: AudioTransport | None = None,
    ):
        self.mini = mini
        self.mixer = mixer
        super().__init__(
            sample_rate=self.mini.media.get_output_audio_samplerate(),
            channels=self.mini.media.get_output_channels(),
            logger=logger,
            safety_delay=safety_delay,
        )
        # 机器人在场时 TTS 走本 player(robot 喇叭),wheel 里只有 Mac 本地
        # MiniAudioStreamPlayer 会发布 speaker AudioRuntimeTopic —— 不对齐的话
        # listener 的 TTS gate 全盲,私有麦会把机器人自己的话转写成用户发言
        # (实测 2026-07-13 自听回环,每句 STARTED 打断上一轮回答)。
        self._speaker_topic_reset = None
        if transport is not None:
            self._wire_speaker_topic(transport)

    def _wire_speaker_topic(self, transport: AudioTransport) -> None:
        """播放状态变化时发布 AudioRuntimeTopic(device_name="speaker")。

        running=False 走 debounce:on_play_done 在 _audio_queue 每次排空时
        都触发,但 mixer/喇叭缓冲还在响,不消抖 gate 看不到稳定的 True。
        """
        _state = {"was_playing": False, "done_timer": None}

        def _publish_done() -> None:
            if _state["was_playing"]:
                _state["was_playing"] = False
                transport.pub_topic(AudioRuntimeTopic(
                    running=False,
                    device_name="speaker",
                    device_explain="Reachy Mini TTS speech output",
                ))

        def on_play(_data: np.ndarray) -> None:
            if _state["done_timer"] is not None:
                _state["done_timer"].cancel()
                _state["done_timer"] = None
            if not _state["was_playing"]:
                _state["was_playing"] = True
                transport.pub_topic(AudioRuntimeTopic(
                    running=True,
                    device_name="speaker",
                    device_explain="Reachy Mini TTS speech output",
                ))

        def on_play_done() -> None:
            if _state["done_timer"] is not None:
                _state["done_timer"].cancel()
            delay = self._time_to_wait() + 0.1
            _state["done_timer"] = threading.Timer(delay, _publish_done)
            _state["done_timer"].daemon = True
            _state["done_timer"].start()

        def _reset() -> None:
            if _state["done_timer"] is not None:
                _state["done_timer"].cancel()
                _state["done_timer"] = None
            _publish_done()

        self._speaker_topic_reset = _reset

        self.on_play(on_play)
        self.on_play_done(on_play_done)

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

    async def clear(self) -> None:
        # 基类 clear 只清 player 自己的 _audio_queue;但 worker 线程已经把 chunk
        # pop 出来 push 进 mixer 的 "tts" 轨(见 _audio_stream_write)。打断时必须
        # 连 mixer 的 tts 缓冲一起冲掉,否则旧音频会被 mixer 继续播完 —— 表现为
        # "新一轮响应了、上一轮没停"。source_id 与 _audio_stream_write 的 push 对齐。
        await super().clear()
        self.mixer.clear("tts")
        # 打断时立即发 running=False: 消抖 timer 按打断前的预计播完时刻排,
        # 不重置会让 speaker 假 running 撑到自然播完 —— 契约③ 卡 interrupted,
        # backchannel pacer 门死 (07-16 真机实锤 6s)。
        if self._speaker_topic_reset is not None:
            self._speaker_topic_reset()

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
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.host.speech.capture.matrix_audio_transport import MatrixAudioTransport


class ReachyMiniStreamPlayerProvider(Provider[StreamAudioPlayer]):

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> StreamAudioPlayer:
        logger = con.force_fetch(LoggerItf)
        mini = con.force_fetch(ReachyMini)
        mixer = con.force_fetch(AudioMixer)
        matrix = con.force_fetch(Matrix)
        transport = MatrixAudioTransport(matrix=matrix)
        return ReachyMiniStreamPlayer(mini, mixer, logger=logger, transport=transport)
