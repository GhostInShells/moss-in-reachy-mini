"""HearingPipeline 测试——真链路原则:真 TurnPolicy + 脚本化 ASR 验证管道行为。

ASR 后端用脚本替身,TurnPolicy 用真 S0 实现。
pipeline 输出经 _FakeSession 替身观察。
仲裁/停用词/应和测试已随 Phase 5 移入 ghost 侧 HearingNucleus。
"""
from __future__ import annotations

import asyncio
import json
import struct
from contextlib import suppress

import numpy as np
import pytest

from ghoshell_moss.contracts.asr import ASR, ASRResult

from contracts.asr import TurnDecision, TurnPolicy
from framework.identity.attribution import (
    SpeakerAttribution,
    SpeakerAttributor,
    UtteranceAudio,
)
from listener_config import ListenerConfig
from recognize.pipeline import HearingPipeline
from recognize.turn_policy import SilenceThresholdPolicy


def _cfg(**overrides) -> ListenerConfig:
    """测试用 ListenerConfig, 默认静音/归属超时极短。"""
    defaults = {"silence_timeout": 0.1, "attribution_timeout": 0.1}
    return ListenerConfig(**(defaults | overrides))


# -- 测试替身 --

class _ScriptedASR(ASR):
    """脚本化 ASR:按预设的 ASRResult 序列播放,忽略输入音频。"""

    def __init__(self, script: list[ASRResult]):
        self._script = script

    async def recognize(self, audio_chunks) -> AsyncIterable[ASRResult]:
        async for _ in audio_chunks:
            pass  # 消费所有音频块
        for r in self._script:
            yield r

    async def close(self) -> None:
        pass


def _encode_pcm(samples: np.ndarray, rate: int = 16000) -> bytes:
    """将 numpy int16 音频打包为 v2 自描述 PCM 字节。"""
    meta = json.dumps({"rate": rate, "channels": 1, "dtype": "int16"}).encode()
    header = struct.pack(">I", len(meta))
    return header + meta + samples.astype(np.int16).tobytes()


class _FakeSample:
    """模拟 stream Sample——只带 payload 字段。"""
    def __init__(self, payload: bytes):
        self.payload = payload


class _FakeStream:
    """替身 stream——按序吐出预置 chunk,耗尽后 StopAsyncIteration。"""

    def __init__(self, chunks: list[np.ndarray] | None = None):
        self._chunks = chunks or []
        self._pos = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def __anext__(self):
        if self._pos >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._pos]
        self._pos += 1
        await asyncio.sleep(0)  # 交还事件循环,防 pipeline 自旋饿死 _collect
        return _FakeSample(_encode_pcm(chunk))


class _FakeTransport:
    """替身 transport——sub_pcm_stream 返回空流(测试中会被 _collect 替换)。"""

    def sub_pcm_stream(self, maxsize: int):
        return _FakeStream()


class _FakeTopics:
    """记录 topics.pub 调用的替身——SpeechTopic 经此发布到 Zenoh。"""

    def __init__(self):
        self.published: list = []

    def pub(self, topic) -> None:
        self.published.append(topic)


class _FakeSession:
    """记录 add_signal 调用的替身——Signal 经此进 mindflow。"""

    def __init__(self):
        self.signals: list = []
        self.topics = _FakeTopics()

    def add_signal(self, signal) -> None:
        self.signals.append(signal)


class _FakeGate:
    """替身 gate——is_open 恒 True(常开态, 非 PTT)。"""

    is_open = True
    state = "active"


class _FakeAttributor(SpeakerAttributor):
    """固定归属:永远返回同一个说话人。"""

    def attribute(self, utterance: UtteranceAudio) -> SpeakerAttribution:
        return SpeakerAttribution(speaker_id="person:test", speaker_name="测试", score=0.9, is_known=True)

    def reset_session(self, session_id: str | None = None) -> None:
        pass


# -- 辅助 --

async def _collect(pipeline: HearingPipeline, chunks: list[np.ndarray], timeout: float = 5.0) -> list:
    """注入脚本化 PCM 流,跑 pipeline.run(),等待终态信号后取消,返回 signals 列表。

    替换 pipeline._stream 为 _FakeStream(chunks),并发跑 run() 直到观察到
    final/aborted 信号或超时,然后 cancel 并 stop。

    用 asyncio.Event 替代轮询:hook _FakeSession.add_signal,
    终态信号到达时同步 set(),避免轮询与 pipeline 自旋争抢事件循环。
    """
    pipeline._stream = _FakeStream(chunks)
    await pipeline.start()

    done = asyncio.Event()
    session = pipeline._session
    _original_add = session.add_signal

    def _hooked_add(signal) -> None:
        _original_add(signal)
        if signal.metadata["hearing"]["kind"] in ("final", "aborted"):
            done.set()

    session.add_signal = _hooked_add

    task = asyncio.create_task(pipeline.run())
    try:
        await asyncio.wait_for(done.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        pass

    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    await pipeline.stop()
    return session.signals


def _make_chunks(n: int = 50) -> list[np.ndarray]:
    """生成 n 片 20ms 音频(int16)。"""
    rng = np.random.default_rng(42)
    return [(rng.uniform(-0.01, 0.01, 320) * 32767).astype(np.int16) for _ in range(n)]


# -- 测试:基本管道 --

class TestPipelineBasic:
    """pipeline 核心路径:单 segment → 发 started+partial+final。"""

    @pytest.mark.asyncio
    async def test_single_segment_finalizes(self):
        """正常单 segment:ASR 出一个 final → pipeline 发 started+partial+final。"""
        session = _FakeSession()

        asr = _ScriptedASR([
            ASRResult(text="今天天", is_final=False),
            ASRResult(text="今天天气", is_final=True),
        ])
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(),
            source="test",
            transport=_FakeTransport(),
            session=session,
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )

        signals = await _collect(pipeline, _make_chunks(50))

        kinds = [s.metadata["hearing"]["kind"] for s in signals]
        assert kinds == ["started", "partial", "final"]
        assert "天气" in signals[-1].metadata["hearing"]["text"]

    @pytest.mark.asyncio
    async def test_no_text_aborts(self):
        """空 final → 无 started → 无声,不产生终态信号。"""
        asr = _ScriptedASR([ASRResult(text="", is_final=True)])
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(),
            config=_cfg(),
            source="test",
            transport=_FakeTransport(),
            session=_FakeSession(),
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )

        signals = await _collect(pipeline, _make_chunks(10))

        kinds = [s.metadata["hearing"]["kind"] for s in signals]
        assert all(k not in ("final", "aborted") for k in kinds)


class TestPipelineAttribution:
    """pipeline × 声纹归因。"""

    @pytest.mark.asyncio
    async def test_attribution_on_final(self):
        """final 时自动归因,speaker_id 写入 HearingTopic。"""
        asr = _ScriptedASR([ASRResult(text="测试一句话", is_final=True)])
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(),
            source="test",
            attributor=_FakeAttributor(),
            transport=_FakeTransport(),
            session=_FakeSession(),
            gate=_FakeGate(),
        )

        signals = await _collect(pipeline, _make_chunks(50))

        utt = signals[-1].metadata["hearing"]
        assert utt["kind"] == "final"
        assert utt["speaker_id"] == "person:test"
        assert utt["speaker_name"] == "测试"
        assert utt["speaker_status"] == "matched"


# -- 多 segment 拼装与等价性验证框架 --

class _SlowReleasePolicy(TurnPolicy):
    """测试用:第一个 segment 不完整,第二个 segment 才放行——模拟 TurnPolicy 跨 segment 拼装。"""

    def __init__(self, release_on_segment: int = 2):
        self._release_on = release_on_segment
        self._held: list[str] = []
        self._count = 0

    async def on_segment(self, text: str, ts: float) -> TurnDecision:
        self._held.append(text)
        self._count += 1
        if self._count >= self._release_on:
            text = "".join(self._held)
            self._held.clear()
            return TurnDecision(complete=True, text=text)
        return TurnDecision(complete=False)

    async def on_silence(self, seconds: float) -> TurnDecision:
        if self._held:
            text = "".join(self._held)
            self._held.clear()
            return TurnDecision(complete=True, text=text)
        return TurnDecision(complete=False)

    def reset(self) -> None:
        self._held.clear()
        self._count = 0


class _MultiSegmentASR(ASR):
    """多 segment ASR:每读 N 块音频吐一个 segment final,模拟 volc 700ms 强切。"""

    def __init__(self, segments: list[str], chunks_per_segment: int = 10):
        self._segments = segments
        self._cps = chunks_per_segment

    async def recognize(self, audio_chunks) -> AsyncIterable[ASRResult]:
        count = 0
        async for _ in audio_chunks:
            count += 1
            if count >= self._cps:
                break
        if self._segments:
            text = self._segments.pop(0)
            yield ASRResult(text=text, is_final=True)

    async def close(self) -> None:
        pass


class TestMultiSegmentTurn:
    """多 segment 拼装——TurnPolicy 跨 ASR session 持住拼接。"""

    @pytest.mark.asyncio
    async def test_two_segments_merged_into_one_turn(self):
        """两个 ASR segment 被 TurnPolicy 拼成一个 turn 的 final。"""
        session = _FakeSession()

        asr = _MultiSegmentASR(["今天天气", "怎么样"], chunks_per_segment=5)
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=_SlowReleasePolicy(release_on_segment=2),
            config=_cfg(silence_timeout=0.2),
            source="test",
            session=session,
            transport=_FakeTransport(),
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )

        signals = await _collect(pipeline, _make_chunks(30))

        kinds = [s.metadata["hearing"]["kind"] for s in signals]
        assert kinds.count("started") == 1
        assert kinds.count("final") == 1
        final_text = signals[-1].metadata["hearing"]["text"]
        assert "今天天气" in final_text
        assert "怎么样" in final_text

    @pytest.mark.asyncio
    async def test_silence_timeout_releases_held_segments(self):
        """流耗尽 → 静音超时 → 持有的 segment 被释放(防丢失)。"""
        asr = _MultiSegmentASR(["未完的话"], chunks_per_segment=5)
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=_SlowReleasePolicy(release_on_segment=99),  # 永远不会自发释放
            config=_cfg(silence_timeout=0.1),
            source="test",
            transport=_FakeTransport(),
            session=_FakeSession(),
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )

        signals = await _collect(pipeline, _make_chunks(20))

        utt = signals[-1].metadata["hearing"]
        assert utt["kind"] == "final"
        assert "未完的话" in utt["text"]


class TestSegmentImmediateFinalize:
    """回归:ASR 服务端 VAD 分段后 on_segment 应立即放行,不等 client 侧静音。

    volcengine/funasr 已做服务端 VAD 分段,每个 segment 即完整句子。
    SilenceThresholdPolicy.on_segment 必须返回 complete=True,否则 pipeline
    在 segment 后持续读音频→启新一轮 ASR→last_activity 被刷新→静音永远
    无法累积→_finalize 永不调用→SpeechTopic 永不发布。
    """

    @pytest.mark.asyncio
    async def test_segment_publishes_speech_topic_immediately(self):
        """segment 到达后 SpeechTopic 应立即发布,不依赖静音间隙。"""
        session = _FakeSession()
        asr = _ScriptedASR([ASRResult(text="你好世界", is_final=True)])
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(),
            source="test",
            session=session,
            transport=_FakeTransport(),
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )

        await _collect(pipeline, _make_chunks(50))

        speech_topics = [
            t for t in session.topics.published
            if type(t).__name__ == "SpeechTopic"
        ]
        assert len(speech_topics) >= 1, "SpeechTopic should be published"
        assert speech_topics[0].text == "你好世界"

    @pytest.mark.asyncio
    async def test_continuous_audio_with_empty_finals_does_not_block(self):
        """持续无限音频 + ASR 持续返回空 final(模拟生产行为)。

        生产环境关键差异:
        - 麦克风流永不枯竭(不抛 StopAsyncIteration)
        - volcengine ASR 静音时也持续返回空 final
        - 每次空 final 刷新 last_activity,静音永远无法累积

        此测试用无限流 + 快速空 final ASR 重现该场景:
        on_segment 必须在第一个 segment 立即 finalize,
        否则 pipeline 陷入死循环——持续读音频→ASR→空 final→bump
        last_activity→静音永远不到阈值。
        """
        session = _FakeSession()

        class _InfiniteStream:
            """无限麦克风流:永不枯竭,模拟生产环境持续采集。"""

            def __init__(self):
                self._sample = _FakeSample(_encode_pcm(
                    np.zeros(320, dtype=np.int16)  # 静音帧
                ))

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def __anext__(self):
                await asyncio.sleep(0)
                return self._sample

        class _ChattyASR(ASR):
            """快速空 final ASR:第一段有内容,之后 5 块音频即返空 final。

            模拟 volcengine 静音时的快速 VAD 响应——不沉默,持续 bump
            last_activity,使 client 侧静音阈值永远无法触发。"""

            def __init__(self):
                self.call_count = 0

            async def recognize(self, audio_chunks):
                count = 0
                async for _ in audio_chunks:
                    count += 1
                    if count >= 5:
                        break
                self.call_count += 1
                if self.call_count == 1:
                    yield ASRResult(text="听到我说话了吗", is_final=True)
                else:
                    yield ASRResult(text="", is_final=True)

            async def close(self):
                pass

        asr = _ChattyASR()
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(silence_timeout=0.2),
            source="test",
            session=session,
            transport=_FakeTransport(),
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )
        pipeline._stream = _InfiniteStream()
        await pipeline.start()

        done = asyncio.Event()
        _original_add = session.add_signal

        def _hooked_add(signal) -> None:
            _original_add(signal)
            if signal.metadata["hearing"]["kind"] == "final":
                done.set()

        session.add_signal = _hooked_add

        task = asyncio.create_task(pipeline.run())
        try:
            # 2s 内必须观察到 final;超时=死循环
            await asyncio.wait_for(done.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            pass

        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        await pipeline.stop()

        speech_topics = [
            t for t in session.topics.published
            if type(t).__name__ == "SpeechTopic"
        ]
        assert len(speech_topics) >= 1, (
            "SpeechTopic was NOT published — "
            "pipeline stuck: on_segment returned complete=False, "
            "then _ChattyASR empty finals kept bumping last_activity "
            "preventing silence from accumulating"
        )


class TestEquivalenceVerification:
    """等价性验证框架:用已知音频→已知 ASR 输出,验证 pipeline 事件序列确定性。

    这是 design/recognize-pipeline.md §5 的落地:
    1. 旧 listener 录基线(需真机,手动)
    2. 新 pipeline 同输入比对——事件顺序、final 文本、作废原因;不比时间戳
    3. 以 volc(线上默认后端)为基准

    本类中的测试是自动化部分:给定脚本 ASR 输出,断言 pipeline 产出的事件
    序列满足契约不变式。全链路音频→事件的等价性需真机跑。
    """

    @pytest.mark.asyncio
    async def test_event_sequence_invariants(self):
        """事件序列不变式:started → partial* → final,恰好一个终态。"""
        session = _FakeSession()

        asr = _ScriptedASR([
            ASRResult(text="你好", is_final=False),
            ASRResult(text="你好吗", is_final=False),
            ASRResult(text="你好吗今天", is_final=True),
        ])
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(),
            source="test",
            session=session,
            transport=_FakeTransport(),
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )

        signals = await _collect(pipeline, _make_chunks(50))

        kinds = [s.metadata["hearing"]["kind"] for s in signals]
        assert kinds[0] == "started", f"expected started first, got {kinds}"
        assert kinds[-1] == "final", f"expected final last, got {kinds}"
        for k in kinds[1:-1]:
            assert k == "partial", f"expected only partials between, got {k}"
        assert "你好吗今天" in signals[-1].metadata["hearing"]["text"]

    @pytest.mark.asyncio
    async def test_final_text_matches_asr_output(self):
        """final text = TurnPolicy 拼接的所有 segment 文本——不丢字。"""
        asr = _ScriptedASR([ASRResult(text="完整的一句话", is_final=True)])
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(),
            source="test",
            transport=_FakeTransport(),
            session=_FakeSession(),
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )

        signals = await _collect(pipeline, _make_chunks(50))

        assert signals[-1].metadata["hearing"]["text"] == "完整的一句话"

    @pytest.mark.asyncio
    async def test_abort_reasons_are_deterministic(self):
        """作废原因确定性:silence_timeout(deliberate-speech-model 后 gate 不截断 PCM)。"""
        valid_reasons = {"silence_timeout"}

        asr = _ScriptedASR([
            ASRResult(text="开始", is_final=False),
            # 不发 final——流耗尽后 silence_timeout 触发作废
        ])
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(silence_timeout=0.1),
            source="test",
            transport=_FakeTransport(),
            session=_FakeSession(),
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
        )

        signals = await _collect(pipeline, _make_chunks(5))

        kinds = [s.metadata["hearing"]["kind"] for s in signals]
        assert "aborted" in kinds
        abort_signal = next(s for s in signals if s.metadata["hearing"]["kind"] == "aborted")
        assert abort_signal.metadata["hearing"]["abort_reason"] in valid_reasons


# -- 测试:能量 onset 提前发 started --

def _make_loud_chunks(n: int = 50) -> list[np.ndarray]:
    """生成 n 片 20ms 高能量音频(RMS ~0.17, 远超默认阈值 0.01)。"""
    rng = np.random.default_rng(7)
    return [(rng.uniform(-0.3, 0.3, 320) * 32767).astype(np.int16) for _ in range(n)]


class TestEnergyOnset:
    """能量 onset:gate 开时 RMS 连续过阈即提前发 started,不等首个带字 partial。"""

    def _pipeline(self, asr, session, *, force_nondeliberate=False, **cfg_overrides):
        return HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(**cfg_overrides),
            source="test",
            transport=_FakeTransport(),
            session=session,
            attributor=_FakeAttributor(),
            gate=_FakeGate(),
            force_nondeliberate=force_nondeliberate,
        )

    @pytest.mark.asyncio
    async def test_onset_fires_started_without_asr_text(self):
        """ASR 全程无输出 + 高能量音频 → started 纯由能量触发,随后 no_text 快速 abort。"""
        session = _FakeSession()
        pipeline = self._pipeline(_ScriptedASR([]), session)

        signals = await _collect(pipeline, _make_loud_chunks(10))

        kinds = [s.metadata["hearing"]["kind"] for s in signals]
        assert kinds == ["started", "aborted"]
        started = signals[0].metadata["hearing"]
        assert started.get("text", "") == ""
        assert started["deliberate"] is True
        aborted = signals[1].metadata["hearing"]
        assert aborted["abort_reason"] == "no_text"
        assert aborted["utterance_id"] == started["utterance_id"]

    @pytest.mark.asyncio
    async def test_onset_started_precedes_partial_and_keeps_ts_start(self):
        """正常识别:onset started 在首 partial 前,ts_start 沿用 onset 时刻。"""
        session = _FakeSession()
        asr = _ScriptedASR([
            ASRResult(text="今天天", is_final=False),
            ASRResult(text="今天天气", is_final=True),
        ])
        pipeline = self._pipeline(asr, session)

        signals = await _collect(pipeline, _make_loud_chunks(50))

        kinds = [s.metadata["hearing"]["kind"] for s in signals]
        assert kinds == ["started", "partial", "final"]
        ts_start = signals[0].metadata["hearing"]["ts_start"]
        assert signals[-1].metadata["hearing"]["ts_start"] == ts_start

    @pytest.mark.asyncio
    async def test_onset_disabled_for_nondeliberate(self):
        """ambient 管线(force_nondeliberate)高能量不触发 onset,无任何信号。"""
        session = _FakeSession()
        pipeline = self._pipeline(_ScriptedASR([]), session, force_nondeliberate=True)

        signals = await _collect(pipeline, _make_loud_chunks(10), timeout=1.0)

        assert signals == []

    @pytest.mark.asyncio
    async def test_onset_disabled_by_zero_threshold(self):
        """onset_rms_threshold=0 完全回退:高能量也不早发 started。"""
        session = _FakeSession()
        pipeline = self._pipeline(_ScriptedASR([]), session, onset_rms_threshold=0.0)

        signals = await _collect(pipeline, _make_loud_chunks(10), timeout=1.0)

        assert signals == []

    @pytest.mark.asyncio
    async def test_quiet_audio_no_onset(self):
        """低能量音频(RMS ~0.006 < 阈值)不触发 onset。"""
        session = _FakeSession()
        pipeline = self._pipeline(_ScriptedASR([]), session)

        signals = await _collect(pipeline, _make_chunks(10), timeout=1.0)

        assert signals == []


# -- 测试: chunk 攒帧 --

class TestChunkBatching:
    """_iter_rest 攒帧逻辑:小 chunk 源攒到 ~50ms,大 chunk 源原样透传。"""

    @staticmethod
    def _pipeline(source: str = "reachy_mini") -> HearingPipeline:
        return HearingPipeline(
            asr=_ScriptedASR([]),
            turn_policy=SilenceThresholdPolicy(),
            config=_cfg(),
            source=source,
            attributor=_FakeAttributor(),
            transport=_FakeTransport(),
            session=_FakeSession(),
            gate=_FakeGate(),
        )

    @pytest.mark.asyncio
    async def test_small_chunks_batched_to_50ms(self):
        """Reachy Mini 20ms 小帧应攒到 >=800 samples (50ms) 再 yield。"""
        pipeline = self._pipeline("reachy_mini")
        rng = np.random.default_rng(1)
        small = [(rng.uniform(-0.01, 0.01, 320) * 32767).astype(np.int16) for _ in range(40)]
        first = small[0]
        pipeline._stream = _FakeStream(small[1:])  # stream 不含 first
        await pipeline.start()

        held: list[np.ndarray] = []
        yielded: list[np.ndarray] = []

        async for chunk in pipeline._iter_rest(first, held):
            yielded.append(chunk)

        assert len(yielded[0]) == 320, f"first 应直接 yield 320 samples, got {len(yielded[0])}"
        # 除了 first 和末尾 flush 的余量,中间批次全 >=800
        for i, y in enumerate(yielded[1:-1], 1):
            assert len(y) >= 800, f"yielded[{i}] 应 >=800 samples, got {len(y)}"
        assert len(held) == 39, f"held_audio 应有 39 个独立 chunk, got {len(held)}"
        for h in held:
            assert len(h) == 320, f"held_audio 每个 chunk 应 320 samples, got {len(h)}"

    @pytest.mark.asyncio
    async def test_large_chunks_passthrough(self):
        """Mac VPIO 50ms 帧已 >=800 samples,原样透传不批处理。"""
        pipeline = self._pipeline("mac")
        rng = np.random.default_rng(2)
        large = [(rng.uniform(-0.01, 0.01, 800) * 32767).astype(np.int16) for _ in range(10)]
        first = large[0]
        pipeline._stream = _FakeStream(large[1:])  # stream 不含 first
        await pipeline.start()

        held: list[np.ndarray] = []
        yielded: list[np.ndarray] = []

        async for chunk in pipeline._iter_rest(first, held):
            yielded.append(chunk)

        for i, y in enumerate(yielded):
            assert len(y) == 800, f"yielded[{i}] 应 800 samples (透传), got {len(y)}"
        assert len(held) == 9

    @pytest.mark.asyncio
    async def test_stream_end_flushes_remaining_buffer(self):
        """流结束时攒帧缓冲区余量应被 yield。"""
        pipeline = self._pipeline("reachy_mini")
        rng = np.random.default_rng(3)
        chunks = [(rng.uniform(-0.01, 0.01, 320) * 32767).astype(np.int16) for _ in range(2)]
        pipeline._stream = _FakeStream(chunks[1:])
        await pipeline.start()

        first = chunks[0]
        held: list[np.ndarray] = []
        yielded: list[np.ndarray] = []

        async for chunk in pipeline._iter_rest(first, held):
            yielded.append(chunk)

        assert len(yielded) == 2, f"应 yield first + flush, got {len(yielded)}"
        assert len(yielded[0]) == 320
        assert len(yielded[1]) == 640, f"flush 应 640 samples, got {len(yielded[1])}"

    @pytest.mark.asyncio
    async def test_on_chunk_sees_individual_chunks(self):
        """on_chunk 回调应看到原始小帧,非批处理后的大帧。"""
        pipeline = self._pipeline("reachy_mini")
        rng = np.random.default_rng(4)
        small = [(rng.uniform(-0.01, 0.01, 320) * 32767).astype(np.int16) for _ in range(5)]
        first = small[0]
        pipeline._stream = _FakeStream(small[1:])  # stream 不含 first
        await pipeline.start()

        held: list[np.ndarray] = []
        on_chunk_sizes: list[int] = []

        async for chunk in pipeline._iter_rest(first, held, on_chunk=lambda c: on_chunk_sizes.append(len(c))):
            pass

        assert all(s == 320 for s in on_chunk_sizes), f"on_chunk 应全 320, got {on_chunk_sizes}"
        assert len(on_chunk_sizes) == 4


# -- 测试: PTT 松键提交 --

class _PTTActiveGate:
    """PTT 按住态闸门:初始 ptt_active, wait_closed 在首轮调度即切 passive。

    模拟竞速中 read 赢但闸门已关的场景:
    - 构造时 state=ptt_active → _ptt_held()=True → 进入竞速
    - wait_closed() 首行即切 passive, 然后阻塞 → close_task 不完成但状态已变
    - read_task 立刻完成(chunk 已就绪) → read 赢
    - 新检查线(第 220 行)发现闸门已关 → 直接提交, 不进 ASR session
    """

    def __init__(self):
        self.state = "ptt_active"
        self.is_open = True

    async def wait_closed(self):
        self.state = "passive"
        self.is_open = False
        await asyncio.Event().wait()

    def on_close(self, cb):
        pass


class TestPTTRelease:
    """PTT 松键提交:按住时累积 segment, 松键后立即提交。"""

    @pytest.mark.asyncio
    async def test_release_during_race_finalizes_immediately(self):
        """竞速中 read 赢但闸门已切 passive → 直接提交, 不卡在 ASR session。"""
        session = _FakeSession()
        asr = _MultiSegmentASR(["今天天气"], chunks_per_segment=5)
        pipeline = HearingPipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            config=_cfg(),
            source="test",
            transport=_FakeTransport(),
            session=session,
            attributor=_FakeAttributor(),
            gate=_PTTActiveGate(),
        )

        signals = await _collect(pipeline, _make_chunks(30))

        kinds = [s.metadata["hearing"]["kind"] for s in signals]
        assert kinds == ["started", "final"], f"expected [started, final], got {kinds}"
        final = signals[-1].metadata["hearing"]
        assert "今天天气" in final["text"]

        speech_topics = [
            t for t in session.topics.published
            if type(t).__name__ == "SpeechTopic"
        ]
        assert len(speech_topics) == 1, (
            f"expected 1 SpeechTopic, got {len(speech_topics)} — "
            "accumulated text was not finalized, likely stuck in ASR session"
        )
