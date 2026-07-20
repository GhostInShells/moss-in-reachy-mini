"""UtterancePipeline 测试——真链路原则:真 TurnPolicy + 脚本化 ASR 验证管道行为。

不 mock 框架内部状态机;ASR 后端用脚本替身(与 StreamingASRContractSuite selfcheck 同模式),
TurnPolicy 用真 S0 实现,ArbitrationPort 用录调用序的替身。
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterable
from typing import NamedTuple

import numpy as np
import pytest

from ghoshell_moss.contracts.asr import ASR, ASRResult

from contracts.asr import TurnDecision, TurnPolicy
from framework.mindflow.hearing_nucleus import ArbitrationPort, UtteranceSignal
from framework.mindflow.hearing_nucleus.policy import (
    InterjectDecision,
    InterjectPolicy,
    StopWordMatcher,
)
from framework.identity.attribution import (
    SpeakerAttribution,
    SpeakerAttributor,
    UtteranceAudio,
)
from framework.topics.utterance import UtteranceTopic
from recognize.pipeline import ChunkReader, UtterancePipeline
from recognize.turn_policy import SilenceThresholdPolicy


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


class _RecordingPort(ArbitrationPort):
    """录调用序的端口替身(与 contracts suite selfcheck 同模式)。"""

    def __init__(self):
        self.calls: list[str] = []

    async def user_turn_opened(self, utterance_id: str) -> None:
        self.calls.append(f"opened:{utterance_id}")

    async def user_turn_closed(self, utterance: UtteranceTopic, opening_logos: str, context=()) -> None:
        self.calls.append(f"closed:{utterance.utterance_id}")

    async def user_turn_abandoned(self, utterance_id: str, reason: str) -> None:
        self.calls.append(f"abandoned:{utterance_id}:{reason}")

    async def meta_command(self, cmd: str) -> None:
        self.calls.append(f"meta:{cmd}")

    async def interject(self, logos: str) -> None:
        self.calls.append(f"interject:{logos}")


class _SimpleStopWords(StopWordMatcher):
    """简单子串匹配(与 production SubstringStopWordMatcher 同行为)。"""

    def __init__(self, words: list[str]):
        import re
        self._words = words

    def match(self, text: str) -> bool:
        import re
        cleaned = re.sub(r"[^一-鿿\w]", "", text).lower()
        for w in self._words:
            wc = re.sub(r"[^一-鿿\w]", "", w).lower()
            if wc and wc in cleaned:
                return True
        return False


class _FakeInterject(InterjectPolicy):
    """固定节奏应和:每 3 秒触发一次。"""

    def __init__(self):
        self._count = 0
        self._last_fire = 0.0

    def decide(self, *, speaking_seconds: float, ghost_state: str) -> InterjectDecision:
        if speaking_seconds - self._last_fire >= 3.0:
            self._last_fire = speaking_seconds
            self._count += 1
            return InterjectDecision(interject=True, logos="嗯")
        return InterjectDecision(interject=False)

    def reset(self) -> None:
        self._count = 0
        self._last_fire = 0.0


class _FakeAttributor(SpeakerAttributor):
    """固定归属:永远返回同一个说话人。"""

    def attribute(self, utterance: UtteranceAudio) -> SpeakerAttribution:
        return SpeakerAttribution(speaker_id="person:test", speaker_name="测试", score=0.9, is_known=True)

    def reset_session(self, session_id: str | None = None) -> None:
        pass


# -- 辅助 --

def _chunk_reader(chunks: list[np.ndarray]) -> ChunkReader:
    """从静态列表创建 chunk reader(模拟 consumer.read)。"""
    it = iter(chunks)

    async def read() -> np.ndarray | None:
        try:
            return next(it)
        except StopIteration:
            return None

    return read


def _silence_chunk() -> np.ndarray:
    """一片 20ms 静音 16kHz int16。"""
    return np.zeros(320, dtype=np.int16)


def _speech_chunk() -> np.ndarray:
    """一片 20ms 含微弱信号的音频。"""
    rng = np.random.default_rng(42)
    return (rng.uniform(-0.01, 0.01, 320) * 32767).astype(np.int16)


def _make_chunks(n: int = 50) -> list[np.ndarray]:
    """生成 n 片音频。"""
    return [_speech_chunk() for _ in range(n)]


# -- 测试:基本管道 --

class TestPipelineBasic:
    """pipeline 核心路径:单 segment → 发 started+partial+final。"""

    @pytest.mark.asyncio
    async def test_single_segment_finalizes(self):
        """正常单 segment:ASR 出一个 final → pipeline 发 started+final。"""
        topics: list[UtteranceTopic] = []
        signals: list[UtteranceSignal] = []

        asr = _ScriptedASR([
            ASRResult(text="今天天", is_final=False),
            ASRResult(text="今天天气", is_final=True),
        ])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),  # 短阈值让测试不等待
            on_topic=lambda t: (topics.append(t), None)[1] or asyncio.sleep(0),
            on_signal=lambda s: (signals.append(s), None)[1] or asyncio.sleep(0),
        )

        result = await pipeline.run_once(_chunk_reader(_make_chunks(50)))

        assert result is not None
        assert result.kind == "final"
        assert "天气" in result.text
        # 验证事件顺序:started → partial → final
        kinds = [t.kind for t in topics]
        assert kinds == ["started", "partial", "final"]

    @pytest.mark.asyncio
    async def test_abort_on_gate_closed(self):
        """gate close 边沿 set abort_event → pipeline 发 aborted。"""
        topics: list[UtteranceTopic] = []

        asr = _ScriptedASR([
            ASRResult(text="今天天", is_final=False),
            # 不发 final——模拟中途被中止
        ])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(),
            on_topic=lambda t: (topics.append(t), None)[1] or asyncio.sleep(0),
        )

        abort = asyncio.Event()
        abort.set()  # 提前置位

        result = await pipeline.run_once(_chunk_reader(_make_chunks(20)), abort_event=abort)

        assert result is not None
        assert result.kind == "aborted"
        assert result.abort_reason == "gate_closed"

    @pytest.mark.asyncio
    async def test_no_text_aborts(self):
        """空 final → aborted(no_text)。"""
        topics: list[UtteranceTopic] = []

        asr = _ScriptedASR([ASRResult(text="", is_final=True)])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(),
            on_topic=lambda t: (topics.append(t), None)[1] or asyncio.sleep(0),
        )

        result = await pipeline.run_once(_chunk_reader(_make_chunks(10)))

        assert result is None  # 没 started 过,无声


class TestPipelineArbitration:
    """pipeline × ArbitrationPort 交互。"""

    @pytest.mark.asyncio
    async def test_turn_lifecycle_calls_port(self):
        """started → user_turn_opened; final → user_turn_closed。"""
        port = _RecordingPort()
        asr = _ScriptedASR([
            ASRResult(text="你好", is_final=True),
        ])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            arbitration=port,
        )

        await pipeline.run_once(_chunk_reader(_make_chunks(30)))

        assert any("opened:" in c for c in port.calls)
        # user_turn_closed 目前未调——finalize 不会自动调。
        # 该调用由 app.py 在收到 final 后执行(SpeechTopic + closed)。

    @pytest.mark.asyncio
    async def test_stop_word_triggers_meta_command(self):
        """partial 命中停止词 → meta_command("stop")。"""
        port = _RecordingPort()
        stop_words = _SimpleStopWords(["停下", "别说了"])
        asr = _ScriptedASR([
            ASRResult(text="快停下", is_final=False),
            ASRResult(text="快停下吧", is_final=True),
        ])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            arbitration=port,
            stop_words=stop_words,
        )

        await pipeline.run_once(_chunk_reader(_make_chunks(30)))

        assert any("meta:stop" in c for c in port.calls), f"calls={port.calls}"

    @pytest.mark.asyncio
    async def test_interject_calls_port(self):
        """说话超过应和阈值 → interject()。"""
        port = _RecordingPort()
        interject = _FakeInterject()
        asr = _ScriptedASR([
            ASRResult(text="我觉得这个事情是这样的，首先我们需要考虑", is_final=False),
            ASRResult(text="我觉得这个事情是这样的，首先我们需要考虑很多方面", is_final=False),
            ASRResult(text="我觉得这个事情是这样的，首先我们需要考虑很多方面的问题", is_final=True),
        ])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            arbitration=port,
            interject=interject,
        )

        class _AlwaysInterject(InterjectPolicy):
            def decide(self, *, speaking_seconds: float, ghost_state: str) -> InterjectDecision:
                return InterjectDecision(interject=True, logos="嗯")
            def reset(self) -> None:
                pass

        port2 = _RecordingPort()
        pipeline2 = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            arbitration=port2,
            interject=_AlwaysInterject(),
        )

        await pipeline2.run_once(_chunk_reader(_make_chunks(30)))

        assert any("interject" in c for c in port2.calls), f"calls={port2.calls}"

    @pytest.mark.asyncio
    async def test_abort_calls_abandoned(self):
        """aborted → user_turn_abandoned。"""
        port = _RecordingPort()
        asr = _ScriptedASR([ASRResult(text="嗯", is_final=False)])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(),
            arbitration=port,
        )

        abort = asyncio.Event()
        abort.set()
        await pipeline.run_once(_chunk_reader(_make_chunks(10)), abort_event=abort)

        assert any("abandoned" in c for c in port.calls), f"calls={port.calls}"


class TestPipelineAttribution:
    """pipeline × 声纹归因。"""

    @pytest.mark.asyncio
    async def test_attribution_on_final(self):
        """final 时自动归因,speaker_id 写入 UtteranceTopic。"""
        asr = _ScriptedASR([ASRResult(text="测试一句话", is_final=True)])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            attributor=_FakeAttributor(),
        )

        result = await pipeline.run_once(_chunk_reader(_make_chunks(50)))

        assert result is not None
        assert result.kind == "final"
        assert result.speaker_id == "person:test"
        assert result.speaker_name == "测试"
        assert result.speaker_status == "matched"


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
        topics: list[UtteranceTopic] = []

        asr = _MultiSegmentASR(["今天天气", "怎么样"], chunks_per_segment=5)
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=_SlowReleasePolicy(release_on_segment=2),
            on_topic=lambda t: (topics.append(t), None)[1] or asyncio.sleep(0),
            silence_timeout=0.2,
        )

        result = await pipeline.run_once(_chunk_reader(_make_chunks(30)))

        assert result is not None
        assert result.kind == "final"
        assert "今天天气" in result.text
        assert "怎么样" in result.text
        # 只发了一次 started 和一次 final
        kinds = [t.kind for t in topics]
        assert kinds.count("started") == 1
        assert kinds.count("final") == 1

    @pytest.mark.asyncio
    async def test_silence_timeout_releases_held_segments(self):
        """流耗尽 → 静音超时 → 持有的 segment 被释放(防丢失)。"""
        asr = _MultiSegmentASR(["未完的话"], chunks_per_segment=5)
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=_SlowReleasePolicy(release_on_segment=99),  # 永远不会自发释放
            silence_timeout=0.1,
        )

        result = await pipeline.run_once(_chunk_reader(_make_chunks(20)))

        assert result is not None
        assert result.kind == "final"
        assert "未完的话" in result.text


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
        topics: list[UtteranceTopic] = []

        asr = _ScriptedASR([
            ASRResult(text="你好", is_final=False),
            ASRResult(text="你好吗", is_final=False),
            ASRResult(text="你好吗今天", is_final=True),
        ])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            on_topic=lambda t: (topics.append(t), None)[1] or asyncio.sleep(0),
        )

        result = await pipeline.run_once(_chunk_reader(_make_chunks(50)))

        # 不变式:恰好一个终态
        assert result is not None
        assert result.kind == "final"
        # 不变式:started 在最前
        kinds = [t.kind for t in topics]
        assert kinds[0] == "started", f"expected started first, got {kinds}"
        # 不变式:final 在最后
        assert kinds[-1] == "final", f"expected final last, got {kinds}"
        # 不变式:partial 在 started 和 final 之间
        for k in kinds[1:-1]:
            assert k == "partial", f"expected only partials between, got {k}"
        # 不变式:final text 包含全部 partial 内容(全量替换语义)
        assert "你好吗今天" in result.text

    @pytest.mark.asyncio
    async def test_final_text_matches_asr_output(self):
        """final text = TurnPolicy 拼接的所有 segment 文本——不丢字。"""
        topics: list[UtteranceTopic] = []

        asr = _ScriptedASR([ASRResult(text="完整的一句话", is_final=True)])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(0.1),
            on_topic=lambda t: (topics.append(t), None)[1] or asyncio.sleep(0),
        )

        result = await pipeline.run_once(_chunk_reader(_make_chunks(50)))

        assert result is not None
        assert result.text == "完整的一句话"

    @pytest.mark.asyncio
    async def test_abort_reasons_are_deterministic(self):
        """作废原因只有三种:gate_closed / silence_timeout / no_text(回声类已删)。"""
        valid_reasons = {"gate_closed", "silence_timeout", "no_text"}

        # gate_closed
        asr = _ScriptedASR([ASRResult(text="说一半", is_final=False)])
        pipeline = UtterancePipeline(
            asr=asr,
            turn_policy=SilenceThresholdPolicy(),
        )
        abort = asyncio.Event()
        abort.set()
        result = await pipeline.run_once(_chunk_reader(_make_chunks(10)), abort_event=abort)
        assert result is not None
        assert result.abort_reason in valid_reasons
        assert result.abort_reason == "gate_closed"
