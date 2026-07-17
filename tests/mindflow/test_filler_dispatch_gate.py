"""_fill_and_notify 派发闸门单测: 冷静期竞争不能永久吞掉 FINAL。

bad case 链路 (2026-07-17 debug.log 复盘):
STARTED 抢占建 attention 时 pop_impulse 设 0.5s 冷静期并清空信号 buffer;
若 FINAL 的 filler 生成任务恰在此窗口内走到派发闸门, 旧实现直接丢弃且不复位
_filler_scheduled_id —— beat loop 之后重建的同 id impulse 全被去重守卫吞掉,
FINAL 永远到不了 mindflow, 由 STARTED 建的 attention 等不到 complete impulse,
一帧不产直到 TTL 自尽, 表现为 ghost 概率性不回应。

修复后的契约 (本文件所测):
1. 闸门被冷静期挡住 → 等窗口结束补投一次, 不丢;
2. 补投时已 stale → 放弃, 但 _filler_scheduled_id 必须复位, 重试权还给 beat loop;
3. 任一结果后 _filler_scheduled_id 都不为旧 id, 同 id 不再被永久去重。
"""
import asyncio
import time

import pytest

from ghoshell_moss.core.blueprint.mindflow import Priority, Signal
from ghoshell_moss.message import Message

from framework.mindflow.filler_audio_nucleus import FillerAudioNucleus


def _nucleus() -> FillerAudioNucleus:
    # qwen_enabled=False 构造避开 __aenter__ 的 warmup HTTP; 测试内再打开开关
    # 并 stub _generate_filler, 走 _fill_and_notify 异步调度路径。
    return FillerAudioNucleus(
        name="audio_nucleus",
        description="test",
        target_signal="audio",
        qwen_enabled=False,
        suppress_seconds=0.5,
        min_priority=Priority.WARNING,
    )


def _final(sid: str = "utt1", stale_timeout: float = 3.0) -> Signal:
    return Signal(
        id=sid,
        name="audio",
        priority=Priority.WARNING,
        messages=[Message.new().with_content("你好呀")],
        description="Speech: 你好呀",
        metadata={"action": "speech_final"},
        complete=True,
        stale_timeout=stale_timeout,
    )


async def _arm(n: FillerAudioNucleus, dispatched: list) -> None:
    """打开 qwen 开关 + stub 生成 + 挂假 bus。"""
    n._qwen_enabled = True

    async def fake_generate(impulse):
        return "嗯……"

    n._generate_filler = fake_generate
    n.with_bus(lambda s: None, dispatched.append)


@pytest.mark.asyncio
async def test_happy_path_dispatches_with_filler_logos():
    dispatched = []
    async with _nucleus() as n:
        await _arm(n, dispatched)
        await n._process_signal(_final())
        # _process_signal 只调度了异步 filler 任务, 尚未派发。
        assert dispatched == []
        assert n._filler_scheduled_id == "utt1"
        await asyncio.sleep(0.05)
        assert len(dispatched) == 1
        assert dispatched[0].logos == "嗯……"
        assert dispatched[0].hint  # continuation hint 已写入


@pytest.mark.asyncio
async def test_suppress_window_delays_but_delivers():
    """闸门被冷静期挡住 → 等窗口结束补投, FINAL 不丢。"""
    dispatched = []
    async with _nucleus() as n:
        await _arm(n, dispatched)
        await n._process_signal(_final())
        # 模拟 STARTED 被 pop 的胜利冷静期恰好压进生成窗口
        # (任务已 create 但尚未运行, 此时置 suppress 是确定性的)。
        n._suppress_until = time.monotonic() + 0.2
        await asyncio.sleep(0.05)
        assert dispatched == []  # 窗口内不派发
        await asyncio.sleep(0.3)
        assert len(dispatched) == 1  # 窗口结束后补投
        assert dispatched[0].logos == "嗯……"
        assert n._filler_scheduled_id is None  # 重试权已还给 beat loop


@pytest.mark.asyncio
async def test_stale_after_suppress_window_drops_but_resets_schedule_id():
    """补投时已 stale → 放弃派发, 但去重标记必须复位, 不判无期徒刑。"""
    dispatched = []
    async with _nucleus() as n:
        await _arm(n, dispatched)
        await n._process_signal(_final(stale_timeout=0.1))
        n._suppress_until = time.monotonic() + 0.3
        await asyncio.sleep(0.5)
        assert dispatched == []  # stale, 正确放弃
        assert n._filler_scheduled_id is None  # 关键: 不能留旧 id


@pytest.mark.asyncio
async def test_same_id_can_be_rescheduled_after_dropped_dispatch():
    """回归 bad case: 一次被闸掉的派发后, beat loop 重建的同 id impulse
    必须还能走进调度, 而不是被 _filler_scheduled_id 永久吞掉。"""
    dispatched = []
    async with _nucleus() as n:
        await _arm(n, dispatched)
        await n._process_signal(_final(stale_timeout=0.1))
        n._suppress_until = time.monotonic() + 0.3
        await asyncio.sleep(0.5)
        assert dispatched == []
        # beat loop 视角: 同 id 信号重建出新 impulse 再通知一次。
        await n._process_signal(_final(stale_timeout=3.0))
        await asyncio.sleep(0.05)
        assert len(dispatched) == 1
        assert dispatched[0].id == "utt1"
        assert dispatched[0].logos == "嗯……"


@pytest.mark.asyncio
async def test_pending_generation_still_dedups_same_id():
    """原有去重语义不回退: 生成任务在途时, 同 id 通知不重复调度、不派空 logos。"""
    dispatched = []
    async with _nucleus() as n:
        await _arm(n, dispatched)
        slow_started = asyncio.Event()

        async def slow_generate(impulse):
            slow_started.set()
            await asyncio.sleep(0.2)
            return "嗯……"

        n._generate_filler = slow_generate
        await n._process_signal(_final())
        await slow_started.wait()
        # 在途期间 beat loop 再通知同 id → 应被去重守卫拦下。
        n._notify_impulse()
        assert dispatched == []
        await asyncio.sleep(0.3)
        assert len(dispatched) == 1
