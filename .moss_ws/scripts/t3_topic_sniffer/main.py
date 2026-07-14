"""T3 集成验证嗅探器: 打印 interaction_state/transcript 事件, 统计 mic_level 频率。

订阅三个 T3 topic 并带墙钟时间打印:
- audio/interaction_state: 每条都打(含心跳, 验证同 seq 重发)
- audio/transcript: partial/final 全打
- audio/mic_level: 不逐条打(~10Hz 会刷屏), 每秒汇总一次条数与最新 rms_db

Ctrl+C 退出。用法: moss script run t3_topic_sniffer
"""
import asyncio
import time

from ghoshell_moss.core.blueprint.matrix import Matrix

from framework.audio import InteractionStateTopic, MicLevelTopic, TranscriptTopic


def _now() -> str:
    return time.strftime("%H:%M:%S", time.localtime()) + f".{int(time.time() * 1000) % 1000:03d}"


async def main():
    async with Matrix.discover() as matrix:
        topics = matrix.session.topics

        state_win = topics.create_window_for(InteractionStateTopic, max_size=64)
        transcript_win = topics.create_window_for(TranscriptTopic, max_size=64)
        level_win = topics.create_window_for(MicLevelTopic, max_size=256)

        seen_state = 0
        seen_transcript = 0
        level_count = 0
        level_last_rms = None

        def on_state(_win=None) -> None:
            nonlocal seen_state
            values = state_win.values()
            for t in values[seen_state:] if seen_state <= len(values) else values:
                print(f"[{_now()}] STATE  {t.state:<11} trigger={t.trigger:<14} seq={t.seq} turn={t.turn_id or '-'}", flush=True)
            seen_state = len(values)

        def on_transcript(_win=None) -> None:
            nonlocal seen_transcript
            values = transcript_win.values()
            for t in values[seen_transcript:] if seen_transcript <= len(values) else values:
                print(f"[{_now()}] TRANS  {t.kind:<7} seq={t.seq} utt={t.utterance_id[:8]} text={t.text!r}", flush=True)
            seen_transcript = len(values)

        def on_level(_win=None) -> None:
            nonlocal level_count, level_last_rms
            values = level_win.values()
            if values:
                level_count += 1
                level_last_rms = values[-1].rms_db

        state_win.on_change(on_state)
        transcript_win.on_change(on_transcript)
        level_win.on_change(on_level)

        print(f"[{_now()}] sniffing audio/interaction_state, audio/transcript, audio/mic_level ... Ctrl+C to stop", flush=True)
        try:
            while True:
                await asyncio.sleep(1.0)
                if level_count:
                    print(f"[{_now()}] LEVEL  {level_count} msg/s  rms_db={level_last_rms:.1f}", flush=True)
                    level_count = 0
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass


if __name__ == "__main__":
    asyncio.run(main())
