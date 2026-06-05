"""Douyin live stream app — WebSocket events → input signals → ghost."""
import asyncio

from pathlib import Path

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import LocalStorage, YamlConfigStore
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import InputSignal, Priority

from framework.apps.live.douyin_live import (
    DouyinLive,
    DouyinLiveConfig,
    DouyinLiveEvent,
    DouyinLiveEventType,
    DouyinLiveUserHistory,
)


async def main(matrix: Matrix) -> None:
    # 1. Load config
    store = YamlConfigStore(LocalStorage(Path(__file__).parent / "config"))
    config = store.get_or_create(DouyinLiveConfig())
    logger = matrix.container.force_fetch(LoggerItf)

    if not config.live_id:
        logger.warning("DouyinLive: live_id is empty, channel exposed without live connection")
        channel = new_channel(
            name="douyin_live",
            description="抖音直播间（未配置 live_id，直播未连接）",
        )

        @channel.build.context_messages
        async def noop_context():
            return ["抖音直播未连接：live_id 为空，请在 douyin_live_config.yml 中配置"]

        await matrix.provide_channel(channel)
        return

    # 2. Create channel
    channel = new_channel(
        name="douyin_live",
        description="抖音直播间：弹幕、礼物、进入、关注等事件推送，直播间状态快照",
    )

    # 3. Event callback — push live events as input signals to ghost
    async def on_live_event(
        event: DouyinLiveEvent,
        user_history: DouyinLiveUserHistory,
        prompt: str,
    ):
        parts = [event.to_natural()]

        if user_history.history:
            recent = user_history.get_history_events(
                max_count=config.max_user_history_size
            )
            if recent:
                parts.append(
                    f"\n用户 {event.user_name} 的历史交互（供参考，无需逐条回应）："
                )
                for h in recent:
                    parts.append(f"  - {h.to_natural()}")

        if user_history.assessment and user_history.assessment.ai_profile:
            parts.append(
                f"\n用户 {event.user_name} 的综合评价：{user_history.assessment.ai_profile}"
            )

        is_gift = event.event_type in (
            DouyinLiveEventType.super_gift,
            DouyinLiveEventType.medium_gift,
        )

        signal = InputSignal().to_signal(
            "\n".join(parts),
            description=f"douyin_live:{event.event_type.value}",
            priority=99 if is_gift else None,
        )
        signal.prompt = prompt
        matrix.session.add_signal(signal)

    # 4. Create DouyinLive
    history_storage = matrix.workspace.runtime().sub_storage("douyin_live")
    live = DouyinLive(
        on_event=on_live_event,
        history_storage=history_storage,
        config=config,
        logger=logger,
    )

    # 5. Aggregation loop — collect unprocessed events and send as a single signal
    async def _run_aggregation_loop():
        idle_count = 0
        idle_threshold = getattr(config, "idle_task_threshold", 3) or 3
        try:
            while True:
                await asyncio.sleep(config.snapshot_interval)
                events = await live.get_unprocessed_events()

                if not events:
                    idle_count += 1
                    if idle_count >= idle_threshold and config.idle_think_prompt:
                        signal = InputSignal().to_signal(
                            config.idle_think_prompt,
                            description="douyin_live:idle_explore",
                            priority=Priority.NOTICE,
                        )
                        matrix.session.add_signal(signal)
                        idle_count = 0
                    continue

                idle_count = 0
                parts = [f"直播间最新互动（{len(events)} 条）："]
                for event in events:
                    parts.append(f"  {event.to_natural()}")

                signal = InputSignal().to_signal(
                    "\n".join(parts),
                    description="douyin_live:aggregated",
                )
                if config.idle_task_prompt:
                    signal.prompt = config.idle_task_prompt
                matrix.session.add_signal(signal)
        except asyncio.CancelledError:
            pass

    # 6. Wire lifecycle — startup 同时启动 live 和 aggregation loop
    aggregation_task: asyncio.Task | None = None

    async def _startup():
        nonlocal aggregation_task
        await live.start()
        aggregation_task = asyncio.create_task(_run_aggregation_loop())

    async def _close():
        nonlocal aggregation_task
        if aggregation_task:
            aggregation_task.cancel()
        await live.stop()

    channel.build.startup(_startup)
    channel.build.close(_close)
    channel.build.context_messages(live.context_messages)

    # 7. Provide channel (blocks until shutdown)
    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
