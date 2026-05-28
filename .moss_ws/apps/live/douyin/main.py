"""Douyin live stream app — WebSocket events → input signals → ghost."""
import asyncio

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import YamlConfigStore
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix

from framework.apps.live.douyin_live import (
    DouyinLive,
    DouyinLiveConfig,
    DouyinLiveEvent,
    DouyinLiveEventType,
    DouyinLiveUserHistory,
)


async def main(matrix: Matrix) -> None:
    # 1. Load config
    store = YamlConfigStore(matrix.workspace.configs())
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
        try:
            while True:
                await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass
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
        parts = [prompt, "", event.to_natural()]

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

        matrix.session.add_input_signal(
            "\n".join(parts),
            description=f"douyin_live:{event.event_type.value}",
            priority=99 if is_gift else None,
        )

    # 4. Create DouyinLive
    history_storage = matrix.workspace.runtime().sub_storage("douyin_live")
    live = DouyinLive(
        on_event=on_live_event,
        history_storage=history_storage,
        config=config,
    )

    # 5. Wire lifecycle and context
    channel.build.startup(live.start)
    channel.build.close(live.stop)
    channel.build.context_messages(live.context_messages)

    # 6. Provide channel
    await matrix.provide_channel(channel)
    logger.info("DouyinLive: channel provided (live_id=%s)", config.live_id)

    # 7. Wait for shutdown
    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        await live.stop()
        logger.info("DouyinLive: shutdown complete")


if __name__ == "__main__":
    Matrix.discover().run(main)
