"""B站直播 app — 官方直播开放平台 / 直连 WebSocket → live signals → LiveSignalNucleus → ghost."""
import asyncio
import logging
from pathlib import Path

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import LocalStorage, YamlConfigStore
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Priority

from framework.apps.live.bilibili_live import (
    BilibiliLive,
    BilibiliLiveConfig,
    LiveEvent,
    LiveEventType,
    LiveUserHistory,
)
from framework.apps.live.live_signal_nucleus import LiveSignal

logging.getLogger("blivedm").setLevel(logging.ERROR)


async def main(matrix: Matrix) -> None:
    store = YamlConfigStore(LocalStorage(Path(__file__).parent / "config"))
    config = store.get_or_create(BilibiliLiveConfig())
    logger = matrix.container.force_fetch(LoggerItf)

    if config.mode == "open_live" and not config.identity_code:
        logger.warning("BilibiliLive: open_live 模式但 identity_code 为空")
        channel = new_channel(name="live_platform", description="B站直播（未配置身份码，直播未连接）")

        @channel.build.context_messages
        async def _noop():
            return ["B站直播未连接：identity_code 为空，请在 bilibili_live_config.yml 中配置"]

        await matrix.provide_channel(channel)
        return

    if config.mode == "room_id" and not config.room_id:
        logger.warning("BilibiliLive: room_id 模式但 room_id 为空")
        channel = new_channel(name="live_platform", description="B站直播（未配置房间号，直播未连接）")

        @channel.build.context_messages
        async def _noop_room():
            return ["B站直播未连接：room_id 为空，请在 bilibili_live_config.yml 中配置"]

        await matrix.provide_channel(channel)
        return

    channel = new_channel(
        name="live_platform",
        description="B站直播间：弹幕、礼物、SC、舰长、进房、关注事件推送，直播间状态快照",
    )

    # Realtime event callback — per-event live signal, prompt via Signal.prompt
    async def on_live_event(event: LiveEvent, user_history: LiveUserHistory, prompt: str):
        parts = [event.to_natural()]

        if user_history.history:
            recent = user_history.get_history_events(max_count=config.max_user_history_size)
            if recent:
                parts.append(f"\n用户 {event.user_name} 的历史交互（供参考）：")
                for h in recent:
                    parts.append(f"  - {h.to_natural()}")

        if user_history.assessment and user_history.assessment.ai_profile:
            parts.append(f"\n用户 {event.user_name} 的综合评价：{user_history.assessment.ai_profile}")

        is_priority = event.event_type in (
            LiveEventType.super_gift,
            LiveEventType.medium_gift,
        )

        signal = LiveSignal().to_signal(
            "\n".join(parts),
            description=f"bilibili_live:{event.event_type.value}",
            priority=Priority.CRITICAL if is_priority else None,
        )
        signal.prompt = prompt
        matrix.session.add_signal(signal)

    history_storage = matrix.workspace.runtime().sub_storage("bilibili_live")
    live = BilibiliLive(
        on_event=on_live_event,
        history_storage=history_storage,
        config=config,
        mode=config.mode,
        room_id=config.room_id,
        access_key_id=config.access_key_id,
        access_key_secret=config.access_key_secret,
        app_id=config.app_id,
        identity_code=config.identity_code,
        logger=logger,
    )

    # Forward loop — send each unprocessed event as individual live signal.
    # LiveSignalNucleus handles batching and prompt injection.
    async def _forward_events():
        idle_count = 0
        idle_threshold = getattr(config, "idle_task_threshold", 3) or 3
        try:
            while True:
                await asyncio.sleep(config.snapshot_interval)
                events = await live.get_unprocessed_events()

                if not events:
                    idle_count += 1
                    if idle_count >= idle_threshold and config.idle_think_prompt:
                        signal = LiveSignal().to_signal(
                            config.idle_think_prompt,
                            description="bilibili_live:idle_explore",
                            priority=Priority.NOTICE,
                        )
                        matrix.session.add_signal(signal)
                        idle_count = 0
                    continue

                idle_count = 0
                for event in events:
                    signal = LiveSignal().to_signal(
                        event.to_natural(),
                        description=f"bilibili_live:{event.event_type.value}",
                    )
                    if config.idle_task_prompt:
                        signal.prompt = config.idle_task_prompt
                    matrix.session.add_signal(signal)
        except asyncio.CancelledError:
            pass

    forward_task: asyncio.Task | None = None

    async def _startup():
        nonlocal forward_task
        await live.start()
        forward_task = asyncio.create_task(_forward_events())

    async def _close():
        nonlocal forward_task
        if forward_task:
            forward_task.cancel()
        await live.stop()

    channel.build.startup(_startup)
    channel.build.close(_close)
    channel.build.context_messages(live.context_messages)

    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
