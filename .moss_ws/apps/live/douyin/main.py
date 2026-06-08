"""Douyin live stream app — WebSocket events -> live signals -> LiveSignalNucleus -> ghost."""
from pathlib import Path

from ghoshell_moss.core.blueprint.matrix import Matrix

from framework.apps.live.douyin_live import DouyinLive, DouyinLiveConfig, DouyinLiveEventType
from framework.apps.live.live_app_helper import LiveAppConfig, run_live_app
from framework.apps.live.live_signal_nucleus import LiveSignal


def _validate(config: DouyinLiveConfig) -> tuple[bool, str]:
    if not config.live_id:
        return False, "抖音直播未连接：live_id 为空，请在 douyin_live.yml 中配置"
    return True, ""


async def main(matrix: Matrix) -> None:
    await run_live_app(
        matrix,
        LiveAppConfig(
            channel_name="douyin_live",
            channel_description="抖音直播间：弹幕、礼物、进入、关注等事件推送，直播间状态快照",
            signal_prefix="douyin_live:",
            signal_class=LiveSignal,
            config_class=DouyinLiveConfig,
            config_dir=Path(__file__).parent / "config",
            gift_event_types=(DouyinLiveEventType.super_gift, DouyinLiveEventType.medium_gift),
            idle_description="douyin_live:idle_explore",
            storage_key="douyin_live",
            validate_config=_validate,
        ),
        lambda on_event, history_storage, config, logger: DouyinLive(
            on_event=on_event,
            history_storage=history_storage,
            config=config,
            logger=logger,
        ),
    )


if __name__ == "__main__":
    Matrix.discover().run(main)
