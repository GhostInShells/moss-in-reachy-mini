"""B站直播 app — 官方直播开放平台 / 直连 WebSocket -> live signals -> LiveSignalNucleus -> ghost."""
import logging
from pathlib import Path

from ghoshell_moss.core.blueprint.matrix import Matrix

from framework.apps.live.bilibili_live import BilibiliLive, BilibiliLiveConfig, LiveEventType
from framework.apps.live.live_app_helper import LiveAppConfig, run_live_app
from framework.apps.live.live_signal_nucleus import LiveSignal


def _validate(config: BilibiliLiveConfig) -> tuple[bool, str]:
    if config.mode == "open_live":
        if not config.identity_code:
            return False, "B站直播未连接：identity_code 为空，请在 bilibili_live.yml 中配置"
    elif config.mode == "room_id":
        if not config.room_id:
            return False, "B站直播未连接：room_id 为空，请在 bilibili_live.yml 中配置"
    return True, ""


def _extra_kwargs(config: BilibiliLiveConfig) -> dict:
    return {
        "mode": config.mode,
        "room_id": config.room_id,
        "access_key_id": config.access_key_id,
        "access_key_secret": config.access_key_secret,
        "app_id": config.app_id,
        "identity_code": config.identity_code,
    }


async def main(matrix: Matrix) -> None:
    logging.getLogger("blivedm").setLevel(logging.ERROR)
    await run_live_app(
        matrix,
        LiveAppConfig(
            channel_name="live_platform",
            channel_description="B站直播间：弹幕、礼物、SC、舰长、进房、关注事件推送，直播间状态快照",
            signal_prefix="bilibili_live:",
            signal_class=LiveSignal,
            config_class=BilibiliLiveConfig,
            config_dir=Path(__file__).parent / "config",
            gift_event_types=(LiveEventType.super_gift, LiveEventType.medium_gift),
            idle_description="bilibili_live:idle_explore",
            storage_key="bilibili_live",
            validate_config=_validate,
            live_extra_kwargs=_extra_kwargs,
        ),
        lambda on_event, history_storage, config, logger, **kw: BilibiliLive(
            on_event=on_event,
            history_storage=history_storage,
            config=config,
            logger=logger,
            **kw,
        ),
    )


if __name__ == "__main__":
    Matrix.discover().run(main)
