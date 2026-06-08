"""B站双 Ghost 恋爱秀 app — 弹幕军师团模式。

与 bilibili_live 共用核心采集库（BilibiliLive），聚合层引入 DanmuFilter（advisor 模式），
输出「军师团意见」格式。
"""
import logging
import yaml
from pathlib import Path

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import InputSignal

from framework.apps.live.bilibili_live import BilibiliLive, BilibiliLiveConfig
from framework.apps.live.douyin_live import DouyinLiveEventType
from framework.apps.live.live_app_helper import LiveAppConfig, run_live_app


class BilibiliLoveshowConfig(BilibiliLiveConfig):
    """B站恋爱秀配置，conf_name 独立于 bilibili_live。"""

    @classmethod
    def conf_name(cls) -> str:
        return "bilibili_loveshow"


def _load_danmu_config(config_dir: Path) -> dict:
    config_path = config_dir / "bilibili_loveshow.yml"
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text())
        return raw.get("danmu_filter", {}) if isinstance(raw, dict) else {}
    return {}


def _validate(config: BilibiliLoveshowConfig) -> tuple[bool, str]:
    if config.mode == "open_live":
        if not config.identity_code:
            return False, "B站直播未连接：identity_code 为空"
    elif config.mode == "room_id":
        if not config.room_id:
            return False, "B站直播未连接：room_id 为空"
    return True, ""


def _extra_kwargs(config: BilibiliLoveshowConfig) -> dict:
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
    config_dir = Path(__file__).parent / "config"
    danmu_cfg = _load_danmu_config(config_dir)

    await run_live_app(
        matrix,
        LiveAppConfig(
            channel_name="bilibili_loveshow",
            channel_description="B站直播间（恋爱秀模式）：弹幕军师团过滤 + 聚合",
            signal_prefix="bilibili_loveshow:",
            signal_class=InputSignal,
            config_class=BilibiliLoveshowConfig,
            config_dir=config_dir,
            gift_event_types=(DouyinLiveEventType.super_gift, DouyinLiveEventType.medium_gift),
            danmu_filter_config=danmu_cfg,
            idle_description="bilibili_loveshow:idle",
            idle_task_threshold=3,
            idle_task_overdue=30,
            storage_key="bilibili_loveshow",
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
