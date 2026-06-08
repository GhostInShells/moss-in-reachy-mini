"""抖音双 Ghost 恋爱秀 app — 弹幕军师团模式。

与 douyin_live 共用核心采集库（DouyinLive），聚合层引入 DanmuFilter（advisor 模式），
输出「军师团意见」格式：过滤 chat 类型 → 去噪 → 语义去重聚合 → 硬上限 top 5。
"""
import yaml
from pathlib import Path

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import InputSignal

from framework.apps.live.douyin_live import DouyinLive, DouyinLiveConfig, DouyinLiveEventType
from framework.apps.live.live_app_helper import LiveAppConfig, run_live_app


class DouyinLoveshowConfig(DouyinLiveConfig):
    """抖音恋爱秀配置，conf_name 独立于 douyin_live。"""

    @classmethod
    def conf_name(cls) -> str:
        return "douyin_loveshow"


def _load_danmu_config(config_dir: Path) -> dict:
    config_path = config_dir / "douyin_loveshow.yml"
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text())
        return raw.get("danmu_filter", {}) if isinstance(raw, dict) else {}
    return {}


def _validate(config: DouyinLoveshowConfig) -> tuple[bool, str]:
    if not config.live_id:
        return False, "抖音直播未连接：live_id 为空"
    return True, ""


async def main(matrix: Matrix) -> None:
    config_dir = Path(__file__).parent / "config"
    danmu_cfg = _load_danmu_config(config_dir)

    await run_live_app(
        matrix,
        LiveAppConfig(
            channel_name="douyin_loveshow",
            channel_description="抖音直播间（恋爱秀模式）：弹幕军师团过滤 + 聚合",
            signal_prefix="douyin_loveshow:",
            signal_class=InputSignal,
            config_class=DouyinLoveshowConfig,
            config_dir=config_dir,
            gift_event_types=(DouyinLiveEventType.super_gift, DouyinLiveEventType.medium_gift),
            danmu_filter_config=danmu_cfg,
            idle_description="douyin_loveshow:idle",
            idle_task_threshold=3,
            idle_task_overdue=30,
            storage_key="douyin_loveshow",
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
