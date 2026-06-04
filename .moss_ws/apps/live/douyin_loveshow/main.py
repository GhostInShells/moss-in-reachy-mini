"""抖音双 Ghost 恋爱秀 app — 弹幕军师团模式。

与 douyin_live 共用核心采集库（DouyinLive），聚合层引入 DanmuFilter（advisor 模式），
输出「军师团意见」格式：过滤 chat 类型 → 去噪 → 语义去重聚合 → 硬上限 top 5。
"""
import asyncio
import yaml
from pathlib import Path

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import LocalStorage, YamlConfigStore
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import InputSignal

from framework.apps.live.douyin_live import (
    DouyinLive,
    DouyinLiveConfig,
    DouyinLiveEvent,
    DouyinLiveEventType,
    DouyinLiveUserHistory,
)
from framework.apps.live.danmu_filter import DanmuFilter, DanmuFilterConfig, DanmuFilterMode


class DouyinLoveshowConfig(DouyinLiveConfig):
    """抖音恋爱秀配置，conf_name 独立于 douyin_live。"""

    @classmethod
    def conf_name(cls) -> str:
        return "douyin_loveshow"


def _load_danmu_config(config_dir: Path) -> dict:
    """从 YAML 中读取 danmu_filter 段配置。"""
    config_path = config_dir / "douyin_loveshow.yml"
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text())
        return raw.get("danmu_filter", {}) if isinstance(raw, dict) else {}
    return {}


async def main(matrix: Matrix) -> None:
    config_dir = Path(__file__).parent / "config"
    store = YamlConfigStore(LocalStorage(config_dir))
    config = store.get_or_create(DouyinLoveshowConfig())
    logger = matrix.container.force_fetch(LoggerItf)

    if not config.live_id:
        logger.warning("DouyinLoveshow: live_id is empty")
        channel = new_channel(
            name="douyin_loveshow",
            description="抖音直播间（恋爱秀模式，live_id 未配置）",
        )

        @channel.build.context_messages
        async def _noop():
            return ["抖音直播未连接：live_id 为空"]

        await matrix.provide_channel(channel)
        return

    # 初始化弹幕过滤器（军师团模式）
    danmu_cfg = _load_danmu_config(config_dir)
    danmu_filter = DanmuFilter(DanmuFilterConfig(
        mode=DanmuFilterMode.ADVISOR,
        max_items=danmu_cfg.get("max_items", 5),
        dedup_threshold=danmu_cfg.get("dedup_threshold", 0.7),
        min_text_length=danmu_cfg.get("min_text_length", 3),
        filter_noise=danmu_cfg.get("filter_noise", True),
        include_count=True,
        header_template="[军师团意见 - 本轮收到 {total} 条]",
        item_template="×{count}人: {text}",
        footer_template="（其余已过滤）",
    ))

    channel = new_channel(
        name="douyin_loveshow",
        description="抖音直播间（恋爱秀模式）：弹幕军师团过滤 + 聚合",
    )

    # 事件回调 — 礼物/高优先级事件即时推送，不变
    async def on_live_event(
        event: DouyinLiveEvent,
        user_history: DouyinLiveUserHistory,
        prompt: str,
    ):
        parts = [event.to_natural()]
        if user_history.history:
            recent = user_history.get_history_events(max_count=config.max_user_history_size)
            if recent:
                parts.append(f"\n用户 {event.user_name} 的历史交互（供参考）：")
                for h in recent:
                    parts.append(f"  - {h.to_natural()}")
        if user_history.assessment and user_history.assessment.ai_profile:
            parts.append(f"\n用户 {event.user_name} 的综合评价：{user_history.assessment.ai_profile}")

        is_gift = event.event_type in (DouyinLiveEventType.super_gift, DouyinLiveEventType.medium_gift)

        signal = InputSignal().to_signal(
            "\n".join(parts),
            description=f"douyin_loveshow:{event.event_type.value}",
            priority=99 if is_gift else None,
        )
        signal.prompt = prompt
        matrix.session.add_signal(signal)

    history_storage = matrix.workspace.runtime().sub_storage("douyin_loveshow")
    live = DouyinLive(
        on_event=on_live_event,
        history_storage=history_storage,
        config=config,
        logger=logger,
    )

    # 聚合循环 — 通过 DanmuFilter 输出军师团格式
    async def _run_aggregation():
        try:
            while True:
                await asyncio.sleep(config.snapshot_interval)
                events = await live.get_unprocessed_events()
                if not events:
                    continue

                result = danmu_filter.filter(events)
                if not result.output:
                    continue

                # 礼物即时推送已在 on_live_event 中处理，
                # 聚合层只输出 chat 类型的军师团意见
                matrix.session.add_input_signal(
                    result.output,
                    description="douyin_loveshow:advisor_batch",
                )
        except asyncio.CancelledError:
            pass

    aggregation_task: asyncio.Task | None = None

    async def _startup():
        nonlocal aggregation_task
        await live.start()
        aggregation_task = asyncio.create_task(_run_aggregation())

    async def _close():
        nonlocal aggregation_task
        if aggregation_task:
            aggregation_task.cancel()
        await live.stop()

    channel.build.startup(_startup)
    channel.build.close(_close)
    channel.build.context_messages(live.context_messages)

    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
