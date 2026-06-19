"""Live app helper — shared boilerplate for live streaming apps.

Extracts the common 8-step flow from douyin/bilibili/douyin_loveshow/bilibili_loveshow:
  1. Load config from YAML
  2. Validate required fields + dynamic room_id override
  3. Create channel with noop fallback if unconfigured
  4. Set up on_live_event callback (gift immediate, normal batched)
  5. Create live instance via factory
  6. Set up event loop (forward or DanmuFilter flush)
  7. Register startup/close hooks + context_messages
  8. Provide channel to Matrix
"""
import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import LocalStorage, YamlConfigStore
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Priority

from framework.apps.live.danmu_filter import DanmuFilter, DanmuFilterConfig, DanmuFilterMode
from framework.apps.live.live_signal_nucleus import LiveSignal

RUNTIME_ROOM_ID_FILE = Path(__file__).parent.parent.parent.parent.parent / ".moss_ws" / "runtime" / "live_room_id.json"


def _read_dynamic_room_id() -> dict | None:
    """Read dynamic room_id from runtime file written by live_switch."""
    try:
        if RUNTIME_ROOM_ID_FILE.exists():
            return json.loads(RUNTIME_ROOM_ID_FILE.read_text())
    except Exception:
        pass
    return None


@dataclass
class LiveAppConfig:
    """Configuration for a live streaming app.

    Pass this to run_live_app() to eliminate boilerplate in main.py.
    """

    channel_name: str
    channel_description: str
    signal_prefix: str  # e.g. "douyin_live:"

    # Config
    config_class: type  # DouyinLiveConfig / BilibiliLiveConfig subclass
    config_dir: Path  # Path to config directory

    # Signal type: LiveSignal (chat) or InputSignal (loveshow)
    signal_class: type = LiveSignal

    # Gift event types for priority routing
    gift_event_types: tuple = ()

    # Danmu filter (None = per-event forward mode)
    danmu_filter_config: dict | None = None

    # Idle
    idle_description: str = ""  # e.g. "douyin_live:idle_explore"
    idle_task_threshold: int = 3
    idle_task_overdue: float = 30.0

    # Storage key for runtime sub_storage
    storage_key: str = ""

    # Validation: returns (is_valid: bool, warning_message: str)
    validate_config: Callable[[Any], tuple[bool, str]] | None = None

    # Extra kwargs for live constructor (beyond on_event, history_storage, config, logger)
    live_extra_kwargs: Callable[[Any], dict] | None = None

    # Optional setup before event loop (e.g. logging config)
    setup: Callable[[], None] | None = None


async def run_live_app(
    matrix: Matrix,
    app_config: LiveAppConfig,
    live_factory: Callable[..., Any],
) -> None:
    """Run a live streaming app with the standard 8-step flow.

    Args:
        matrix: Matrix runtime
        app_config: LiveAppConfig with channel, signal, filter, idle settings
        live_factory: callable(on_event, history_storage, config, logger) -> live instance
    """
    store = YamlConfigStore(LocalStorage(app_config.config_dir))
    config = store.get_or_create(app_config.config_class())
    logger = matrix.container.force_fetch(LoggerItf)

    if app_config.setup:
        app_config.setup()

    # Step 1: Dynamic config override (from live_switch runtime file)
    dynamic = _read_dynamic_room_id()
    if dynamic:
        if "live_id" in dynamic and hasattr(config, "live_id"):
            config.live_id = dynamic["live_id"]
            logger.info(f"LiveApp: override live_id={dynamic['live_id']} from live_switch")
        if "room_id" in dynamic and hasattr(config, "room_id"):
            try:
                config.room_id = int(dynamic["room_id"])
            except (ValueError, TypeError):
                config.room_id = dynamic["room_id"]
            logger.info(f"LiveApp: override room_id={dynamic['room_id']} from live_switch")
        if "mode" in dynamic and hasattr(config, "mode"):
            config.mode = dynamic["mode"]
            logger.info(f"LiveApp: override mode={dynamic['mode']} from live_switch")
        if "identity_code" in dynamic and hasattr(config, "identity_code"):
            config.identity_code = dynamic["identity_code"]
            logger.info(f"LiveApp: override identity_code from live_switch")

    # Step 2: Validate config
    if app_config.validate_config:
        is_valid, warning_msg = app_config.validate_config(config)
        if not is_valid:
            logger.warning(warning_msg)
            channel = new_channel(
                name=app_config.channel_name,
                description=app_config.channel_description + "（未配置）",
            )

            @channel.build.context_messages
            async def _noop(extra_context=None):
                return [warning_msg]

            await matrix.provide_channel(channel)
            return

    # Step 3: Create channel
    channel = new_channel(
        name=app_config.channel_name,
        description=app_config.channel_description,
    )

    # Step 4: on_live_event callback
    signal_cls = app_config.signal_class

    async def on_live_event(event, user_history, prompt):
        parts = [event.to_natural()]

        max_history = getattr(config, "max_user_history_size", 5)
        if user_history.history:
            recent = user_history.get_history_events(max_count=max_history)
            if recent:
                parts.append(f"\n用户 {event.user_name} 的历史交互（供参考，无需逐条回应）：")
                for h in recent:
                    parts.append(f"  - {h.to_natural()}")

        if user_history.assessment and user_history.assessment.ai_profile:
            parts.append(f"\n用户 {event.user_name} 的综合评价：{user_history.assessment.ai_profile}")

        is_gift = event.event_type in app_config.gift_event_types

        signal = signal_cls().to_signal(
            "\n".join(parts),
            description=f"{app_config.signal_prefix}{event.event_type.value}",
            priority=Priority.CRITICAL if is_gift else None,
        )
        signal.prompt = prompt
        matrix.session.add_signal(signal)

    # Step 5: Create live instance
    history_storage = matrix.workspace.runtime().sub_storage(app_config.storage_key or app_config.channel_name)
    extra_kwargs = app_config.live_extra_kwargs(config) if app_config.live_extra_kwargs else {}
    live = live_factory(
        on_event=on_live_event,
        history_storage=history_storage,
        config=config,
        logger=logger,
        **extra_kwargs,
    )

    # Step 6: Set up event loop (forward or DanmuFilter flush)
    danmu_cfg = app_config.danmu_filter_config
    if danmu_cfg is not None:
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

        async def _event_loop():
            idle_rounds = 0
            idle_threshold = getattr(config, "idle_task_threshold", app_config.idle_task_threshold) or app_config.idle_task_threshold
            idle_overdue = getattr(config, "idle_task_overdue", app_config.idle_task_overdue) or app_config.idle_task_overdue
            last_idle_at = 0.0
            try:
                while True:
                    await asyncio.sleep(config.snapshot_interval)
                    events = await live.get_unprocessed_events()
                    if not events:
                        idle_rounds += 1
                        if idle_rounds >= idle_threshold and config.idle_task_prompt:
                            now = time.monotonic()
                            if last_idle_at == 0.0 or (now - last_idle_at) >= idle_overdue:
                                signal = signal_cls().to_signal(
                                    config.idle_task_prompt,
                                    description=app_config.idle_description or f"{app_config.signal_prefix}idle",
                                )
                                matrix.session.add_signal(signal)
                                last_idle_at = now
                                idle_rounds = 0
                        continue

                    idle_rounds = 0
                    result = danmu_filter.filter(events)
                    if not result.output:
                        continue

                    signal = signal_cls().to_signal(
                        result.output,
                        description=f"{app_config.signal_prefix}advisor_batch",
                    )
                    matrix.session.add_signal(signal)
            except asyncio.CancelledError:
                pass
    else:
        async def _event_loop():
            idle_count = 0
            idle_threshold = getattr(config, "idle_task_threshold", app_config.idle_task_threshold) or app_config.idle_task_threshold
            try:
                while True:
                    await asyncio.sleep(config.snapshot_interval)
                    events = await live.get_unprocessed_events()

                    if not events:
                        idle_count += 1
                        if idle_count >= idle_threshold and config.idle_think_prompt:
                            signal = signal_cls().to_signal(
                                "（弹幕暂时安静）",
                                description=app_config.idle_description or f"{app_config.signal_prefix}idle_explore",
                                priority=Priority.NOTICE,
                            )
                            signal.prompt = config.idle_think_prompt
                            matrix.session.add_signal(signal)
                            idle_count = 0
                        continue

                    idle_count = 0
                    for event in events:
                        signal = signal_cls().to_signal(
                            event.to_natural(),
                            description=f"{app_config.signal_prefix}{event.event_type.value}",
                        )
                        if config.idle_task_prompt:
                            signal.prompt = config.idle_task_prompt
                        matrix.session.add_signal(signal)
            except asyncio.CancelledError:
                pass

    # Step 7: Register startup/close hooks
    event_task: asyncio.Task | None = None

    async def _startup():
        nonlocal event_task
        await live.start()
        event_task = asyncio.create_task(_event_loop())

    async def _close():
        nonlocal event_task
        if event_task:
            event_task.cancel()
        await live.stop()

    channel.build.startup(_startup)
    channel.build.close(_close)
    channel.build.context_messages(live.context_messages)
    # channel.build.idle()

    # Step 8: Provide channel
    await matrix.provide_channel(channel)
