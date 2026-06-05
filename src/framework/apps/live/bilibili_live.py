"""B站直播弹幕采集 — 官方直播开放平台（open_live）和直连 WebSocket（room_id）两种模式。"""
import asyncio
import json
import logging
import random
from typing import Awaitable, Callable, Dict, List, Optional

import blivedm
import blivedm.models.open_live as open_models
import blivedm.models.web as web_models
from blivedm.clients.open_live import OpenLiveClient
from blivedm.clients.web import BLiveClient
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss import Message, Text
from ghoshell_moss.contracts import ConfigType
from ghoshell_moss.contracts.workspace import Storage
from pydantic import Field

from framework.apps.live.barrage_classify.classifier import BarrageClassifier
from framework.apps.live.barrage_classify.config import Priority
from framework.apps.live.douyin_live import (
    DouyinLiveEvent as LiveEvent,
    DouyinLiveEventType as LiveEventType,
    DouyinLiveUserHistory as LiveUserHistory,
    EventBuffer,
)
from framework.apps.utils import EnumEncoder


def _patch_session_brotli(client):
    """aiohttp 3.10+ 与 brotli 1.0.9 不兼容：禁用 HTTP brotli 编码。
    blivedm 的 WebSocket brotli 帧解压走 brotli.decompress() 单参数，不受影响。"""
    try:
        client._session._default_headers["Accept-Encoding"] = "gzip, deflate"
    except Exception:
        pass


class BilibiliLiveConfig(ConfigType):
    @classmethod
    def conf_name(cls) -> str:
        return "bilibili_live"

    mode: str = Field(default="room_id", description="接入模式：room_id | open_live")
    room_id: int = Field(default=0, description="测试用直播间 ID（room_id 模式）")
    access_key_id: str = Field(default="", description="开放平台 access_key_id（open_live 模式）")
    access_key_secret: str = Field(default="", description="开放平台 access_key_secret（open_live 模式）")
    app_id: int = Field(default=0, description="开放平台 app_id（open_live 模式）")
    identity_code: str = Field(default="", description="主播身份码，每次开播更新（open_live 模式）")
    p0_prompt: str = Field(default="", description="P0 弹幕事件提示词")
    gift_prompt: str = Field(default="", description="礼物/舰长/SC 提示词")
    max_user_history_size: int = Field(default=3)
    snapshot_interval: int = Field(default=10, description="快照生成间隔（秒）")
    max_events_in_snapshot: int = Field(default=20)
    event_retention_seconds: int = Field(default=300)
    idle_task_prompt: str = Field(default="")
    idle_think_prompt: str = Field(default="", description="闲时主动探索提示词")
    idle_task_threshold: int = Field(default=3, description="连续空快照次数阈值")


# ─── Web 模式（room_id）事件处理器 ────────────────────────────────────────────

class _WebHandler(blivedm.BaseHandler):
    """room_id 模式：把 blivedm web 事件转成 LiveEvent。"""

    def __init__(self, live: "BilibiliLive"):
        self._live = live

    def _on_heartbeat(self, client, message: web_models.HeartbeatMessage):
        self._live.current_users = message.popularity

    def _on_danmaku(self, client, message: web_models.DanmakuMessage):
        _, priority = self._live.classifier.classify(message.msg)
        event = LiveEvent(
            user_id=str(message.uid),
            user_name=message.uname,
            event_type=LiveEventType.chat,
            content=message.msg,
            priority=priority,
        )
        self._live._add_event(event)
        print(f"弹幕   [{message.uname}#{message.uid}]: {message.msg}")

    def _on_gift(self, client, message: web_models.GiftMessage):
        if message.coin_type == "silver":
            event_type = LiveEventType.small_gift
        elif message.total_coin <= 1000:
            event_type = LiveEventType.small_gift
        elif message.total_coin <= 10000:
            event_type = LiveEventType.medium_gift
        else:
            event_type = LiveEventType.super_gift

        event = LiveEvent(
            user_id=str(message.uid),
            user_name=message.uname,
            event_type=event_type,
            content=f"{message.gift_name}×{message.num}",
            priority=Priority.P0,
        )
        self._live._add_event(event, realtime=(event_type != LiveEventType.small_gift))
        print(f"礼物   [{message.uname}#{message.uid}]: {message.gift_name}×{message.num}")

    def _on_buy_guard(self, client, message: web_models.GuardBuyMessage):
        level = {1: "总督", 2: "提督", 3: "舰长"}.get(message.guard_level, "舰长")
        event = LiveEvent(
            user_id=str(message.uid),
            user_name=message.username,
            event_type=LiveEventType.super_gift,
            content=f"开通{level}：{message.gift_name}",
            priority=Priority.P0,
        )
        self._live._add_event(event, realtime=True)
        print(f"上舰   [{message.username}]: 开通{level}")

    def _on_super_chat(self, client, message: web_models.SuperChatMessage):
        event = LiveEvent(
            user_id=str(message.uid),
            user_name=message.uname,
            event_type=LiveEventType.super_gift,
            content=f"SC ¥{message.price}: {message.message}",
            priority=Priority.P0,
        )
        self._live._add_event(event, realtime=True)
        print(f"SC     [{message.uname}] ¥{message.price}: {message.message}")

    def _on_interact_word_v2(self, client, message: web_models.InteractWordV2Message):
        # msg_type: 1=进房 2=关注 4=特别关注 5=互粉 6=点赞
        if message.msg_type == 1:  # 进房，随机丢弃 80%
            if random.random() >= 0.8:
                event = LiveEvent(
                    user_id=str(message.uid),
                    user_name=message.username,
                    event_type=LiveEventType.enter,
                    priority=Priority.P3,
                )
                self._live._add_event(event)
            print(f"进房   [{message.username}#{message.uid}]")
        elif message.msg_type == 6:  # 点赞
            print(f"点赞   [{message.username}#{message.uid}]")
        elif message.msg_type in (2, 4, 5):  # 关注/特别关注/互粉
            event = LiveEvent(
                user_id=str(message.uid),
                user_name=message.username,
                event_type=LiveEventType.social,
                priority=Priority.P1,
            )
            self._live._add_event(event)
            print(f"关注   [{message.username}#{message.uid}]")


# ─── Open Live 模式事件处理器 ─────────────────────────────────────────────────

class _OpenLiveHandler(blivedm.BaseHandler):
    """open_live 模式：把官方开放平台事件转成 LiveEvent。"""

    def __init__(self, live: "BilibiliLive"):
        self._live = live

    def _on_open_live_danmaku(self, client, message: open_models.DanmakuMessage):
        _, priority = self._live.classifier.classify(message.msg)
        event = LiveEvent(
            user_id=message.open_id,
            user_name=message.uname,
            event_type=LiveEventType.chat,
            content=message.msg,
            priority=priority,
        )
        self._live._add_event(event)
        logging.getLogger("BilibiliLive").info("弹幕 [%s]: %s", message.uname, message.msg)

    def _on_open_live_gift(self, client, message: open_models.GiftMessage):
        if not message.paid:
            event_type = LiveEventType.small_gift
        elif message.r_price <= 1000:
            event_type = LiveEventType.small_gift
        elif message.r_price <= 10000:
            event_type = LiveEventType.medium_gift
        else:
            event_type = LiveEventType.super_gift

        event = LiveEvent(
            user_id=message.open_id,
            user_name=message.uname,
            event_type=event_type,
            content=f"{message.gift_name}×{message.gift_num}",
            priority=Priority.P0,
        )
        self._live._add_event(event, realtime=(event_type != LiveEventType.small_gift))

    def _on_open_live_buy_guard(self, client, message: open_models.GuardBuyMessage):
        level = {1: "总督", 2: "提督", 3: "舰长"}.get(message.guard_level, "舰长")
        user = message.user_info
        event = LiveEvent(
            user_id=user.open_id,
            user_name=user.uname,
            event_type=LiveEventType.super_gift,
            content=f"开通{level}",
            priority=Priority.P0,
        )
        self._live._add_event(event, realtime=True)

    def _on_open_live_super_chat(self, client, message: open_models.SuperChatMessage):
        event = LiveEvent(
            user_id=message.open_id,
            user_name=message.uname,
            event_type=LiveEventType.super_gift,
            content=f"SC ¥{message.rmb}: {message.message}",
            priority=Priority.P0,
        )
        self._live._add_event(event, realtime=True)

    def _on_open_live_like(self, client, message: open_models.LikeMessage):
        event = LiveEvent(
            user_id=message.open_id,
            user_name=message.uname,
            event_type=LiveEventType.social,
            priority=Priority.P2,
        )
        self._live._add_event(event)

    def _on_open_live_enter_room(self, client, message: open_models.RoomEnterMessage):
        if random.random() >= 0.8:
            event = LiveEvent(
                user_id=message.open_id,
                user_name=message.uname,
                event_type=LiveEventType.enter,
                priority=Priority.P3,
            )
            self._live._add_event(event)


# ─── 主类 ────────────────────────────────────────────────────────────────────

class BilibiliLive:
    """
    B站直播弹幕采集，接口与 DouyinLive 对齐。

    room_id 模式：blivedm 自动获取 buvid3，不需要 cookie，可监听任意公开直播间。
    open_live 模式：官方开放平台，需要 access_key + app_id + identity_code，仅限自己直播间。
    """

    def __init__(
        self,
        on_event: Callable[["LiveEvent", "LiveUserHistory", str], Awaitable[None]],
        history_storage: Storage,
        config: BilibiliLiveConfig,
        mode: str = "room_id",
        room_id: int = 0,
        access_key_id: str = "",
        access_key_secret: str = "",
        app_id: int = 0,
        identity_code: str = "",
        logger: LoggerItf = None,
    ):
        self._on_event = on_event
        self.config = config
        self.logger = logger or logging.getLogger("BilibiliLive")
        self._mode = mode

        if mode == "open_live":
            self._client = OpenLiveClient(
                access_key_id=access_key_id,
                access_key_secret=access_key_secret,
                app_id=app_id,
                room_owner_auth_code=identity_code,
            )
            self._client.set_handler(_OpenLiveHandler(self))
        else:
            self._client = BLiveClient(room_id=room_id)
            self._client.set_handler(_WebHandler(self))

        # 禁用 HTTP brotli 编码（aiohttp 3.10+ / brotli 1.0.9 API 不兼容）
        _patch_session_brotli(self._client)

        self.classifier = BarrageClassifier()
        self.event_buffer = EventBuffer()
        self.realtime_queue: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self.current_users: int = 0
        self.stats: Dict[str, int] = {"total_events": 0, "processed_events": 0}

        storage_key = f"bilibili_{mode}_{room_id}" if mode == "room_id" else "bilibili_open_live"
        self.history_storage = history_storage.sub_storage(storage_key)

        self._realtime_task: Optional[asyncio.Task] = None
        self._snapshot_task: Optional[asyncio.Task] = None
        self._start_lock = asyncio.Lock()
        self._is_stopped = asyncio.Event()
        self._current_snapshot: List[Message] = []
        self._snapshot_lock = asyncio.Lock()

    def _add_event(self, event: LiveEvent, realtime: bool = False):
        self.event_buffer.add(event)
        self.stats["total_events"] += 1
        if realtime:
            self.realtime_queue.put_nowait(event)

    async def start(self):
        async with self._start_lock:
            self._is_stopped.clear()
            self._client.start()
            if not self._realtime_task:
                self._realtime_task = asyncio.create_task(self._run_realtime())
            if not self._snapshot_task:
                self._snapshot_task = asyncio.create_task(self._run_snapshot())

    async def stop(self):
        if self._is_stopped.is_set():
            return
        self._is_stopped.set()
        self._client.stop()
        for task in (self._realtime_task, self._snapshot_task):
            if task:
                task.cancel()
        self._realtime_task = None
        self._snapshot_task = None

    # ── 实时处理（礼物、舰长、SC） ────────────────────────────────────────────

    async def _run_realtime(self):
        try:
            while True:
                event = await self.realtime_queue.get()
                if self.event_buffer.is_processed(event.event_id):
                    self.realtime_queue.task_done()
                    continue
                event.mark_processed("main")
                self.event_buffer.mark_processed(event.event_id)
                self.stats["processed_events"] += 1

                user_history = await self._get_user_history(event.user_id, event.user_name)
                if event.event_type in (LiveEventType.super_gift, LiveEventType.medium_gift):
                    prompt = self.config.gift_prompt
                elif event.event_type == LiveEventType.chat:
                    prompt = self.config.p0_prompt
                else:
                    prompt = self.config.gift_prompt

                await self._on_event(event, user_history, prompt)
                asyncio.create_task(self._save_user_event(event))
                self.realtime_queue.task_done()
        except asyncio.CancelledError:
            pass

    # ── 聚合（批量未处理事件）───────────────────────────────────────────────

    async def get_unprocessed_events(self) -> List[LiveEvent]:
        recent = [
            e for e in self.event_buffer.get_recent_events(self.config.max_events_in_snapshot)
            if e.is_recent(60) and not e.processed
        ]
        for event in recent:
            event.mark_processed("live")
            self.event_buffer.mark_processed(event.event_id)
            asyncio.create_task(self._save_user_event(event))
        return recent

    # ── 快照 ────────────────────────────────────────────────────────────────

    async def _run_snapshot(self):
        try:
            while True:
                await asyncio.sleep(self.config.snapshot_interval)
                self.event_buffer.clear_old_events(self.config.event_retention_seconds)
                await self._refresh_snapshot()
        except asyncio.CancelledError:
            pass

    async def _refresh_snapshot(self):
        recent = self.event_buffer.get_recent_events(self.config.max_events_in_snapshot)
        counts: Dict[str, int] = {}
        user_activity: Dict[str, int] = {}
        for e in recent:
            counts[e.event_type.value] = counts.get(e.event_type.value, 0) + 1
            user_activity[e.user_name] = user_activity.get(e.user_name, 0) + 1

        chat = counts.get("chat", 0)
        enter = counts.get("enter", 0)
        social = counts.get("social", 0)
        gifts = counts.get("super_gift", 0) + counts.get("medium_gift", 0) + counts.get("small_gift", 0)
        top_users = sorted(user_activity.items(), key=lambda x: x[1], reverse=True)[:3]

        msg = Message.new(name="__bilibili_live_overview__").with_content(
            Text(text="=== B站直播间状态概览 ==="),
            Text(text=f"人气值：{self.current_users}"),
            Text(text=f"弹幕：{chat}  进房：{enter}  关注：{social}  礼物/舰长/SC：{gifts}"),
        )
        if top_users:
            msg.with_content(
                Text(text="活跃用户：" + "  ".join(f"{u}（{c}次）" for u, c in top_users))
            )

        async with self._snapshot_lock:
            self._current_snapshot = [msg]

    async def context_messages(self) -> List[Message]:
        async with self._snapshot_lock:
            return self._current_snapshot.copy()

    # ── 用户历史 ─────────────────────────────────────────────────────────────

    @staticmethod
    def _history_filename(user_id: str, user_name: str) -> str:
        return f"bilibili_user_{user_name}#{user_id}.json"

    async def _get_user_history(self, user_id: str, user_name: str) -> LiveUserHistory:
        fname = self._history_filename(user_id, user_name)
        if not self.history_storage.exists(fname):
            return LiveUserHistory(user_id=user_id, user_name=user_name)
        raw = self.history_storage.get(fname)
        return LiveUserHistory.model_validate(json.loads(raw))

    async def _save_user_event(self, event: LiveEvent):
        try:
            history = await self._get_user_history(event.user_id, event.user_name)
            history.history.append(event)
            history.update_last_interaction_time()
            if event.event_type == LiveEventType.enter:
                history.update_last_enter_time()
            self.history_storage.put(
                self._history_filename(event.user_id, event.user_name),
                json.dumps(history.model_dump(), ensure_ascii=False, cls=EnumEncoder).encode("utf-8"),
            )
        except Exception:
            self.logger.exception("bilibili save_user_event failed for %s", event.user_name)
