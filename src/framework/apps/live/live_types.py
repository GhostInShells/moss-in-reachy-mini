"""Shared live event types — extracted from douyin_live.py to decouple platform code
from shared framework modules (danmu_filter, live_app_helper, bilibili_live)."""

import asyncio
import enum
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Set

from ghoshell_common.helpers import uuid
from ghoshell_moss.contracts import ConfigType
from pydantic import BaseModel, Field

from framework.apps.live.barrage_classify.config import Priority


# ── Config ────────────────────────────────────────────────────────────────────

class DouyinLiveConfig(ConfigType):
    @classmethod
    def conf_name(cls) -> str:
        return "douyin_live"

    live_id: str = Field(default="", description="douyin live id")
    p0_prompt: str = Field(default="", description="douyin p0 prompt")
    p0_overdue: int = Field(default=30, description="douyin p0 overdue")
    gift_prompt: str = Field(default="", description="douyin gift prompt")
    max_user_history_size: int = Field(default=3, description="max user history size")
    snapshot_interval: int = Field(default=10, description="快照生成间隔（秒）")
    max_events_in_snapshot: int = Field(default=20, description="每次快照最多包含的事件数")
    event_retention_seconds: int = Field(default=300, description="事件保留时间（秒）")
    idle_task_threshold: int = Field(default=5, description="闲时任务触发阈值（秒）")
    idle_task_overdue: int = Field(default=30, description="定时任务触发间隔（秒）")
    idle_task_prompt: str = Field(default="", description="定时任务的提示词")
    idle_think_prompt: str = Field(default="", description="闲时思考的提示词")
    deduplication_window: int = Field(default=120, description="去重时间窗口（秒）")
    max_enter_events_per_snapshot: int = Field(default=3, description="每个快照最多包含的进入事件数")
    enter_event_cooldown: int = Field(default=30, description="同一用户进入事件的冷却时间（秒）")
    enable_smart_filtering: bool = Field(default=True, description="启用智能过滤")
    min_chat_length_for_response: int = Field(default=3, description="需要响应的弹幕最小长度")
    max_events_per_user: int = Field(default=2, description="同一用户在每个快照中的最大事件数")


# ── Event Types ───────────────────────────────────────────────────────────────

class DouyinLiveEventType(enum.Enum):
    super_gift = "super_gift"
    medium_gift = "medium_gift"
    small_gift = "small_gift"
    chat = "chat"
    enter = "enter"
    like = "like"
    social = "social"
    periodic = "periodic"

    def to_natural(self):
        return {
            DouyinLiveEventType.super_gift: "送出超级礼物",
            DouyinLiveEventType.medium_gift: "送出中等礼物",
            DouyinLiveEventType.small_gift: "送出小礼物",
            DouyinLiveEventType.chat: "说",
            DouyinLiveEventType.enter: "进入直播间",
            DouyinLiveEventType.social: "点击关注",
            DouyinLiveEventType.periodic: "定时任务触发"
        }.get(self, self.value)


# ── Event / History Models ────────────────────────────────────────────────────

class DouyinLiveEvent(BaseModel):
    event_id: str = Field(default_factory=uuid, description="事件唯一ID")
    user_id: str = Field(default_factory=str, description="douyin user id")
    user_name: str = Field(default_factory=str, description="douyin user name")
    event_type: DouyinLiveEventType = Field(description="type")
    content: str = Field(default_factory=str, description="user do what")
    processed: bool = Field(default=False, description="是否已被处理")
    processed_by: Optional[str] = Field(default=None, description="被哪个Agent处理")
    processed_at: Optional[int] = Field(default=None, description="处理时间")
    create_at: int = Field(default_factory=lambda: int(time.time()), description="time")
    priority: Optional[Priority] = Field(default=None, description="事件优先级")
    bar_type: Optional[str] = Field(default=None, description="弹幕类型")

    def to_natural(self):
        local_time = time.localtime(self.create_at)
        time_str = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        res = f"{time_str} {self.user_name} {self.event_type.to_natural()}"
        if self.content:
            res = f"{res} {self.content}"
        return res

    def mark_processed(self, agent_name: str = "main"):
        self.processed = True
        self.processed_by = agent_name
        self.processed_at = int(time.time())

    def is_recent(self, seconds: int = 60) -> bool:
        return time.time() - self.create_at <= seconds


class DouyinLiveUserAssessment(BaseModel):
    ai_profile: str = Field(default="", description="ai profile")


class DouyinLiveUserHistory(BaseModel):
    user_id: str = Field(default_factory=str, description="douyin user id")
    user_name: str = Field(default_factory=str, description="douyin user name")
    is_core_user: bool = Field(default=False, description="is special user")
    history: List[DouyinLiveEvent] = Field(default_factory=list, description="douyin user history")
    assessment: DouyinLiveUserAssessment = Field(default_factory=DouyinLiveUserAssessment, description="assessment")
    last_enter_time: Optional[int] = Field(default=None, description="最后进入时间")
    last_interaction_time: Optional[int] = Field(default=None, description="最后交互时间")

    def get_history_events(self, *event_types: DouyinLiveEventType, max_count=3) -> List[DouyinLiveEvent]:
        res = []
        count = 0
        for event in reversed(self.history):
            if len(event_types) == 0 or event.event_type in event_types:
                res.append(event)
                count += 1
            if count >= max_count:
                break
        res.reverse()
        return res

    def update_last_enter_time(self):
        self.last_enter_time = int(time.time())

    def update_last_interaction_time(self):
        self.last_interaction_time = int(time.time())

    def check_core_user(self):
        chat_like_count = len(self.get_history_events(
            DouyinLiveEventType.chat,
            DouyinLiveEventType.like,
            max_count=3,
        ))
        gift_social_count = len(self.get_history_events(
            DouyinLiveEventType.small_gift,
            DouyinLiveEventType.medium_gift,
            DouyinLiveEventType.super_gift,
            DouyinLiveEventType.social,
            max_count=1,
        ))
        if chat_like_count < 3 and gift_social_count < 1:
            return False
        return True


# ── EventBuffer ───────────────────────────────────────────────────────────────

@dataclass
class EventBuffer:
    events: deque = field(default_factory=deque)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    processed_events: Set[str] = field(default_factory=set)

    def add(self, event: DouyinLiveEvent):
        self.events.append(event)

    def get_recent_events(self, max_count: int = 20) -> List[DouyinLiveEvent]:
        count = min(max_count, len(self.events))
        return list(self.events)[-count:]

    def clear_old_events(self, retention_seconds: int):
        current_time = time.time()
        cutoff_time = current_time - retention_seconds
        first_valid_index = 0
        for i, event in enumerate(self.events):
            if event.create_at >= cutoff_time:
                first_valid_index = i
                break
        if first_valid_index > 0:
            for _ in range(first_valid_index):
                self.events.popleft()
        self.processed_events = {
            event.event_id for event in self.events
            if event.event_id in self.processed_events
        }

    def clear_all(self):
        self.events.clear()
        self.processed_events.clear()

    def is_processed(self, event_id: str) -> bool:
        return event_id in self.processed_events

    def mark_processed(self, event_id: str):
        self.processed_events.add(event_id)
