"""EnvironmentChannel — 每帧注入稳态环境事实(time/date/uptime/location)的背景 channel。

不做 command，只挂 startup（空间维 HTTP init）和 context_messages（每帧注入）。
Shell 每帧收集 → moss_dynamic → 模型可见。
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from chinese_calendar import get_holiday_detail, get_solar_terms
from ghoshell_moss import Message, new_channel

_BIRTH_TIME = datetime.now()


@dataclass
class EnvFact:
    key: str
    tag: str  # 输出 tag：time | location | uptime
    description: str
    fetch: Callable[[datetime], str | None]


# -- time facts --------------------------------------------------


def _fetch_time_of_day(now: datetime) -> str:
    h = now.hour
    if h < 5:
        period = "凌晨"
    elif h < 9:
        period = "清晨"
    elif h < 12:
        period = "上午"
    elif h < 14:
        period = "中午"
    elif h < 18:
        period = "下午"
    elif h < 23:
        period = "晚上"
    else:
        period = "深夜"
    clock = h % 12 or 12
    return f"现在是{period}{clock}点多"


def _fetch_date_semantic(now: datetime) -> str:
    names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    weekday = names[now.weekday()]
    category = "工作日" if now.weekday() < 5 else "周末"
    return f"今天是{now.month}月{now.day}日{weekday}，{category}"


def _fetch_uptime(now: datetime) -> str | None:
    delta = now - _BIRTH_TIME
    hours = delta.total_seconds() / 3600
    if hours >= 24:
        return None
    minutes = delta.total_seconds() / 60
    if minutes < 1:
        return None
    if minutes < 60:
        return f"已运行约{minutes:.0f}分钟"
    return f"已运行约{hours:.0f}小时"


def _fetch_holiday(now: datetime) -> str | None:
    is_holiday, name = get_holiday_detail(now.date())
    if not is_holiday or not name:
        return None
    return f"今天是{name}"


def _fetch_solar_term(now: datetime) -> str | None:
    terms = get_solar_terms(now.date(), now.date())
    if not terms:
        return None
    return f"今天是{terms[0][1]}节气"


_TIME_FACTS: list[EnvFact] = [
    EnvFact(
        key="time_of_day",
        tag="time",
        description="当前时段（凌晨/清晨/上午/中午/下午/晚上/深夜）",
        fetch=_fetch_time_of_day,
    ),
    EnvFact(
        key="date_semantic",
        tag="time",
        description="当前日期、周几、工作日/周末",
        fetch=_fetch_date_semantic,
    ),
    EnvFact(
        key="holiday",
        tag="time",
        description="公历/农历节日（非节日静默跳过）",
        fetch=_fetch_holiday,
    ),
    EnvFact(
        key="solar_term",
        tag="time",
        description="二十四节气（非节气日静默跳过）",
        fetch=_fetch_solar_term,
    ),
]

_UPTIME_FACTS: list[EnvFact] = [
    EnvFact(
        key="uptime",
        tag="uptime",
        description="系统运行时长，超过24小时静默",
        fetch=_fetch_uptime,
    ),
]

# -- space facts --------------------------------------------------


class _LocationFact:
    def __init__(self) -> None:
        self._cache: str | None = None

    async def init(self) -> None:
        try:
            req = urllib.request.Request("http://myip.ipip.net")
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except Exception:
            return

        # "当前 IP：x.x.x.x  来自于：中国 陕西 西安  联通" → "中国 陕西 西安  联通"
        if "来自于：" in raw:
            raw = raw.split("来自于：", 1)[1]
        parts = raw.strip().split()
        if not parts:
            return

        # parts: ["中国", "陕西", "西安"] or ["中国", "陕西", "西安", "联通"] or ["美国", "洛杉矶"]
        if len(parts) >= 3:
            region = parts[1]
            city = parts[2]
            self._cache = f"你在{region}{city}"
        elif len(parts) == 2:
            self._cache = f"你在{parts[0]}{parts[1]}"
        else:
            self._cache = f"你在{parts[0]}"

    def fetch(self, now: datetime) -> str | None:
        return self._cache


_location = _LocationFact()

_SPACE_FACTS: list[EnvFact] = [
    EnvFact(
        key="location",
        tag="location",
        description="IP 定位城市/区县（启动时一次 HTTP 获取）",
        fetch=_location.fetch,
    ),
]


def _all_facts() -> list[EnvFact]:
    return _TIME_FACTS + _UPTIME_FACTS + _SPACE_FACTS


# -- channel ------------------------------------------------------

environment_chan = new_channel(
    name="environment",
    description="运行时环境感知：时间、日期、运行时长、位置，每帧自动注入",
)


@environment_chan.build.startup
async def startup() -> None:
    await _location.init()


@environment_chan.build.context_messages
def context_messages() -> list[Message]:
    now = datetime.now()
    by_tag: dict[str, list[str]] = {}
    for fact in _all_facts():
        try:
            result = fact.fetch(now)
            if result:
                by_tag.setdefault(fact.tag, []).append(result)
        except Exception:
            pass
    return [
        Message.new(tag=tag).with_content("\n".join(lines))
        for tag, lines in by_tag.items()
    ]
