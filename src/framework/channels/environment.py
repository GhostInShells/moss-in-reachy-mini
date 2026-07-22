"""EnvironmentChannel — 每帧注入运行时稳态事实(time/date/uptime)的背景 channel。

不做 command,只挂 context_messages。Shell 每帧收集 → moss_dynamic → 模型可见。
"""

from __future__ import annotations

from datetime import datetime

from ghoshell_moss import PyChannel, Message

_BIRTH_TIME = datetime.now()


def _fact_time_of_day(now: datetime) -> str:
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


def _fact_date_semantic(now: datetime) -> str:
    names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    weekday = names[now.weekday()]
    category = "工作日" if now.weekday() < 5 else "周末"
    return f"今天是{weekday},{category}"


def _fact_uptime(now: datetime) -> str | None:
    delta = now - _BIRTH_TIME
    minutes = delta.total_seconds() / 60
    if minutes < 1:
        return None
    if minutes < 60:
        return f"已运行约{minutes:.0f}分钟"
    hours = minutes / 60
    return f"已运行约{hours:.0f}小时"


_ENV_FACTS = [_fact_time_of_day, _fact_date_semantic, _fact_uptime]


def _collect_environment_messages() -> list[Message]:
    now = datetime.now()
    parts: list[str] = []
    for fn in _ENV_FACTS:
        try:
            result = fn(now)
            if result:
                parts.append(result)
        except Exception:
            pass
    if not parts:
        return []
    return [Message.new(tag="environment").with_content("。".join(parts) + "。")]


environment_chan = PyChannel(
    name="environment",
    description="运行时环境感知: 当前时间、日期、运行时长, 每帧自动注入",
)

environment_chan.build.context_messages(_collect_environment_messages)
