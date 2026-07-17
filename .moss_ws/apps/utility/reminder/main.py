"""Reminder App — time-driven proactive signal infrastructure.

Channel commands: add, list, cancel, ack, snooze
Scheduler: APScheduler 3.x AsyncIOScheduler, one job per reminder
Persistence: JSON at runtime/reminders.json
Panel: read-only agenda page + SSE at http://127.0.0.1:20881/ (see panel.html)
"""
import asyncio
import sys
import uuid
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path

import orjson
from aiohttp import web
from apscheduler.jobstores.base import JobLookupError
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger
from ghoshell_moss.contracts.configs import ConfigType, YamlConfigStore
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Priority

from framework.mindflow.reminder_nucleus import ReminderSignal

_STALE_TIMEOUT = 60.0
# 强化追击序列：每级在上一次播报后 N 秒触发。NOTICE 及以下只追第一级，WARNING 及以上走完整序列。
# 首级 60s：30s 会和用户回应窗口撞车（强化信号抢占 in-flight 的 ack/snooze 命令，实测踩过）。
_REINFORCE_DELAYS = (60.0, 120.0, 300.0)
_REINFORCE_STRENGTH = 120
_REINFORCE_STRENGTH_STEP = 20
_REINFORCE_STALE_TIMEOUT = 30.0

# 面板快照里 upcoming 的条数上限；面板是时间线不是全量清单，权威源永远是 reminder:list
_UPCOMING_CAP = 8
# 追击链在 pending_acks 快照上打的面板元数据 key。snooze 写回 reminders 前必须剥掉，
# 不让它们泄漏进 reminders.json
_PANEL_META_KEYS = ("fired_at", "reinforce_level", "reinforce_total", "next_reinforce_at")


class ReminderPanelConfig(ConfigType):
    """Agenda panel HTTP server（localhost 只读，无鉴权）。端口纪律：避开 3000/8000（reflex/MOSHI）。"""

    host: str = "127.0.0.1"
    port: int = 20881

    @classmethod
    def conf_name(cls) -> str:
        return "reminder_panel"


def _parse_scheduled_at(scheduled_at: str, minutes: float, seconds: float = 0.0) -> datetime:
    """Resolve scheduled_at + minutes/seconds countdown into an absolute UTC datetime."""
    total_seconds = minutes * 60 + seconds
    if total_seconds > 0:
        return datetime.now(timezone.utc) + timedelta(seconds=total_seconds)

    # Full ISO string (with or without timezone)
    try:
        dt = datetime.fromisoformat(scheduled_at)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass

    # HH:MM shorthand — resolve against local time, push to tomorrow if past
    try:
        parts = scheduled_at.split(":")
        t = dt_time(int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
        local_now = datetime.now().astimezone()
        candidate = datetime.combine(local_now.date(), t, tzinfo=local_now.tzinfo)
        if candidate <= local_now:
            candidate += timedelta(days=1)
        return candidate.astimezone(timezone.utc)
    except (ValueError, IndexError):
        pass

    raise ValueError(f"无法解析时间：{scheduled_at!r}。支持 ISO 日期时间或 HH:MM")


def _to_utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _make_trigger(trigger_time: datetime, repeat: str):
    """Build an APScheduler trigger from a scheduled_at datetime and repeat rule.

    Returns a DateTrigger for one-shot reminders, or a cron/interval trigger
    for recurring ones. Raises ValueError on invalid repeat rules.
    """
    if not repeat:
        return DateTrigger(run_date=trigger_time)

    local = trigger_time.astimezone()

    if repeat == "daily":
        return CronTrigger(hour=local.hour, minute=local.minute,
                           start_date=trigger_time, timezone=local.tzinfo)
    if repeat == "weekday":
        return CronTrigger(day_of_week="mon-fri", hour=local.hour, minute=local.minute,
                           start_date=trigger_time, timezone=local.tzinfo)
    if repeat.startswith("interval:"):
        spec = repeat[len("interval:"):]
        try:
            if spec.endswith("m"):
                minutes = int(spec[:-1])
                if minutes > 0:
                    return IntervalTrigger(minutes=minutes, start_date=trigger_time)
            elif spec.endswith("h"):
                hours = int(spec[:-1])
                if hours > 0:
                    return IntervalTrigger(hours=hours, start_date=trigger_time)
        except ValueError:
            pass

    raise ValueError(f"无效的 repeat 规则：{repeat!r}")


def _reinforce_count(priority: int) -> int:
    """NOTICE 及以下只强化一次；WARNING 及以上走完整递进追击序列。"""
    return len(_REINFORCE_DELAYS) if priority >= Priority.WARNING else 1


def _fmt_delay(seconds: float) -> str:
    return f"{int(seconds) // 60} 分钟" if seconds >= 60 else f"{int(seconds)} 秒"


def _build_signal(r: dict, *, priority: int, stale_timeout: float, hint: str):
    return ReminderSignal(
        title=r["title"],
        content=r.get("content", ""),
        scheduled_at=r["scheduled_at"],
        repeat=r.get("repeat", ""),
        reminder_id=r["id"],
        created_at=r.get("created_at", ""),
    ).to_signal(
        r["title"] + (f"\n{r['content']}" if r.get("content") else ""),
        description=f"reminder:{r['title']}",
        priority=priority,
        stale_timeout=stale_timeout,
        hint=hint,
    )


def build_snapshot(
    reminders: list[dict],
    pending_acks: dict[str, dict],
    now: datetime,
    next_runs: dict[str, str] | None = None,
) -> dict:
    """构建面板全量状态快照（纯函数，不碰 scheduler）。

    :param next_runs: id → 下次触发时间 ISO。修复「停机期间错过的重复提醒
        scheduled_at 停留在过去」的显示边缘——caller 从 scheduler jobs 取，
        这里只在 scheduled_at 已过且为重复提醒时替换显示时间。
    """
    next_runs = next_runs or {}
    upcoming = []
    for r in sorted(reminders, key=lambda x: _to_utc(datetime.fromisoformat(x["scheduled_at"]))):
        scheduled_at = r["scheduled_at"]
        if r.get("repeat") and _to_utc(datetime.fromisoformat(scheduled_at)) < now:
            scheduled_at = next_runs.get(r["id"], scheduled_at)
        upcoming.append({
            "id": r["id"],
            "title": r["title"],
            "content": r.get("content", ""),
            "scheduled_at": scheduled_at,
            "repeat": r.get("repeat", ""),
            "priority": int(r.get("priority", Priority.NOTICE)),
        })
    pending = [
        {
            "id": snap["id"],
            "title": snap["title"],
            "priority": int(snap.get("priority", Priority.NOTICE)),
            "fired_at": snap.get("fired_at", ""),
            "reinforce_level": int(snap.get("reinforce_level", 0)),
            "reinforce_total": int(snap.get("reinforce_total", 1)),
            "next_reinforce_at": snap.get("next_reinforce_at", ""),
        }
        for snap in pending_acks.values()
    ]
    return {
        "server_time": now.isoformat(),
        "upcoming": upcoming[:_UPCOMING_CAP],
        "upcoming_total": len(upcoming),
        "pending": pending,
    }


def format_sse_event(event: str, data: dict) -> bytes:
    """SSE 帧：event + 单行 JSON data + 空行终止。"""
    return f"event: {event}\ndata: {orjson.dumps(data).decode()}\n\n".encode()


async def main(matrix: Matrix) -> None:
    json_path = matrix.cell_workspace.runtime().abspath() / "reminders.json"

    reminders: list[dict] = []
    # 已播报待用户确认的提醒（id → 提醒快照）。通过 context_messages 持续注入 Ghost 上下文，
    # 否则「等用户回应再 ack」的指令和 reminder_id 活不过一个回合——实测 Ghost 会忘掉或编造 ID。
    # 快照同时是 snooze 重新排期的数据来源（一次性提醒触发后已从 reminders 移除）。
    pending_acks: dict[str, dict] = {}
    scheduler = AsyncIOScheduler()

    # 面板 SSE 广播：版本计数器 + Event。set() 同步唤醒当前所有 waiter 后立即 clear() 重臂，
    # SSE handler 靠 sent != panel_version 补漏 set/clear 间隙，不会丢更新。
    panel_version = 0
    panel_changed = asyncio.Event()

    def _notify() -> None:
        nonlocal panel_version
        panel_version += 1
        panel_changed.set()
        panel_changed.clear()

    def _load() -> None:
        nonlocal reminders
        if not json_path.exists():
            return
        try:
            data = orjson.loads(json_path.read_bytes())
        except Exception:
            return
        now = datetime.now(timezone.utc)
        kept = []
        for r in data:
            try:
                scheduled_at = _to_utc(datetime.fromisoformat(r["scheduled_at"]))
                repeat = r.get("repeat", "")
                # One-shot expired → discard; recurring → keep as-is (trigger fires at next cron slot)
                if scheduled_at > now or repeat:
                    kept.append(r)
            except Exception:
                pass
        reminders = kept

    def _save() -> None:
        json_path.write_bytes(orjson.dumps(reminders, option=orjson.OPT_INDENT_2))
        _notify()

    async def _fire_signal(r: dict) -> None:
        signal = _build_signal(
            r,
            priority=r.get("priority", Priority.NOTICE),
            stale_timeout=_STALE_TIMEOUT,
            hint=(
                f"定时提醒到期：{r['title']}。请立即主动语音告知用户。"
                f"本回合只播报，不要调用 ack/snooze——也不要用延时块（<_ timeout>）预约 ack，"
                f"那等于替用户编造回应。等用户真的回应（如\"知道了\"\"好的\"）之后，"
                f'下一回合再执行 <apps.reminder:ack reminder_id="{r["id"]}"/>。'
                f"用户要求推迟就执行 snooze。用户没回应则都不要调用："
                f"{_fmt_delay(_REINFORCE_DELAYS[0])}后会自动强化提醒，兜底用户没听到的情况。"
            ),
        )
        matrix.session.add_signal(signal)

        # 第一级强化；后续级别由 _fire_reinforce_signal 链式接力。
        # 面板元数据（fired_at/reinforce_*）就地打在快照上——追击链传的是同一个 dict，
        # pending_acks 视图随之更新，面板由此渲染红点与追击强度。
        snapshot = dict(r)
        snapshot["fired_at"] = datetime.now(timezone.utc).isoformat()
        snapshot["reinforce_level"] = 0
        snapshot["reinforce_total"] = _reinforce_count(int(r.get("priority", Priority.NOTICE)))
        pending_acks[r["id"]] = snapshot
        _schedule_reinforce(snapshot, 0)

        # One-shot: remove after firing; recurring: refresh scheduled_at for display
        if not r.get("repeat"):
            reminders[:] = [x for x in reminders if x["id"] != r["id"]]
        else:
            job = scheduler.get_job(r["id"])
            if job and job.next_run_time:
                r["scheduled_at"] = job.next_run_time.isoformat()
        _save()

    def _schedule_reinforce(snapshot: dict, level: int) -> None:
        run_at = datetime.now(timezone.utc) + timedelta(seconds=_REINFORCE_DELAYS[level])
        snapshot["next_reinforce_at"] = run_at.isoformat()
        scheduler.add_job(
            _fire_reinforce_signal,
            trigger=DateTrigger(run_date=run_at),
            args=[snapshot, level],
            id=f"reinforce_{snapshot['id']}",
            replace_existing=True,
            misfire_grace_time=30,
        )

    async def _fire_reinforce_signal(snapshot: dict, level: int = 0) -> None:
        base_priority = int(snapshot.get("priority", Priority.NOTICE))
        total = _reinforce_count(base_priority)
        is_last = level >= total - 1
        if is_last:
            pending_acks.pop(snapshot["id"], None)
            hint = (
                f"定时提醒（强化）：{snapshot['title']}。用户仍未回应，请再次提醒。这是最后一次，无需 ack。"
                f"若你刚对该提醒执行过 snooze 或 ack，说明本信号与操作交错，直接忽略，不要再播报。"
            )
        else:
            hint = (
                f"定时提醒（强化 {level + 1}/{total}）：{snapshot['title']}。用户仍未回应，请再次提醒。"
                f"用户回应后执行 ack、要推迟执行 snooze（见上下文待确认列表），"
                f"否则 {_fmt_delay(_REINFORCE_DELAYS[level + 1])}后继续追击。"
                f"若你刚对该提醒执行过 snooze 或 ack，说明本信号与操作交错，直接忽略，不要再播报。"
            )
        reinf = _build_signal(
            snapshot,
            priority=min(base_priority + level, int(Priority.CRITICAL)),
            stale_timeout=_REINFORCE_STALE_TIMEOUT,
            hint=hint,
        ).model_copy(update={"strength": _REINFORCE_STRENGTH + _REINFORCE_STRENGTH_STEP * level})
        matrix.session.add_signal(reinf)
        if not is_last:
            _schedule_reinforce(snapshot, level + 1)
            snapshot["reinforce_level"] = level + 1
        _notify()

    def _schedule_reminder(r: dict) -> bool:
        try:
            trigger_time = _to_utc(datetime.fromisoformat(r["scheduled_at"]))
            trigger = _make_trigger(trigger_time, r.get("repeat", ""))
        except Exception as e:
            print(f"[reminder] 无法调度提醒 {r.get('id')!r}（{r.get('title')!r}）：{e}", file=sys.stderr)
            return False
        scheduler.add_job(
            _fire_signal,
            trigger=trigger,
            args=[r],
            id=r["id"],
            replace_existing=True,
            misfire_grace_time=60,
        )
        return True

    _load()

    # Register persisted reminders; drop entries the scheduler rejects so list stays truthful
    reminders[:] = [r for r in reminders if _schedule_reminder(r)]
    _save()

    scheduler.start()

    # ── Agenda 面板 HTTP server（极薄：静态页 + SSE + health）──────────────────
    # aiohttp TCPSite 是当前 loop 上的普通 task，与 APScheduler、channel 命令单循环共存：
    # 无 mutation 跨 await，SSE handler 读 reminders/pending_acks 天然一致，无锁。
    panel_conf = YamlConfigStore(matrix.cell_workspace.configs()).get_or_create(ReminderPanelConfig())

    def _stale_recurring_next_runs() -> dict[str, str]:
        """停机期间错过的重复提醒 scheduled_at 停在过去——从活 job 取真实的下次触发时间。"""
        now = datetime.now(timezone.utc)
        result = {}
        for r in reminders:
            if r.get("repeat") and _to_utc(datetime.fromisoformat(r["scheduled_at"])) < now:
                job = scheduler.get_job(r["id"])
                if job and job.next_run_time:
                    result[r["id"]] = job.next_run_time.isoformat()
        return result

    async def _handle_index(request: web.Request) -> web.StreamResponse:
        # 逐请求读文件：改 panel.html 刷新浏览器即生效，无需重启 app
        return web.FileResponse(Path(__file__).parent / "panel.html")

    async def _handle_health(request: web.Request) -> web.Response:
        # CORS 头供 reflex 侧 tickPanel 探活（no-cors fetch 本不需要，但保持 console 干净）
        return web.json_response({"status": "ok"}, headers={"Access-Control-Allow-Origin": "*"})

    async def _handle_events(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*",
        })
        await resp.prepare(request)
        await resp.write(b"retry: 3000\n\n")
        sent = -1
        try:
            while True:
                if sent != panel_version:
                    sent = panel_version
                    snap = build_snapshot(
                        reminders, pending_acks,
                        datetime.now(timezone.utc),
                        _stale_recurring_next_runs(),
                    )
                    await resp.write(format_sse_event("state", snap))
                try:
                    await asyncio.wait_for(panel_changed.wait(), timeout=25)
                except TimeoutError:
                    await resp.write(b": keep-alive\n\n")
        except ConnectionError:
            return resp

    http_app = web.Application()
    http_app.router.add_get("/", _handle_index)
    http_app.router.add_get("/events", _handle_events)
    http_app.router.add_get("/health", _handle_health)
    runner = web.AppRunner(http_app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, panel_conf.host, panel_conf.port)
        await site.start()
        print(f"[reminder] panel at http://{panel_conf.host}:{panel_conf.port}/", file=sys.stderr)
    except OSError as e:
        # bind 失败降级为无面板，不杀信号基础设施；reflex 侧显示「面板离线」卡
        print(f"[reminder] panel bind failed {panel_conf.host}:{panel_conf.port}: {e}", file=sys.stderr)

    channel = new_channel(
        name="reminder",
        description="通用提醒管理（add/list/cancel/ack/snooze）。到期发 ReminderSignal，Ghost 主动提醒用户。",
    )

    @channel.build.command()
    async def add(
        title: str,
        scheduled_at: str = "",
        minutes: float = 0,
        seconds: float = 0,
        content: str = "",
        repeat: str = "",
        priority: int = Priority.NOTICE,
    ) -> str:
        """
        添加提醒。scheduled_at 与 minutes/seconds 二选一。
        :param title: 提醒标题
        :param scheduled_at: 触发时间。ISO 格式（2026-07-07T08:00:00+08:00）或仅时间（"08:00"，已过则推到明天）
        :param minutes: 倒计时分钟数，可带小数（>0 时忽略 scheduled_at；可与 seconds 叠加）
        :param seconds: 倒计时秒数（"十秒后提醒我"→ seconds=10，不要换算成小数分钟）
        :param content: 详细描述（可选）
        :param repeat: 重复规则："" | "daily" | "weekday" | "interval:45m"
        :param priority: 0=INFO 1=NOTICE 2=WARNING 3=ERROR 4=CRITICAL 5=FATAL，默认 1
        """
        if not title:
            return "title 不能为空"
        if not scheduled_at and minutes * 60 + seconds <= 0:
            return "需要提供 scheduled_at，或 minutes/seconds > 0"
        if not (0 <= priority <= 5):
            return f"priority 超出范围（0–5），传入了 {priority}"
        if repeat:
            try:
                _make_trigger(datetime.now(timezone.utc), repeat)
            except ValueError as e:
                return str(e)

        try:
            trigger_time = _parse_scheduled_at(scheduled_at, minutes, seconds)
        except ValueError as e:
            return str(e)

        rid = uuid.uuid4().hex[:8]
        r = {
            "id": rid,
            "title": title,
            "content": content,
            "scheduled_at": trigger_time.isoformat(),
            "repeat": repeat,
            "priority": int(priority),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        reminders.append(r)
        _save()
        _schedule_reminder(r)

        local_dt = trigger_time.astimezone()
        # 短倒计时（<10 分钟）显示到秒，否则保持分钟粒度
        near = (trigger_time - datetime.now(timezone.utc)).total_seconds() < 600
        local_time = local_dt.strftime("%m-%d %H:%M:%S" if near else "%m-%d %H:%M")
        repeat_note = f"，重复：{repeat}" if repeat else ""
        return f"已添加提醒 [{rid}]：{title}，触发时间 {local_time}{repeat_note}"

    @channel.build.command(name="list")
    async def list_reminders() -> str:
        """查看所有待触发提醒，按时间排序。每条含 id、标题、触发时间、重复规则。"""
        if not reminders:
            return "暂无提醒"
        lines = []
        for r in sorted(reminders, key=lambda x: _to_utc(datetime.fromisoformat(x["scheduled_at"]))):
            dt_local = _to_utc(datetime.fromisoformat(r["scheduled_at"])).astimezone()
            time_str = dt_local.strftime("%m-%d %H:%M")
            repeat_str = f" [{r['repeat']}]" if r.get("repeat") else ""
            lines.append(f"[{r['id']}] {r['title']} @ {time_str}{repeat_str}")
        return "\n".join(lines)

    @channel.build.command()
    async def ack(reminder_id: str) -> str:
        """
        确认用户已回应提醒，终止后续强化追击。只在用户明确回应（如"知道了"）后的回合调用；
        不要在刚播报完的同一回合调用，也不要放进延时块（<_ timeout>）预约执行——那等于替用户编造回应。
        :param reminder_id: 提醒 ID（见上下文中的「待确认」列表）
        """
        pending_acks.pop(reminder_id, None)
        _notify()
        try:
            scheduler.remove_job(f"reinforce_{reminder_id}")
            return f"已确认提醒 [{reminder_id}]，强化追击已终止"
        except JobLookupError:
            return f"提醒 [{reminder_id}] 没有待取消的强化信号"

    @channel.build.command()
    async def snooze(reminder_id: str, minutes: float = 0, seconds: float = 0) -> str:
        """
        推迟提醒。用户说"过 N 分钟/N 秒再提醒我"时调用；终止当前强化追击，到点重新提醒。
        :param reminder_id: 提醒 ID（见上下文「待确认」列表或 list）
        :param minutes: 推迟分钟数，可带小数（可与 seconds 叠加；都不传则默认 10 分钟）
        :param seconds: 推迟秒数（"推迟30秒"→ seconds=30，不要换算成分钟）
        """
        if minutes < 0 or seconds < 0:
            return "推迟时长不能为负"
        total_seconds = minutes * 60 + seconds
        if total_seconds == 0:
            total_seconds = 600  # 默认推迟 10 分钟
        snapshot = pending_acks.pop(reminder_id, None)
        try:
            scheduler.remove_job(f"reinforce_{reminder_id}")
        except JobLookupError:
            pass

        target = snapshot or next((x for x in reminders if x["id"] == reminder_id), None)
        if target is None:
            return f"未找到 ID 为 {reminder_id!r} 的提醒"

        run_at = datetime.now(timezone.utc) + timedelta(seconds=total_seconds)
        # 短推迟显示到秒，和 add 的回执粒度一致
        local = run_at.astimezone().strftime("%m-%d %H:%M:%S" if total_seconds < 600 else "%m-%d %H:%M")

        if target.get("repeat"):
            if snapshot is None:
                return "重复提醒只能推迟已播报的这一次；要调整周期请 cancel 后重新 add"
            # 只影响本次触发：独立一次性 job 重走提醒流程，不动原 cron/interval job
            snoozed = dict(snapshot)
            for k in _PANEL_META_KEYS:
                snoozed.pop(k, None)
            snoozed["scheduled_at"] = run_at.isoformat()
            scheduler.add_job(
                _fire_signal,
                trigger=DateTrigger(run_date=run_at),
                args=[snoozed],
                id=f"snooze_{reminder_id}",
                replace_existing=True,
                misfire_grace_time=60,
            )
            _notify()  # pending_acks 已 pop 但本分支不落盘，显式通知面板
            return f"已推迟本次提醒：{target['title']}，{local} 再提醒（重复规则不变）"

        # 一次性提醒：写回 reminders 重挂主 job，落盘后重启也不丢
        entry = next((x for x in reminders if x["id"] == reminder_id), None)
        if entry is None:
            entry = dict(target)
            # 快照可能带追击链打的面板元数据，剥掉再落盘
            for k in _PANEL_META_KEYS:
                entry.pop(k, None)
            reminders.append(entry)
        entry["scheduled_at"] = run_at.isoformat()
        _save()
        _schedule_reminder(entry)
        return f"已推迟提醒：{entry['title']}，{local} 再提醒"

    @channel.build.command()
    async def cancel(reminder_id: str) -> str:
        """
        取消提醒。
        :param reminder_id: 提醒 ID（从 list 获取）
        """
        for i, r in enumerate(reminders):
            if r["id"] == reminder_id:
                removed = reminders.pop(i)
                _save()
                pending_acks.pop(reminder_id, None)
                # Remove from scheduler (main job + any pending reinforce/snooze job)
                for job_id in [reminder_id, f"reinforce_{reminder_id}", f"snooze_{reminder_id}"]:
                    try:
                        scheduler.remove_job(job_id)
                    except JobLookupError:
                        pass
                return f"已取消提醒：{removed['title']}"
        return f"未找到 ID 为 {reminder_id!r} 的提醒"

    @channel.build.context_messages
    async def context_messages() -> list[str]:
        lines = []
        for rid, snap in pending_acks.items():
            lines.append(
                f'【待确认】提醒「{snap["title"]}」已播报。用户回应后立即执行 '
                f'<apps.reminder:ack reminder_id="{rid}"/>；'
                f'用户要求推迟则执行 <apps.reminder:snooze reminder_id="{rid}" minutes="N"/>（按秒推迟用 seconds="N"）；'
                f"用户未回应则都不要调用。只有用户明确的语音/文字回应（如“知道了”“吃了”）才算回应；"
                f"视觉事件、追踪结果、命令回执都不算，不要替用户编造回应。"
            )
        if not reminders:
            lines.append("暂无提醒")
            return lines
        sorted_r = sorted(reminders, key=lambda x: _to_utc(datetime.fromisoformat(x["scheduled_at"])))
        lines.append(f"当前有 {len(reminders)} 条提醒：")
        for r in sorted_r[:5]:
            dt_local = _to_utc(datetime.fromisoformat(r["scheduled_at"])).astimezone()
            time_str = dt_local.strftime("%m-%d %H:%M")
            repeat_str = f" [{r['repeat']}]" if r.get("repeat") else ""
            lines.append(f"  [{r['id']}] {r['title']} @ {time_str}{repeat_str}")
        if len(reminders) > 5:
            lines.append(f"  …还有 {len(reminders) - 5} 条")
        return lines

    try:
        await matrix.provide_channel(channel)
    finally:
        await runner.cleanup()
        scheduler.shutdown(wait=False)


if __name__ == "__main__":
    Matrix.discover().run(main)
