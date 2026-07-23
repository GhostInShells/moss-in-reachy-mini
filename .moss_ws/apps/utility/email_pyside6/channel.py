"""email_native channel."""

import asyncio
from datetime import datetime

from ghoshell_moss.core.blueprint.channel_builder import new_channel
from mail_core.models import EmailAccount
from mail_core.parser import _local_date
from mail_core.imap import fetch_full, fetch_mail, fetch_new as imap_fetch_new
from mail_core.smtp import send_mail


def _fmt_summary(m: dict) -> str:
    try:
        # Same conversion as fetch_mail in mail_core/imap.py
        local = datetime.fromisoformat(m["date"]).astimezone().strftime("%m-%d %H:%M")
    except Exception:
        local = "未知时间"
    dot = "●" if m.get("unread") else " "
    return dot + "[" + m["id"] + "] " + m["sender"] + "《" + m["subject"] + "》 @" + local + "\n   " + m["snippet"]


def build_email_channel(worker, config_store, accounts_conf, inbox_view=None, mail_view=None, window=None):
    channel = new_channel(
        name="email_native",
        description="IMAP/SMTP mailbox (native) — list/read/open/send/refresh/add_account.",
    )

    # Track the last `list` results so `open n=` indexes into filtered view
    _last_list: list[dict] = []

    def _find_account(address):
        if not address:
            return accounts_conf.accounts[0] if accounts_conf.accounts else None
        return worker.get_account(address)

    @channel.build.command(name="list")
    async def list_mail(limit: int = 10, since: str = "", before: str = "") -> str:
        nonlocal _last_list
        if not accounts_conf.accounts:
            return "No accounts configured."
        merged = sorted(worker.inbox, key=lambda m: m.get("date", ""), reverse=True)
        if since:
            merged = [m for m in merged if _local_date(m.get("date", "")) >= since]
        if before:
            merged = [m for m in merged if _local_date(m.get("date", "")) < before]
        shown = merged[:max(1, int(limit))]
        _last_list = shown
        if inbox_view is not None:
            inbox_view.set_inbox(shown)
        if not merged:
            return "Inbox empty."
        return "\n".join(_fmt_summary(m) for m in shown)

    @channel.build.command()
    async def read(id: str) -> str:
        uid_str, _, address = id.partition("@")
        acct = _find_account(address)
        if acct is None or not uid_str.isdigit():
            return "Invalid mail id: " + repr(id)
        try:
            text = await asyncio.to_thread(fetch_full, acct, int(uid_str))
        except Exception as e:
            return "Read failed: " + str(e)
        return text or "Not found: " + repr(id)

    @channel.build.command()
    async def open(id: str = "", n: int = 0, subject: str = "") -> str:
        if subject:
            # Match by keywords (split subject into words, all must match)
            pool = sorted(worker.inbox, key=lambda m: m.get("date", ""), reverse=True)
            keywords = subject.lower().split()
            for m in pool:
                m_subj = m.get("subject", "").lower()
                if all(kw in m_subj for kw in keywords):
                    id = m["id"]
                    break
            if not id:
                return "No mail matching: " + subject
        if n == 0:
            n = 1  # n=0 → default to first
        if n > 0:
            pool = _last_list or sorted(worker.inbox, key=lambda m: m.get("date", ""), reverse=True)
            if n > len(pool):
                return "Showing " + str(len(pool)) + " mails, no #" + str(n)
            id = pool[n - 1]["id"]
        if not id:
            return "Provide id, n, or subject."
        uid_str, _, address = id.partition("@")
        acct = _find_account(address)
        if acct is None or not uid_str.isdigit():
            return "Invalid mail id: " + repr(id)
        try:
            m = await asyncio.to_thread(fetch_mail, acct, int(uid_str))
        except Exception as e:
            return "Open failed: " + str(e)
        if m is None:
            return "Not found: " + repr(id)

        # Update the right panel in the PySide6 window
        if mail_view is not None:
            mail_view.show_full(m)
        if window is not None:
            window.show_mail_panel()

        return "Opened " + id + "\nFrom: " + m["sender"] + "\nSubject: " + m["subject"] + "\n\n" + m["body"]

    @channel.build.command()
    async def compose(to: str, subject: str, chunks__=None) -> str:
        """预览邮件草稿(不发送)。正文可通过 CDATA 传递,也可留空。
        调用后 PySide6 窗口右侧立即切换到 compose 视图。
        :param to: 收件人地址(未知填空串)
        :param subject: 主题(未知填空串)
        """
        body = ""
        if chunks__ is not None:
            async for chunk in chunks__:
                body += chunk
        body = body.strip()
        if window is not None:
            window.show_compose(to=to, subject=subject, body=body)
        current = window.compose_view.values()  # (from, to, subject, body)
        return ("Compose updated. From=" + current[0]
                + " To=" + (current[1] or "(?)")
                + " Subject=" + (current[2] or "(?)"))

    @channel.build.command()
    async def send(to: str, subject: str, chunks__, from_account: str = "") -> str:
        body = ""
        async for chunk in chunks__:
            body += chunk
        body = body.strip()
        if not body:
            return "Body cannot be empty."
        acct = _find_account(from_account)
        if acct is None:
            return "Account not configured."
        try:
            await send_mail(acct, to, subject, body)
        except Exception as e:
            return "Send failed: " + str(e)
        # Clear compose view after sending
        if window is not None:
            window.show_mail_panel()
        return "Sent from " + acct.address + " to " + to + ": " + subject

    @channel.build.command()
    async def reply(id: str = "", n: int = 0, subject: str = "") -> str:
        """回复邮件：自动填好收件人=原发件人，主题=Re:+原标题。
        :param id: 原邮件ID
        :param n: 或指定当前列表第N封
        :param subject: 或按主题匹配
        """
        if n > 0:
            pool = _last_list or sorted(worker.inbox, key=lambda m: m.get("date", ""), reverse=True)
            if n > len(pool):
                return "Only " + str(len(pool)) + " mails"
            id = pool[n - 1]["id"]
        if subject and not id:
            pool = sorted(worker.inbox, key=lambda m: m.get("date", ""), reverse=True)
            for m in pool:
                if subject.lower() in m.get("subject", "").lower():
                    id = m["id"]
                    break
        if not id:
            return "Provide id, n, or subject of mail to reply to."
        uid_str, _, address = id.partition("@")
        acct = _find_account(address)
        if acct is None or not uid_str.isdigit():
            return "Invalid mail id: " + repr(id)
        try:
            m = await asyncio.to_thread(fetch_mail, acct, int(uid_str))
        except Exception as e:
            return "Reply failed: " + str(e)
        if m is None:
            return "Mail not found: " + repr(id)
        reply_to = m.get("sender_addr", "")
        reply_subject = "Re: " + m.get("subject", "").removeprefix("Re: ").removeprefix("RE: ")
        if window is not None:
            window.show_compose(to=reply_to, subject=reply_subject)
        return ("Reply ready. To=" + reply_to
                + " Subject=" + reply_subject
                + "\nOriginal: " + m.get("subject", ""))

    @channel.build.command()
    async def refresh() -> str:
        if not accounts_conf.accounts:
            return "No accounts."
        lines = []
        for acct in accounts_conf.accounts:
            try:
                last = worker._last_uids.get(acct.address, 0)
                # Safety net: also fetch last 3 days to catch UID ordering misses
                safety_last, safety_msgs, _ = await asyncio.to_thread(imap_fetch_new, acct, 0, 3)
                new_last, msgs, init = await asyncio.to_thread(imap_fetch_new, acct, last)
                # Merge into existing inbox (don't replace!)
                existing = {m["id"]: m for m in worker._inbox}
                for m in safety_msgs + msgs:
                    existing[m["id"]] = m
                worker._inbox = sorted(existing.values(), key=lambda m: m.get("date", ""), reverse=True)[:50]
                worker._last_uids[acct.address] = max(last, new_last, safety_last)
                worker._save_state()
                total_new = len([m for m in msgs if int(m["id"].split("@")[0]) > last])
                lines.append(acct.address + ": " + str(total_new) + " new, " + str(len(worker._inbox)) + " total inbox")
            except Exception as e:
                lines.append(acct.address + ": err " + str(e))
        # Refresh UI with full inbox
        if inbox_view is not None:
            inbox_view.set_inbox(worker.inbox)
        nonlocal _last_list
        _last_list = worker.inbox
        # Include top 5 recent mails so Ghost sees what's there even if "0 new"
        summary = "\n".join(lines)
        recent = worker.inbox[:5]
        if recent:
            summary += "\n--- recent ---\n" + "\n".join(
                _fmt_summary(m) for m in recent
            )
        return summary

    @channel.build.command()
    async def home() -> str:
        """回到邮箱首页——显示全量收件箱,清空右侧预览和所有过滤。"""
        nonlocal _last_list
        _last_list = worker.inbox
        if inbox_view is not None:
            inbox_view.set_inbox(worker.inbox)
        if window is not None:
            window.mail_view.clear()
            window.show_mail_panel()
        return "Home: " + str(len(worker.inbox)) + " mails in inbox."

    @channel.build.command()
    async def add_account(address: str, auth_code: str, imap_host: str = "", smtp_host: str = "") -> str:
        from mail_core.providers import resolve_hosts
        try:
            resolve_hosts(address, imap_host, smtp_host)
        except ValueError as e:
            return str(e)
        acct = EmailAccount(address=address, auth_code=auth_code, imap_host=imap_host, smtp_host=smtp_host)
        worker.add_account(acct)
        accounts_conf.accounts = [a for a in accounts_conf.accounts if a.address != acct.address]
        accounts_conf.accounts.append(acct)
        config_store.save(accounts_conf)
        return "Added " + acct.address

    @channel.build.context_messages
    async def context_messages() -> list[str]:
        if not accounts_conf.accounts:
            return ["Email (native): not configured."]
        unread = sum(1 for m in worker.inbox if m.get("unread"))
        addrs = ", ".join(a.address for a in accounts_conf.accounts)
        return [
            "Email (native): " + str(len(accounts_conf.accounts)) + " accounts, "
            + str(len(worker.inbox)) + " cached (" + str(unread) + " unread).",
            "Configured accounts: " + addrs + ". "
            + "The FIRST account (" + accounts_conf.accounts[0].address + ") is the user's OWN email. "
            + "When user says '发给自己', use that address.",
            "【写邮件流程——最高优先级】"
            + "用户说'写邮件'→ 先输出 <apps.utility_email_pyside6:compose to='' subject=''/> ,然后必须在同一轮回复里立即逐项提问：'收件人是谁？''主题？''正文内容？' 三个问题全部问一遍。"
            + "用户每答一项就更新 compose。全部确认后 send。",
            "【回复】用 reply n=N 或 reply subject='...',它会自动取原邮件 sender_addr。"
            + "不要手动 compose to=xxx——会填错收件人。reply 后用户说正文→用 compose 更新 body。确认后 send。",
            "【打开邮件】'打开第N封'→ 直接 open n=N(1-based)。"
            + "'打开某某邮件'→ open subject='关键词'(只传关键词,不要传全标题含《》)。"
            + "命令返回 No mail matching 就是没打开——诚实说'没找到这封'。"
            + "找不到就问用户'能再说一遍主题或告诉我第几封吗？'，不要自己猜一个。"
            + "打开成功后,从命令返回的 result 里读 From/Subject/正文,原样引用,不要自己编邮箱内容。",
            "【确认收到】用户问'收到邮件了吗''有回复吗'→ 调 refresh,仔细看返回的 recent 列表。"
            + "即使 new=0,recent 里也可能有对端刚发的回信。看到了就告诉用户'有回复！'。"
            + "禁止看都不看就说'没有'。",
            "【回到首页】用户说'回到首页''刷新'→ 调 home 命令,清右侧预览、还原全量列表。",
            "【日期过滤】'7月16日的邮件'→ list 必须同时传 since='2026-07-16' before='2026-07-17'。"
            + "两个都要！只传 before 不传 since 会显示该日期之前的所有邮件——错误。"
        ]

    return channel
