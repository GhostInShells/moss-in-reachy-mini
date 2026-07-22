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
        local = datetime.fromisoformat(m["date"]).astimezone().strftime("%m-%d %H:%M")
    except Exception:
        local = m.get("date", "")[:16]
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
            pool = sorted(worker.inbox, key=lambda m: m.get("date", ""), reverse=True)
            for m in pool:
                if subject.lower() in m.get("subject", "").lower():
                    id = m["id"]
                    break
            if not id:
                return "No mail matching subject: " + subject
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
    async def refresh() -> str:
        if not accounts_conf.accounts:
            return "No accounts."
        lines = []
        for acct in accounts_conf.accounts:
            try:
                last = worker._last_uids.get(acct.address, 0)
                new_last, msgs, init = await asyncio.to_thread(imap_fetch_new, acct, last)
                if msgs or new_last != last:
                    worker._inbox = (msgs + worker._inbox)[:50]
                    worker._last_uids[acct.address] = new_last
                    worker._save_state()
                tag = " (init)" if init else ""
                lines.append(acct.address + ": " + str(len(msgs)) + " new" + tag)
            except Exception as e:
                lines.append(acct.address + ": err " + str(e))
        # Refresh UI with full inbox
        if inbox_view is not None:
            inbox_view.set_inbox(worker.inbox)
        nonlocal _last_list
        _last_list = worker.inbox
        return "\n".join(lines)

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
            "【写邮件】用户说'写邮件''帮我写''帮我发''新建邮件' → 第一句话必须是 compose CTML,先切界面再问。"
            + "其他任何情况(查邮件/翻页/筛选/返回)都不要调 compose。"
            + "compose 后逐项确认缺的信息,每补充一项再调一次 compose 增量更新。"
            + "全部确认后调 send(必须真调 CTML,不能只口头说)。",
            "【回复】仅当用户说'回复''回他'时才调 compose。"
            + "to=原邮件sender_addr,subject='Re: '+原标题。确认后真调 send。",
            "【打开邮件】用户说'打开刚才发的''打开看看'→ list 找到目标邮件(按主题匹配),"
            + "再用 open subject='...' 打开(不要用 open n=,n=0是错的)。"
            + "打开后简单总结邮件内容(1-2句),然后问用户'要回复吗?'。"
            + "【确认收到】用户问'收到邮件了吗'→ 必须真调 list/refresh 确认——"
            + "列表里有才算收到,没收到就说没收到,不能口头编造。",
            "【日期过滤】'7月16日的邮件'→ list 必须同时传 since='2026-07-16' before='2026-07-17'。"
            + "两个都要！只传 before 不传 since 会显示该日期之前的所有邮件——错误。"
        ]

    return channel
