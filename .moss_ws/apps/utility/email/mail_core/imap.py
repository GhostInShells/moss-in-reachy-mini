"""同步 IMAP 操作。全部阻塞函数,调用者负责放线程池。"""

import email as email_mod
import imaplib
from datetime import datetime, timedelta

from mail_core.models import EmailAccount
from mail_core.parser import _squash_keep_lines, extract_text, parse_message
from mail_core.providers import IMAP_PORT, resolve_hosts

_INBOX_CAP = 50


def _send_imap_id(conn: imaplib.IMAP4_SSL) -> None:
    """163/126 IMAP 要求先发 ID 命令,其余服务商无害。"""
    try:
        imaplib.Commands.setdefault("ID", ("AUTH", "SELECTED"))
        conn._simple_command("ID", '("name" "moss" "version" "1.0")')
    except Exception:
        pass


def imap_connect(acct: EmailAccount) -> imaplib.IMAP4_SSL:
    """建立 IMAP SSL 连接并登录。调用者负责 finally logout。"""
    imap_host, _ = resolve_hosts(acct.address, acct.imap_host, acct.smtp_host)
    conn = imaplib.IMAP4_SSL(imap_host, IMAP_PORT, timeout=30)
    conn.login(acct.address, acct.auth_code)
    _send_imap_id(conn)
    return conn


def _parse_fetch_reply(fdata) -> tuple[bytes | None, bytes]:
    """FETCH 响应 → (raw_message, flags_blob)。"""
    raw, flags = None, b""
    for item in fdata or []:
        if isinstance(item, tuple) and len(item) >= 2:
            flags = item[0] or b""
            raw = item[1]
            break
    return raw, flags


def fetch_new(acct: EmailAccount, last_uid: int, since_days: int = 0) -> tuple[int, list[dict], bool]:
    """UID 增量拉取。返回 (new_last_uid, [新邮件摘要, 最新在前], is_initial)。"""
    conn = imap_connect(acct)
    try:
        conn.select("INBOX", readonly=True)
        if since_days > 0:
            since_date = (datetime.now() - timedelta(days=since_days)).strftime("%d-%b-%Y")
            _, data = conn.uid("search", None, "(SINCE", since_date, ")")
        else:
            _, data = conn.uid("search", None, "ALL")
        uids = [int(u) for u in (data[0].split() if data and data[0] else [])]
        initial = last_uid <= 0
        if initial:
            targets = sorted(uids)[-_INBOX_CAP:]
        else:
            targets = sorted(u for u in uids if u > last_uid)
        msgs = []
        for uid in targets:
            _, fdata = conn.uid("fetch", str(uid), "(FLAGS BODY.PEEK[])")
            raw, flags = _parse_fetch_reply(fdata)
            if raw is not None:
                msgs.append(parse_message(raw, uid=uid, account=acct.address, flags=flags))
        new_last = max(uids) if uids else last_uid
        return new_last, list(reversed(msgs)), initial
    finally:
        try:
            conn.logout()
        except Exception:
            pass


def fetch_full(acct: EmailAccount, uid: int) -> str:
    """按 UID 拉单封全文(纯文本化)。"""
    conn = imap_connect(acct)
    try:
        conn.select("INBOX", readonly=True)
        _, fdata = conn.uid("fetch", str(uid), "(BODY.PEEK[])")
        raw, _ = _parse_fetch_reply(fdata)
        if raw is None:
            return ""
        msg = email_mod.message_from_bytes(raw)
        header = parse_message(raw, uid=uid, account=acct.address)
        body = _squash_keep_lines(extract_text(msg))
        return (
            f"发件人: {header['sender']} <{header['sender_addr']}>\n"
            f"主题: {header['subject']}\n"
            f"时间: {header['date']}\n\n{body}"
        )
    finally:
        try:
            conn.logout()
        except Exception:
            pass


def fetch_mail(acct: EmailAccount, uid: int) -> dict | None:
    """按 UID 拉单封邮件,返回结构化 dict。"""
    conn = imap_connect(acct)
    try:
        conn.select("INBOX", readonly=True)
        _, fdata = conn.uid("fetch", str(uid), "(BODY.PEEK[])")
        raw, _ = _parse_fetch_reply(fdata)
        if raw is None:
            return None
        msg = email_mod.message_from_bytes(raw)
        header = parse_message(raw, uid=uid, account=acct.address)
        body = _squash_keep_lines(extract_text(msg))
        local_date = datetime.fromisoformat(header["date"]).astimezone().strftime("%Y-%m-%d %H:%M")
        return {
            "sender": header["sender"],
            "sender_addr": header["sender_addr"],
            "subject": header["subject"],
            "date": local_date,
            "body": body,
        }
    finally:
        try:
            conn.logout()
        except Exception:
            pass


def verify_login(acct: EmailAccount) -> None:
    """试连 IMAP 验证凭据,失败抛异常。"""
    conn = imap_connect(acct)
    try:
        conn.select("INBOX", readonly=True)
    finally:
        try:
            conn.logout()
        except Exception:
            pass
