"""纯函数——MIME 解析、HTML 剥离、文本归一化。"""

import email as email_mod
import re
from datetime import datetime, timezone
from email.header import decode_header, make_header
from email.utils import parseaddr, parsedate_to_datetime
from html import unescape

_SNIPPET_LEN = 120


def decode_mime_header(value: str) -> str:
    """RFC2047 头解码(中文主题/发件人名)。"""
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def _decode_part(part) -> str:
    payload = part.get_payload(decode=True)
    if payload is None:
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def extract_text(msg) -> str:
    """取正文纯文本:text/plain 优先,fallback 剥标签的 text/html。"""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.get("Content-Disposition"):
                return _decode_part(part)
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                return _strip_html(_decode_part(part))
        return ""
    if msg.get_content_type() == "text/html":
        return _strip_html(_decode_part(msg))
    return _decode_part(msg)


def _strip_html(html: str) -> str:
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"<[^>]+>", " ", text)
    return unescape(text)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _squash_keep_lines(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    out, blank = [], 0
    for ln in lines:
        blank = blank + 1 if not ln else 0
        if blank <= 1:
            out.append(ln)
    return "\n".join(out).strip()


def _local_date(iso_str: str) -> str:
    """ISO UTC datetime → 本地日期 YYYY-MM-DD,用于按天过滤。"""
    try:
        dt = datetime.fromisoformat(iso_str).astimezone()
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return iso_str[:10]


def parse_message(raw: bytes, uid: int, account: str, flags: bytes = b"") -> dict:
    """原始 RFC822 → 收件箱摘要 dict。"""
    msg = email_mod.message_from_bytes(raw)
    sender_name, sender_addr = parseaddr(msg.get("From", ""))
    raw_date = msg.get("Date", "")
    try:
        date = parsedate_to_datetime(raw_date).astimezone(timezone.utc).isoformat()
    except Exception:
        try:
            date = datetime.fromisoformat(raw_date).astimezone(timezone.utc).isoformat()
        except Exception:
            date = "0000-01-01T00:00:00+00:00"  # unparseable → sort to bottom, show "未知时间"
    return {
        "id": f"{uid}@{account}",
        "account": account,
        "sender": decode_mime_header(sender_name) or sender_addr,
        "sender_addr": sender_addr,
        "subject": decode_mime_header(msg.get("Subject", "")) or "(无主题)",
        "date": date,
        "snippet": _squash(extract_text(msg))[:_SNIPPET_LEN],
        "unread": b"\\Seen" not in flags,
    }


def build_snapshot(addresses: list[str], inbox: list[dict], now: datetime, setup: dict) -> dict:
    """面板全量状态快照(纯函数)。inbox 跨账号合并、按时间倒序、截断。"""
    merged = sorted(inbox, key=lambda m: m.get("date", ""), reverse=True)
    return {
        "server_time": now.isoformat(),
        "accounts": addresses,
        "inbox": merged[:50],
        "inbox_total": len(merged),
        "setup": setup,
    }
