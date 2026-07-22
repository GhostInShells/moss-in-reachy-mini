"""mail_core — 邮件后端共享库。新旧 email app 共用。"""

from mail_core.models import EmailAccount
from mail_core.providers import IMAP_PORT, SMTP_PORT, PROVIDERS, resolve_hosts
from mail_core.parser import (
    _local_date,
    _squash,
    _squash_keep_lines,
    build_snapshot,
    decode_mime_header,
    extract_text,
    parse_message,
)
from mail_core.imap import fetch_full, fetch_mail, fetch_new, imap_connect, verify_login
from mail_core.smtp import send_mail

__all__ = [
    "EmailAccount",
    "PROVIDERS", "IMAP_PORT", "SMTP_PORT", "resolve_hosts",
    "decode_mime_header", "extract_text", "parse_message",
    "build_snapshot", "_local_date", "_squash", "_squash_keep_lines",
    "imap_connect", "fetch_new", "fetch_full", "fetch_mail", "verify_login",
    "send_mail",
]
