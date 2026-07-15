"""Unit tests for Email App pure functions.

Covers provider presets, message parsing (RFC2047 headers, snippet extraction),
snapshot building, and SSE framing. The channel closures (list/read/send/refresh)
and IMAP polling are verified via integration test (moss apps test utility/email).

Run from this directory: uv run --with pytest pytest test_main.py
"""

from datetime import datetime, timezone
from email.message import EmailMessage
from email.header import Header

import pytest

from main import (
    _INBOX_CAP, build_snapshot, decode_mime_header, extract_text,
    format_sse_event, parse_message, _squash_keep_lines,
)
from providers import PROVIDERS, resolve_hosts


# ── providers ────────────────────────────────────────────────────────────────

class TestProviderPresets:
    @pytest.mark.parametrize("domain,imap,smtp", [
        ("qq.com", "imap.qq.com", "smtp.qq.com"),
        ("163.com", "imap.163.com", "smtp.163.com"),
        ("126.com", "imap.126.com", "smtp.126.com"),
        ("gmail.com", "imap.gmail.com", "smtp.gmail.com"),
        ("feishu.cn", "imap.feishu.cn", "smtp.feishu.cn"),
    ])
    def test_known_domains(self, domain, imap, smtp):
        assert resolve_hosts(f"someone@{domain}") == (imap, smtp)

    def test_domain_case_insensitive(self):
        assert resolve_hosts("Someone@QQ.COM") == ("imap.qq.com", "smtp.qq.com")

    def test_unknown_domain_raises(self):
        with pytest.raises(ValueError, match="未知邮箱域名"):
            resolve_hosts("a@example.org")

    def test_unknown_domain_with_explicit_hosts(self):
        assert resolve_hosts("a@example.org", "imap.x.org", "smtp.x.org") == ("imap.x.org", "smtp.x.org")

    def test_explicit_hosts_override_preset(self):
        assert resolve_hosts("a@qq.com", imap_host="imap.custom.cn") == ("imap.custom.cn", "smtp.qq.com")

    def test_partial_explicit_host_unknown_domain_raises(self):
        with pytest.raises(ValueError):
            resolve_hosts("a@example.org", imap_host="imap.x.org")

    def test_all_presets_have_both_hosts(self):
        for domain, (imap, smtp) in PROVIDERS.items():
            assert imap and smtp, domain


# ── parse_message ────────────────────────────────────────────────────────────

def _make_raw(subject="Hello", sender='Alice <alice@qq.com>', body="Hi there",
              date="Mon, 14 Jul 2026 10:00:00 +0800") -> bytes:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["Date"] = date
    msg.set_content(body)
    return msg.as_bytes()


class TestParseMessage:
    def test_basic_fields(self):
        m = parse_message(_make_raw(), uid=42, account="me@qq.com")
        assert m["id"] == "42@me@qq.com"
        assert m["account"] == "me@qq.com"
        assert m["sender"] == "Alice"
        assert m["sender_addr"] == "alice@qq.com"
        assert m["subject"] == "Hello"
        assert m["snippet"] == "Hi there"

    def test_rfc2047_chinese_subject_and_sender(self):
        subject = str(Header("周报:第 28 周", "utf-8"))
        sender = f'{Header("王小明", "utf-8")} <wang@163.com>'
        m = parse_message(_make_raw(subject=subject, sender=sender), uid=1, account="me@163.com")
        assert m["subject"] == "周报:第 28 周"
        assert m["sender"] == "王小明"

    def test_date_normalized_to_utc_iso(self):
        m = parse_message(_make_raw(date="Mon, 14 Jul 2026 10:00:00 +0800"), uid=1, account="a@qq.com")
        assert datetime.fromisoformat(m["date"]) == datetime(2026, 7, 14, 2, 0, tzinfo=timezone.utc)

    def test_bad_date_falls_back_to_now(self):
        m = parse_message(_make_raw(date="not a date"), uid=1, account="a@qq.com")
        assert datetime.fromisoformat(m["date"]).tzinfo is not None

    def test_unread_from_flags(self):
        raw = _make_raw()
        assert parse_message(raw, uid=1, account="a@qq.com", flags=b"1 (UID 1 FLAGS ())")["unread"]
        assert not parse_message(raw, uid=1, account="a@qq.com", flags=rb"1 (UID 1 FLAGS (\Seen))")["unread"]

    def test_snippet_squashed_and_capped(self):
        body = "line one\n\n\n  line   two  " + "x" * 300
        m = parse_message(_make_raw(body=body), uid=1, account="a@qq.com")
        assert "\n" not in m["snippet"]
        assert "line one line two" in m["snippet"]
        assert len(m["snippet"]) <= 120

    def test_empty_subject_placeholder(self):
        m = parse_message(_make_raw(subject=""), uid=1, account="a@qq.com")
        assert m["subject"] == "(无主题)"


class TestExtractText:
    def test_html_fallback_strips_tags(self):
        msg = EmailMessage()
        msg["Subject"] = "h"
        msg.set_content("<p>Hello <b>world</b> &amp; more</p>", subtype="html")
        assert "Hello" in extract_text(msg)
        assert "<p>" not in extract_text(msg)
        assert "& more" in extract_text(msg)

    def test_multipart_prefers_plain(self):
        msg = EmailMessage()
        msg["Subject"] = "h"
        msg.set_content("plain body")
        msg.add_alternative("<p>html body</p>", subtype="html")
        assert "plain body" in extract_text(msg)

    def test_squash_keep_lines_collapses_blank_runs(self):
        assert _squash_keep_lines("a\n\n\n\nb\t\tc") == "a\n\nb c"


# ── decode_mime_header ───────────────────────────────────────────────────────

class TestDecodeMimeHeader:
    def test_plain_passthrough(self):
        assert decode_mime_header("hello") == "hello"

    def test_empty(self):
        assert decode_mime_header("") == ""

    def test_encoded_word(self):
        assert decode_mime_header("=?utf-8?b?5L2g5aW9?=") == "你好"


# ── build_snapshot ───────────────────────────────────────────────────────────

def _mail(id_, date, **kw):
    return {"id": id_, "account": "a@qq.com", "sender": "s", "sender_addr": "s@x.com",
            "subject": "t", "date": date, "snippet": "", "unread": True, **kw}


class TestBuildSnapshot:
    NOW = datetime(2026, 7, 14, 12, 0, tzinfo=timezone.utc)
    SETUP = {"url": "http://x/setup?token=t", "qr": "data:image/svg+xml;...", "configured": True}

    def test_sorted_desc_by_date(self):
        inbox = [_mail("1@a", "2026-07-14T08:00:00+00:00"), _mail("2@a", "2026-07-14T10:00:00+00:00")]
        snap = build_snapshot(["a@qq.com"], inbox, self.NOW, self.SETUP)
        assert [m["id"] for m in snap["inbox"]] == ["2@a", "1@a"]

    def test_capped_with_total(self):
        inbox = [_mail(f"{i}@a", f"2026-07-14T{i % 24:02d}:00:00+00:00") for i in range(_INBOX_CAP + 10)]
        snap = build_snapshot(["a@qq.com"], inbox, self.NOW, self.SETUP)
        assert len(snap["inbox"]) == _INBOX_CAP
        assert snap["inbox_total"] == _INBOX_CAP + 10

    def test_unconfigured_setup_passthrough(self):
        setup = {"url": "u", "qr": "q", "configured": False}
        snap = build_snapshot([], [], self.NOW, setup)
        assert snap["accounts"] == []
        assert snap["setup"] == setup

    def test_server_time_iso(self):
        snap = build_snapshot([], [], self.NOW, self.SETUP)
        assert datetime.fromisoformat(snap["server_time"]) == self.NOW


# ── format_sse_event ─────────────────────────────────────────────────────────

class TestFormatSseEvent:
    def test_frame_layout(self):
        frame = format_sse_event("state", {"a": 1})
        assert frame == b'event: state\ndata: {"a":1}\n\n'

    def test_single_line_data(self):
        frame = format_sse_event("state", {"s": "多\n行"})
        body = frame.decode()
        assert body.count("\n") == 3  # event 行 + data 行 + 空行终止
