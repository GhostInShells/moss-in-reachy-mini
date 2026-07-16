"""Email App — IMAP/SMTP mailbox with self-served inbox panel.

Channel commands: list, read, send, refresh
Polling: per-account IMAP UID-incremental, every 60s in asyncio.to_thread
Persistence: last_uid per account at runtime/email_state.json
Panel: read-only inbox page + SSE at http://0.0.0.0:20882/ (see panel.html)
Setup: QR-encoded LAN config page at /setup?token=... (phone fills address + auth code)
"""
import asyncio
import email
import imaplib
import re
import socket
import sys
import uuid
from datetime import datetime, timezone
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.utils import parseaddr, parsedate_to_datetime
from html import unescape
from pathlib import Path

import aiosmtplib
import orjson
import segno
from aiohttp import web
from ghoshell_moss.contracts.configs import ConfigType, YamlConfigStore
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Priority
from pydantic import BaseModel

from framework.mindflow.email_nucleus import EmailSignal
from providers import IMAP_PORT, SMTP_PORT, resolve_hosts

_POLL_INTERVAL = 60.0
_INBOX_CAP = 50
_SNIPPET_LEN = 120
_SIGNAL_STALE_TIMEOUT = 300.0


class EmailPanelConfig(ConfigType):
    """收件箱面板 HTTP server。绑 0.0.0.0:扫码配置页需 LAN 可达(reminder 只绑 127.0.0.1)。
    端口纪律:20880 resource_server、20881 reminder 已占。"""

    host: str = "0.0.0.0"
    port: int = 20882

    @classmethod
    def conf_name(cls) -> str:
        return "email_panel"


class EmailAccount(BaseModel):
    address: str = ""
    auth_code: str = ""
    imap_host: str = ""  # 留空按域名套 providers 预设
    smtp_host: str = ""


class EmailAccountsConfig(ConfigType):
    """邮箱账号(多账号)。auth_code 为授权码非登录密码;yml 明文存储是家庭局域网场景接受项。"""

    accounts: list[EmailAccount] = []

    @classmethod
    def conf_name(cls) -> str:
        return "email_accounts"


# ── 纯函数(单测覆盖)─────────────────────────────────────────────────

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


def parse_message(raw: bytes, uid: int, account: str, flags: bytes = b"") -> dict:
    """原始 RFC822 → 收件箱摘要 dict。"""
    msg = email.message_from_bytes(raw)
    sender_name, sender_addr = parseaddr(msg.get("From", ""))
    try:
        date = parsedate_to_datetime(msg.get("Date", "")).astimezone(timezone.utc).isoformat()
    except Exception:
        date = datetime.now(timezone.utc).isoformat()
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
        "inbox": merged[:_INBOX_CAP],
        "inbox_total": len(merged),
        "setup": setup,
    }


def format_sse_event(event: str, data: dict) -> bytes:
    """SSE 帧:event + 单行 JSON data + 空行终止。"""
    return f"event: {event}\ndata: {orjson.dumps(data).decode()}\n\n".encode()


def detect_lan_ip() -> str:
    """UDP connect 探测本机 LAN IP(不真发包)。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# ── IMAP 同步操作(全部跑在 asyncio.to_thread 里)──────────────────────

def _send_imap_id(conn: imaplib.IMAP4_SSL) -> None:
    # 163/126 IMAP 要求先发 ID 命令,否则 SELECT 报 "Unsafe Login";其余服务商无害
    try:
        imaplib.Commands.setdefault("ID", ("AUTH", "SELECTED"))
        conn._simple_command("ID", '("name" "moss" "version" "1.0")')
    except Exception:
        pass


def _imap_connect(acct: EmailAccount) -> imaplib.IMAP4_SSL:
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


def _fetch_new(acct: EmailAccount, last_uid: int) -> tuple[int, list[dict], bool]:
    """UID 增量拉取。返回 (新 last_uid, 新邮件摘要列表[新的在前], 是否首拉)。"""
    conn = _imap_connect(acct)
    try:
        conn.select("INBOX", readonly=True)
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


def _fetch_full(acct: EmailAccount, uid: int) -> str:
    """按 UID 拉单封全文(纯文本化)。"""
    conn = _imap_connect(acct)
    try:
        conn.select("INBOX", readonly=True)
        _, fdata = conn.uid("fetch", str(uid), "(BODY.PEEK[])")
        raw, _ = _parse_fetch_reply(fdata)
        if raw is None:
            return ""
        msg = email.message_from_bytes(raw)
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


def _squash_keep_lines(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    out, blank = [], 0
    for ln in lines:
        blank = blank + 1 if not ln else 0
        if blank <= 1:
            out.append(ln)
    return "\n".join(out).strip()


def _verify_login(acct: EmailAccount) -> None:
    """试连 IMAP 验证凭据,失败抛异常(扫码配置页提交时调用)。"""
    conn = _imap_connect(acct)
    try:
        conn.select("INBOX", readonly=True)
    finally:
        try:
            conn.logout()
        except Exception:
            pass


# ── 主入口 ───────────────────────────────────────────────────────────

async def main(matrix: Matrix) -> None:
    state_path = matrix.cell_workspace.runtime().abspath() / "email_state.json"
    config_store = YamlConfigStore(matrix.cell_workspace.configs())
    panel_conf = config_store.get_or_create(EmailPanelConfig())
    accounts_conf = config_store.get_or_create(EmailAccountsConfig())

    # 每账号运行态:address → {"last_uid": int, "inbox": [摘要 dict,新的在前]}
    acct_states: dict[str, dict] = {}
    pollers: dict[str, asyncio.Task] = {}
    setup_token = uuid.uuid4().hex[:16]

    # 面板 SSE 广播:版本计数器 + Event(同 reminder 模式)
    panel_version = 0
    panel_changed = asyncio.Event()

    def _notify() -> None:
        nonlocal panel_version
        panel_version += 1
        panel_changed.set()
        panel_changed.clear()

    def _load_state() -> dict[str, int]:
        if not state_path.exists():
            return {}
        try:
            return {k: int(v) for k, v in orjson.loads(state_path.read_bytes()).items()}
        except Exception:
            return {}

    def _save_state() -> None:
        state_path.write_bytes(orjson.dumps(
            {addr: st["last_uid"] for addr, st in acct_states.items()},
            option=orjson.OPT_INDENT_2,
        ))

    last_uids = _load_state()

    def _merged_inbox() -> list[dict]:
        return [m for st in acct_states.values() for m in st["inbox"]]

    def _fire_signal(m: dict) -> None:
        signal = EmailSignal(
            subject=m["subject"],
            sender=m["sender"],
            account=m["account"],
            mail_id=m["id"],
            received_at=m["date"],
        ).to_signal(
            f"新邮件:{m['sender']} — {m['subject']}\n{m['snippet']}",
            description=f"email:{m['subject']}",
            priority=Priority.INFO,
            stale_timeout=_SIGNAL_STALE_TIMEOUT,
            hint=(
                f"收到新邮件(低优先级):{m['sender']}《{m['subject']}》。"
                "不必打断当前事务,合适时机顺带告知用户即可。"
                f'查看全文用 <apps.email:read id="{m["id"]}"/>,'
                '打开收件箱面板用 <apps.ui_reflex:set_focus t="email"/>。'
            ),
        )
        matrix.session.add_signal(signal)

    async def _poll_account(acct: EmailAccount) -> None:
        st = acct_states[acct.address]
        # 重启暖机：有历史游标但内存 inbox 为空时，拉最近邮件填充缓存
        if st["last_uid"] > 0 and not st["inbox"]:
            try:
                new_last, msgs, _ = await asyncio.to_thread(_fetch_new, acct, 0)
                if msgs:
                    st["inbox"] = msgs
                    st["last_uid"] = new_last
                    _save_state()
                    _notify()
            except Exception as e:
                print(f"[email] warm {acct.address} failed: {e}", file=sys.stderr)
        while True:
            try:
                new_last, msgs, initial = await asyncio.to_thread(_fetch_new, acct, st["last_uid"])
                if msgs or new_last != st["last_uid"]:
                    st["inbox"] = (msgs + st["inbox"])[:_INBOX_CAP]
                    st["last_uid"] = new_last
                    _save_state()
                    _notify()
                    if not initial:
                        for m in msgs:
                            _fire_signal(m)
            except Exception as e:
                print(f"[email] poll {acct.address} failed: {e}", file=sys.stderr)
            await asyncio.sleep(_POLL_INTERVAL)

    def _start_account(acct: EmailAccount) -> None:
        acct_states.setdefault(acct.address, {"last_uid": last_uids.get(acct.address, 0), "inbox": []})
        old = pollers.get(acct.address)
        if old:
            old.cancel()
        pollers[acct.address] = asyncio.get_running_loop().create_task(_poll_account(acct))

    for acct in accounts_conf.accounts:
        _start_account(acct)

    # ── 面板 + 扫码配置 HTTP server ──────────────────────────────────
    setup_url = f"http://{detect_lan_ip()}:{panel_conf.port}/setup?token={setup_token}"
    setup_qr = segno.make(setup_url).svg_data_uri(scale=6, dark="#e8eaff", light=None)

    def _setup_info() -> dict:
        return {
            "url": setup_url,
            "qr": setup_qr,
            "configured": bool(accounts_conf.accounts),
        }

    def _snapshot() -> dict:
        return build_snapshot(
            [a.address for a in accounts_conf.accounts],
            _merged_inbox(),
            datetime.now(timezone.utc),
            _setup_info(),
        )

    async def _handle_index(request: web.Request) -> web.StreamResponse:
        # 逐请求读文件:改 panel.html 刷新浏览器即生效,无需重启 app
        return web.FileResponse(Path(__file__).parent / "panel.html")

    async def _handle_health(request: web.Request) -> web.Response:
        # CORS 头供 reflex 侧 tickPanel 探活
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
                    await resp.write(format_sse_event("state", _snapshot()))
                try:
                    await asyncio.wait_for(panel_changed.wait(), timeout=25)
                except TimeoutError:
                    await resp.write(b": keep-alive\n\n")
        except ConnectionError:
            return resp

    def _setup_page(message: str = "", ok: bool = False) -> str:
        safe = message.replace("<", "&lt;").replace(">", "&gt;")
        body = f'<p class="msg {"ok" if ok else "err"}">{safe}</p>' if message else ""
        form = "" if ok else f"""
        <form method="post" action="/setup">
          <input type="hidden" name="token" value="{setup_token}">
          <label>邮箱地址<input name="address" type="email" required placeholder="you@qq.com"></label>
          <label>授权码<input name="auth_code" type="password" required placeholder="IMAP/SMTP 授权码,非登录密码"></label>
          <details><summary>高级(未知域名才需要)</summary>
            <label>IMAP 主机<input name="imap_host" placeholder="imap.example.com"></label>
            <label>SMTP 主机<input name="smtp_host" placeholder="smtp.example.com"></label>
          </details>
          <button type="submit">验证并接入</button>
        </form>"""
        return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>接入邮箱 · MOSS</title><style>
body{{margin:0;padding:32px 20px;background:#0b0d20;color:#e8eaff;
font:16px/1.6 -apple-system,"PingFang SC",sans-serif}}
main{{max-width:420px;margin:0 auto}}h1{{font-size:20px;font-weight:600}}
p.tip{{color:#aab2e1;font-size:13px}}
label{{display:block;margin:14px 0;font-size:14px;color:#c8cff8}}
input{{display:block;width:100%;box-sizing:border-box;margin-top:6px;padding:12px;
border:1px solid rgba(200,207,248,.25);border-radius:10px;background:rgba(255,255,255,.06);
color:#e8eaff;font-size:16px}}
details{{margin:14px 0;color:#aab2e1;font-size:14px}}
button{{width:100%;margin-top:18px;padding:14px;border:0;border-radius:10px;
background:#5865f2;color:#fff;font-size:16px}}
.msg{{padding:12px;border-radius:10px;font-size:14px}}
.msg.err{{background:rgba(255,90,90,.15);color:#ffb3b3}}
.msg.ok{{background:rgba(90,220,150,.15);color:#a8f0c8}}
</style></head><body><main><h1>接入邮箱</h1>
<p class="tip">填写邮箱地址与授权码(在邮箱设置里开启 IMAP/SMTP 服务获取)。验证通过即接入。</p>
{body}{form}</main></body></html>"""

    async def _handle_setup_get(request: web.Request) -> web.Response:
        if request.query.get("token") != setup_token:
            return web.Response(status=403, text="invalid token")
        return web.Response(text=_setup_page(), content_type="text/html")

    async def _handle_setup_post(request: web.Request) -> web.Response:
        form = await request.post()
        if form.get("token") != setup_token:
            return web.Response(status=403, text="invalid token")
        acct = EmailAccount(
            address=str(form.get("address", "")).strip(),
            auth_code=str(form.get("auth_code", "")).strip(),
            imap_host=str(form.get("imap_host", "")).strip(),
            smtp_host=str(form.get("smtp_host", "")).strip(),
        )
        if not acct.address or not acct.auth_code:
            return web.Response(text=_setup_page("邮箱地址与授权码不能为空"), content_type="text/html")
        try:
            resolve_hosts(acct.address, acct.imap_host, acct.smtp_host)
            await asyncio.to_thread(_verify_login, acct)
        except Exception as e:
            return web.Response(text=_setup_page(f"验证失败:{e}"), content_type="text/html")
        accounts_conf.accounts = [a for a in accounts_conf.accounts if a.address != acct.address]
        accounts_conf.accounts.append(acct)
        config_store.save(accounts_conf)
        _start_account(acct)
        _notify()
        print(f"[email] account added via setup page: {acct.address}", file=sys.stderr)
        return web.Response(
            text=_setup_page(f"已接入 {acct.address},收件箱面板马上更新。", ok=True),
            content_type="text/html",
        )

    http_app = web.Application()
    http_app.router.add_get("/", _handle_index)
    http_app.router.add_get("/events", _handle_events)
    http_app.router.add_get("/health", _handle_health)
    http_app.router.add_get("/setup", _handle_setup_get)
    http_app.router.add_post("/setup", _handle_setup_post)
    runner = web.AppRunner(http_app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, panel_conf.host, panel_conf.port)
        await site.start()
        print(f"[email] panel at http://{panel_conf.host}:{panel_conf.port}/ setup={setup_url}", file=sys.stderr)
    except OSError as e:
        # bind 失败降级为无面板,不杀 channel;reflex 侧显示「面板离线」卡
        print(f"[email] panel bind failed {panel_conf.host}:{panel_conf.port}: {e}", file=sys.stderr)

    # ── Channel(AI 权威源:查邮件走命令,不读屏)────────────────────
    channel = new_channel(
        name="email",
        description="IMAP/SMTP 邮箱(list/read/send/refresh)。收件箱面板由本 app 自带,新邮件发低优 Signal。",
    )

    def _find_account(address: str) -> EmailAccount | None:
        if not address:
            return accounts_conf.accounts[0] if accounts_conf.accounts else None
        return next((a for a in accounts_conf.accounts if a.address == address), None)

    def _fmt_summary(m: dict) -> str:
        local = datetime.fromisoformat(m["date"]).astimezone().strftime("%m-%d %H:%M")
        dot = "●" if m.get("unread") else " "
        return f"{dot}[{m['id']}] {m['sender']}《{m['subject']}》 @ {local}\n   {m['snippet']}"

    @channel.build.command(name="list")
    async def list_mail(limit: int = 10) -> str:
        """
        查看收件箱(跨账号合并,按时间倒序)。每条含 id、发件人、主题、时间、摘要;● 为未读。
        :param limit: 返回条数上限,默认 10
        """
        if not accounts_conf.accounts:
            return '邮箱未配置。让用户扫面板上的二维码接入(打开面板:<apps.ui_reflex:set_focus t="email"/>)'
        merged = sorted(_merged_inbox(), key=lambda m: m.get("date", ""), reverse=True)
        if not merged:
            return "收件箱为空(或还在首次拉取中)"
        return "\n".join(_fmt_summary(m) for m in merged[:max(1, limit)])

    @channel.build.command()
    async def read(id: str) -> str:
        """
        读单封邮件全文(纯文本化)。
        :param id: 邮件 ID(从 list 获取,形如 "123@you@qq.com")
        """
        uid_str, _, address = id.partition("@")
        acct = _find_account(address)
        if acct is None or not uid_str.isdigit():
            return f"无效的邮件 ID:{id!r}(从 list 获取)"
        try:
            text = await asyncio.to_thread(_fetch_full, acct, int(uid_str))
        except Exception as e:
            return f"读取失败:{e}"
        return text or f"未找到邮件 {id!r}"

    @channel.build.command()
    async def send(to: str, subject: str, body: str, from_account: str = "") -> str:
        """
        发送邮件(纯文本)。发送前先向用户口头确认收件人与内容要点。
        :param to: 收件人地址
        :param subject: 主题
        :param body: 正文
        :param from_account: 发件账号地址,默认第一个已配置账号
        """
        acct = _find_account(from_account)
        if acct is None:
            return "邮箱未配置或发件账号不存在"
        try:
            _, smtp_host = resolve_hosts(acct.address, acct.imap_host, acct.smtp_host)
        except ValueError as e:
            return str(e)
        msg = EmailMessage()
        msg["From"] = acct.address
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        try:
            await aiosmtplib.send(
                msg, hostname=smtp_host, port=SMTP_PORT, use_tls=True,
                username=acct.address, password=acct.auth_code, timeout=30,
            )
        except Exception as e:
            return f"发送失败:{e}"
        return f"已从 {acct.address} 发送给 {to}:《{subject}》"

    @channel.build.command()
    async def refresh() -> str:
        """立即触发一轮收件拉取(平时每 60s 自动轮询,不需要频繁调用)。"""
        if not accounts_conf.accounts:
            return "邮箱未配置"
        results = []
        for acct in accounts_conf.accounts:
            st = acct_states[acct.address]
            try:
                new_last, msgs, initial = await asyncio.to_thread(_fetch_new, acct, st["last_uid"])
                if msgs or new_last != st["last_uid"]:
                    st["inbox"] = (msgs + st["inbox"])[:_INBOX_CAP]
                    st["last_uid"] = new_last
                    _save_state()
                    _notify()
                results.append(f"{acct.address}: 首次拉取 {len(msgs)} 封" if initial
                               else f"{acct.address}: {len(msgs)} 封新邮件")
            except Exception as e:
                results.append(f"{acct.address}: 拉取失败 {e}")
        return "\n".join(results)

    @channel.build.context_messages
    async def context_messages() -> list[str]:
        if not accounts_conf.accounts:
            return [
                "邮箱未配置。面板显示扫码配置页:让用户打开邮件面板"
                '(<apps.ui_reflex:set_focus t="email"/>)手机扫码接入。'
            ]
        merged = _merged_inbox()
        unread = sum(1 for m in merged if m.get("unread"))
        return [
            f"邮箱已接入 {len(accounts_conf.accounts)} 个账号,"
            f"收件箱缓存 {len(merged)} 封(未读 {unread})。查邮件用 list/read,发送用 send。"
        ]

    try:
        await matrix.provide_channel(channel)
    finally:
        for task in pollers.values():
            task.cancel()
        await runner.cleanup()


if __name__ == "__main__":
    Matrix.discover().run(main)
