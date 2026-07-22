"""Email App (PySide6 native) — IMAP/SMTP + QR code setup, Ghost-controlled."""

import asyncio
import socket
import sys
import uuid

import qasync
import segno
from aiohttp import web
from PySide6.QtWidgets import QApplication
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.contracts.configs import ConfigType, YamlConfigStore

from framework.desktop import register_window
from mail_core.models import EmailAccount
from mail_core.providers import resolve_hosts
from mail_core.imap import verify_login
from channel import build_email_channel
from window import EmailWindow
from worker import ImapWorker


def detect_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


_SETUP_PORT = 20882
_SETUP_TOKEN = uuid.uuid4().hex[:16]
_SETUP_QR: str | None = None


def _qr_data_uri() -> str:
    global _SETUP_QR
    if _SETUP_QR is None:
        url = f"http://{detect_lan_ip()}:{_SETUP_PORT}/setup?token={_SETUP_TOKEN}"
        _SETUP_QR = segno.make(url).svg_data_uri(scale=6, dark="#e8eaff", light=None)
    return _SETUP_QR


def _setup_page(message: str = "", ok: bool = False) -> str:
    safe = message.replace("<", "&lt;").replace(">", "&gt;")
    body = f'<p class="msg {"ok" if ok else "err"}">{safe}</p>' if message else ""
    form = "" if ok else f"""
    <form method="post" action="/setup">
      <input type="hidden" name="token" value="{_SETUP_TOKEN}">
      <label>邮箱地址<input name="address" type="email" required placeholder="you@qq.com"></label>
      <label>授权码<input name="auth_code" type="password" required placeholder="IMAP/SMTP 授权码"></label>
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


class EmailAccountsConfig(ConfigType):
    accounts: list[EmailAccount] = []

    @classmethod
    def conf_name(cls) -> str:
        return "email_accounts"


class AccountsState:
    """Mutable state shared between HTTP server and main loop."""

    def __init__(self):
        self.conf: EmailAccountsConfig = EmailAccountsConfig()
        self.config_store: YamlConfigStore | None = None
        self.worker: ImapWorker | None = None
        self.window: EmailWindow | None = None
        self.preloaded_accounts: list[EmailAccount] = []

    def add_account(self, acct: EmailAccount) -> None:
        self.conf.accounts = [a for a in self.conf.accounts if a.address != acct.address]
        self.conf.accounts.append(acct)
        if self.config_store:
            self.config_store.save(self.conf)
        if self.worker:
            self.worker.add_account(acct)
        if self.window:
            self.window.update_accounts([a.address for a in self.conf.accounts])

    def has_accounts(self) -> bool:
        return bool(self.conf.accounts)


async def _start_setup_server(st: AccountsState):
    async def handle_index(request: web.Request) -> web.StreamResponse:
        return web.FileResponse(__file__.replace("main.py", "") or ".", status=404)
    # actually just a redirect to the QR page inline

    async def handle_health(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"},
                                 headers={"Access-Control-Allow-Origin": "*"})

    async def handle_setup_get(request: web.Request) -> web.Response:
        if request.query.get("token") != _SETUP_TOKEN:
            return web.Response(status=403, text="invalid token")
        return web.Response(text=_setup_page(), content_type="text/html")

    async def handle_setup_post(request: web.Request) -> web.Response:
        form = await request.post()
        if form.get("token") != _SETUP_TOKEN:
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
            await asyncio.to_thread(verify_login, acct)
        except Exception as e:
            return web.Response(text=_setup_page(f"验证失败:{e}"), content_type="text/html")
        st.add_account(acct)
        print(f"[email_native] account added via QR: {acct.address}", file=sys.stderr)
        return web.Response(
            text=_setup_page(f"已接入 {acct.address}", ok=True), content_type="text/html",
        )

    http_app = web.Application()
    http_app.router.add_get("/setup", handle_setup_get)
    http_app.router.add_post("/setup", handle_setup_post)
    http_app.router.add_get("/health", handle_health)
    runner = web.AppRunner(http_app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "0.0.0.0", _SETUP_PORT)
        await site.start()
        print(f"[email_native] setup http://0.0.0.0:{_SETUP_PORT}/setup?token={_SETUP_TOKEN}", file=sys.stderr)
    except OSError as e:
        print(f"[email_native] setup bind failed: {e}", file=sys.stderr)

    # Keep runner alive
    while True:
        await asyncio.sleep(3600)


async def main(matrix: Matrix, window: EmailWindow, worker: ImapWorker, st: AccountsState):
    register_window("utility/email_pyside6", window_title="收件箱 — MOSS", matrix=matrix)

    state_path = matrix.cell_workspace.runtime().abspath() / "email_native_state.json"
    st.config_store = YamlConfigStore(matrix.cell_workspace.configs())
    st.conf = st.config_store.get_or_create(EmailAccountsConfig())
    st.worker = worker
    st.window = window

    # Wire Cmd+K input bar → Ghost via Matrix
    from ghoshell_moss.core.blueprint.mindflow import Priority
    window.input_bar.submitted.connect(
        lambda text: matrix.session.add_input_signal(
            text, description="email_native:text_input", priority=Priority.WARNING
        )
    )

    # Sync: save preloaded accounts to Matrix config if not already there
    matrix_accounts = {a.address for a in st.conf.accounts}
    local_accounts = {a.address for a in st.preloaded_accounts}
    if local_accounts - matrix_accounts:
        st.conf.accounts = st.preloaded_accounts
        st.config_store.save(st.conf)

    # Ensure IMAP state path is at workspace runtime (prefer over local)
    worker.set_state_path(state_path)

    # Refresh UI in case accounts changed
    window.update_accounts(
        [a.address for a in st.conf.accounts],
        "" if st.has_accounts() else _qr_data_uri(),
    )

    channel = build_email_channel(worker, st.config_store, st.conf, window.inbox_view, window.mail_view, window)
    await matrix.provide_channel(channel)


async def _run():
    app = QApplication.instance()
    window = EmailWindow()
    worker = ImapWorker()
    st = AccountsState()
    window.show()

    # Wire worker → UI
    worker.poll_result.connect(window.inbox_view.append_new)
    worker.poll_error.connect(lambda e: print(f"[email_native] poll: {e}", file=sys.stderr))
    worker.full_inbox.connect(window.inbox_view.set_inbox)
    worker.full_inbox.connect(lambda _: window.set_last_poll())
    worker.poll_result.connect(lambda _: window.set_last_poll())

    # Inline reply from mail_view: send "Re: " reply
    def on_send_reply(orig_mail: dict, reply_body: str):
        acct = next((a for a in accounts if a.address == orig_mail.get("account", "")), None)
        if not acct and accounts:
            acct = accounts[0]
        if not acct:
            return
        async def _do():
            from mail_core.smtp import send_mail as sm
            try:
                await sm(acct, orig_mail.get("sender_addr", ""),
                         "Re: " + orig_mail.get("subject", ""), reply_body)
                print(f"[email_native] reply sent", flush=True)
            except Exception as e:
                print(f"[email_native] reply failed: {e}", flush=True)
        asyncio.ensure_future(_do())

    window.mail_view.send_reply.connect(on_send_reply)

    # Start setup server (always on, for QR code page)
    asyncio.ensure_future(_start_setup_server(st))

    # Pre-load accounts from local config so IMAP starts immediately,
    # don't wait for Matrix connection.
    import json, yaml
    from pathlib import Path
    runtime_dir = Path(__file__).parent / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    state_path = runtime_dir / "email_native_state.json"
    worker.set_state_path(state_path)
    configs_dir = Path(__file__).parent / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    acct_file = configs_dir / "email_accounts.yml"
    accounts: list[EmailAccount] = []
    if acct_file.exists():
        try:
            raw = yaml.safe_load(acct_file.read_text()) or {}
            for a in raw.get("accounts", []):
                accounts.append(EmailAccount(**a))
        except Exception:
            pass
    worker.set_accounts(accounts)
    st.preloaded_accounts = accounts
    window.update_accounts([a.address for a in accounts],
                           "" if accounts else _qr_data_uri())
    worker.start()

    try:
        matrix = Matrix.discover()
        app.aboutToQuit.connect(lambda: matrix.close())
        await matrix.arun(lambda m: main(m, window, worker, st))
    except Exception as e:
        print(f"[email_native] Matrix: {e}, running standalone", flush=True)
        # Show QR if no accounts (standalone fallback)
        window.update_accounts([], _qr_data_uri())
        try:
            while window.isVisible():
                await asyncio.sleep(0.1)
        except KeyboardInterrupt:
            pass
    finally:
        worker.stop()


if __name__ == "__main__":
    _ = QApplication(sys.argv)
    try:
        qasync.run(_run())
    except KeyboardInterrupt:
        pass
