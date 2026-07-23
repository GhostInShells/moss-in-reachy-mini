"""QThread IMAP polling worker."""

import json
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot
from mail_core.models import EmailAccount
from mail_core.imap import fetch_new, verify_login

_INBOX_CAP = 50
_DEFAULT_SINCE_DAYS = 7


class ImapWorker(QObject):
    poll_result = Signal(list)
    poll_error = Signal(str)
    login_verified = Signal(bool, str)
    full_inbox = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._accounts: list[EmailAccount] = []
        self._last_uids: dict[str, int] = {}
        self._inbox: list[dict] = []
        self._state_path: Path | None = None
        self._thread: QThread | None = None
        self._timer: QTimer | None = None
        self._running = False

    @property
    def inbox(self) -> list[dict]:
        return self._inbox

    def set_state_path(self, path: Path) -> None:
        self._state_path = path
        self._last_uids = self._load_state()

    def _load_state(self) -> dict[str, int]:
        if not self._state_path or not self._state_path.exists():
            return {}
        try:
            return {k: int(v) for k, v in json.loads(self._state_path.read_text()).items()}
        except Exception:
            return {}

    def _save_state(self) -> None:
        if not self._state_path:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps(
            {addr: uid for addr, uid in self._last_uids.items()},
            ensure_ascii=False, indent=2,
        ))

    def set_accounts(self, accounts: list[EmailAccount]) -> None:
        self._accounts = accounts
        for acct in accounts:
            self._last_uids.setdefault(acct.address, 0)

    def add_account(self, acct: EmailAccount) -> None:
        self._accounts = [a for a in self._accounts if a.address != acct.address]
        self._accounts.append(acct)
        self._last_uids.setdefault(acct.address, 0)

    def remove_account(self, address: str) -> bool:
        self._accounts = [a for a in self._accounts if a.address != address]
        self._last_uids.pop(address, None)
        self._save_state()
        return True

    def get_account(self, address: str) -> EmailAccount | None:
        return next((a for a in self._accounts if a.address == address), None)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = QThread()
        self.moveToThread(self._thread)
        self._timer = QTimer()
        self._timer.setInterval(60_000)
        self._timer.timeout.connect(self._do_poll)
        self._thread.started.connect(self._do_poll)
        self._thread.started.connect(self._timer.start)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._timer:
            self._timer.stop()
            self._timer = None
        if self._thread:
            self._thread.quit()
            self._thread.wait(3000)
            self._thread = None

    @Slot()
    def poll_now(self) -> None:
        """Trigger an immediate poll (called from main thread, queued to worker)."""
        self._do_poll()

    @Slot()
    def _do_poll(self) -> None:
        if not self._running or not self._accounts:
            return
        for acct in self._accounts:
            try:
                last = self._last_uids.get(acct.address, 0)
                # Warm restart: have cursor but empty inbox → repopulate recent mail
                if last > 0 and not self._inbox:
                    _, msgs, _ = fetch_new(acct, 0, _DEFAULT_SINCE_DAYS)
                    if msgs:
                        existing = {m["id"]: m for m in self._inbox}
                        for m in msgs:
                            existing[m["id"]] = m
                        self._inbox = sorted(existing.values(), key=lambda m: m.get("date", ""), reverse=True)[:_INBOX_CAP]
                        self.full_inbox.emit(self._inbox)
                since = _DEFAULT_SINCE_DAYS if last <= 0 else 0
                new_last, msgs, initial = fetch_new(acct, last, since)
                if msgs:
                    self._inbox = (msgs + self._inbox)[:_INBOX_CAP]
                    self.poll_result.emit(msgs)
                if initial:
                    self.full_inbox.emit(self._inbox)
                self._last_uids[acct.address] = max(last, new_last)
                self._save_state()
            except Exception as e:
                self.poll_error.emit(f"{acct.address}: {e}")

    @Slot(EmailAccount)
    def verify_account(self, acct: EmailAccount) -> None:
        try:
            verify_login(acct)
            self.login_verified.emit(True, f"OK: {acct.address}")
        except Exception as e:
            self.login_verified.emit(False, str(e))

