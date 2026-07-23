"""SMTP 发送——异步,依赖 aiosmtplib。"""

import email.utils
from email.message import EmailMessage

from mail_core.models import EmailAccount
from mail_core.providers import SMTP_PORT, resolve_hosts


async def send_mail(acct: EmailAccount, to: str, subject: str, body: str) -> None:
    """发送纯文本邮件。失败抛异常。"""
    import aiosmtplib

    _, smtp_host = resolve_hosts(acct.address, acct.imap_host, acct.smtp_host)
    msg = EmailMessage()
    msg["From"] = acct.address
    msg["To"] = to
    msg["Subject"] = subject
    msg["Date"] = email.utils.formatdate(localtime=True)
    msg.set_content(body)
    await aiosmtplib.send(
        msg, hostname=smtp_host, port=SMTP_PORT, use_tls=True,
        username=acct.address, password=acct.auth_code, timeout=30,
    )
