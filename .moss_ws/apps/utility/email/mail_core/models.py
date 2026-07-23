"""邮件数据模型。纯 Pydantic, 零 MOSS 依赖。"""

from pydantic import BaseModel


class EmailAccount(BaseModel):
    """IMAP/SMTP 邮箱账号。auth_code 为授权码(非登录密码)。"""
    address: str = ""
    auth_code: str = ""
    imap_host: str = ""
    smtp_host: str = ""
