"""域名 → IMAP/SMTP 主机预设。

用户目标邮箱(QQ/163/126/Gmail/飞书)全部支持 IMAP+授权码,均 993/465 SSL。
未知域名不猜主机,要求显式填写。
"""

PROVIDERS: dict[str, tuple[str, str]] = {
    "qq.com": ("imap.qq.com", "smtp.qq.com"),
    "163.com": ("imap.163.com", "smtp.163.com"),
    "126.com": ("imap.126.com", "smtp.126.com"),
    "gmail.com": ("imap.gmail.com", "smtp.gmail.com"),
    "feishu.cn": ("imap.feishu.cn", "smtp.feishu.cn"),
}

IMAP_PORT = 993
SMTP_PORT = 465


def resolve_hosts(address: str, imap_host: str = "", smtp_host: str = "") -> tuple[str, str]:
    """按邮箱地址域名解析 IMAP/SMTP 主机;显式传入的覆盖预设。

    :raises ValueError: 未知域名且未显式提供主机。
    """
    domain = address.rpartition("@")[2].lower()
    preset = PROVIDERS.get(domain, ("", ""))
    imap = imap_host or preset[0]
    smtp = smtp_host or preset[1]
    if not imap or not smtp:
        raise ValueError(f"未知邮箱域名 {domain!r},请显式填写 IMAP/SMTP 主机")
    return imap, smtp
