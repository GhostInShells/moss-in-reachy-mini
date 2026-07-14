"""iframe 可嵌性预检：探测目标站点是否通过响应头拒绝被内嵌。

只信显式的拒嵌头（X-Frame-Options / CSP frame-ancestors）；
网络错误、超时一律放行——让 iframe 自己尝试，预检只负责拦截确定的失败。
"""

import httpx

_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    " (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# 我们的嵌入方是 localhost 开发源，frame-ancestors 只要不含通配就必然匹配不上
_CSP_WILDCARDS = {"*", "http:", "https:"}


def headers_block_reason(headers) -> str | None:
    """纯解析：从响应头判断拒嵌原因。可嵌返回 None。headers 为大小写不敏感映射。"""
    xfo = headers.get("x-frame-options", "").strip().lower()
    if "deny" in xfo or "sameorigin" in xfo:
        return f"X-Frame-Options: {xfo}"
    csp = headers.get("content-security-policy", "")
    for part in csp.split(";"):
        directive = part.strip()
        if directive.lower().startswith("frame-ancestors"):
            sources = {s.lower() for s in directive.split()[1:]}
            if not sources & _CSP_WILDCARDS:
                return f"CSP {directive}"
    return None


async def frame_block_reason(url: str, timeout: float = 3.5) -> str | None:
    """GET 目标 URL（跟随跳转）并判断是否拒嵌。返回原因字符串，可嵌返回 None。"""
    try:
        async with httpx.AsyncClient(
            follow_redirects=True, timeout=timeout, headers={"User-Agent": _UA}
        ) as client:
            resp = await client.get(url)
    except Exception:
        return None
    return headers_block_reason(resp.headers)
