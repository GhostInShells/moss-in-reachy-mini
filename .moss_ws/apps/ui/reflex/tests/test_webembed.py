"""webembed 响应头解析纯离线单测 —— 不碰网络。"""

from viewkit.layouts.home.webembed import headers_block_reason


def test_xfo_deny_blocks():
    assert headers_block_reason({"x-frame-options": "DENY"}) == "X-Frame-Options: deny"


def test_xfo_sameorigin_blocks():
    reason = headers_block_reason({"x-frame-options": "SAMEORIGIN"})
    assert reason == "X-Frame-Options: sameorigin"


def test_csp_frame_ancestors_self_blocks():
    headers = {"content-security-policy": "default-src 'self'; frame-ancestors 'self'"}
    reason = headers_block_reason(headers)
    assert reason is not None and "frame-ancestors" in reason


def test_csp_frame_ancestors_none_blocks():
    headers = {"content-security-policy": "frame-ancestors 'none'"}
    assert headers_block_reason(headers) is not None


def test_csp_wildcard_allows():
    for wildcard in ("*", "https:", "http:"):
        headers = {"content-security-policy": f"frame-ancestors {wildcard}"}
        assert headers_block_reason(headers) is None


def test_csp_without_frame_ancestors_allows():
    headers = {"content-security-policy": "default-src 'self'; script-src 'unsafe-inline'"}
    assert headers_block_reason(headers) is None


def test_no_headers_allows():
    assert headers_block_reason({}) is None
