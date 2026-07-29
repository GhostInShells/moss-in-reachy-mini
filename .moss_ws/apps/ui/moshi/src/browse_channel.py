"""browse — 网页窗遥控器子 channel。

HomeLayout 玻璃窗里的 rx.el.iframe 本来就是 MOSHI QWebEnginePage 的子 frame。
本模块用 Qt 6.8+ 的 QWebEngineFrame API（mainFrame().children() +
frame.runJavaScript()）从浏览器特权层向 iframe 内部注入 JS——同源策略只约束
页面 JS，不约束浏览器本体，跨域页面照样可读可点。

显示层（Reflex）零改动：本 channel 只是幕后遥控器，不是新的显示面。

感知-行动闭环：web_read 抽编号可交互元素列表（元素打 data-moss-n 标记），
web_click / web_type 按编号操作，web_scroll 翻页。

依赖 MOSHI 的 qasync 单事件循环：runJavaScript 的 Qt 回调与 channel async
命令在同一个 loop，用 create_future + set_result 桥接即可，无跨线程问题。
"""

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

from ghoshell_moss.core.blueprint.channel_builder import Channel, Observe, new_channel

if TYPE_CHECKING:
    from .window import MoshiWindow

_log = logging.getLogger("moshi.browse")

_JS_TIMEOUT_S = 5.0

# ── 注入 JS 片段 ──────────────────────────────────────────────────────────
#
# web_read：抽可交互元素，打 data-moss-n 标记（read 之后 click/type 按标记定位，
# 页面不刷新则编号稳定），返回 JSON {title, summary, elements:[[n, tag, text]]}。
_JS_READ = """
(function () {
  var sel = 'a, button, input, textarea, select, [role="button"]';
  var els = Array.from(document.querySelectorAll(sel));
  var out = [];
  var n = 0;
  els.forEach(function (el) {
    var r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return;  // 不可见元素跳过
    var text = (el.innerText || el.value || el.placeholder ||
                el.getAttribute('aria-label') || '').trim()
               .replace(/\\s+/g, ' ').slice(0, 60);
    var tag = el.tagName.toLowerCase();
    if (tag === 'input') tag += '[' + (el.type || 'text') + ']';
    if (!text && tag.indexOf('input') !== 0 && tag !== 'textarea' && tag !== 'select') return;
    el.setAttribute('data-moss-n', String(n));
    out.push([n, tag, text]);
    n += 1;
  });
  var summary = (document.body ? document.body.innerText : '')
                .replace(/\\s+/g, ' ').slice(0, 400);
  return JSON.stringify({title: document.title, summary: summary, elements: out});
})()
"""

# web_click：按 data-moss-n 标记点击。
_JS_CLICK = """
(function () {
  var el = document.querySelector('[data-moss-n="%(n)d"]');
  if (!el) return 'ERR: no element numbered %(n)d — run web_read again';
  el.scrollIntoView({block: 'center'});
  el.click();
  return 'clicked: ' + el.tagName.toLowerCase() + ' ' +
         (el.innerText || el.value || '').trim().slice(0, 40);
})()
"""

# web_type：native setter + input 事件（兼容 React/Vue 受控输入），
# submit 时补发 Enter 键序列。
_JS_TYPE = """
(function () {
  var el = document.querySelector('[data-moss-n="%(n)d"]');
  if (!el) return 'ERR: no element numbered %(n)d — run web_read again';
  el.focus();
  var proto = el.tagName === 'TEXTAREA'
    ? window.HTMLTextAreaElement.prototype
    : window.HTMLInputElement.prototype;
  var setter = Object.getOwnPropertyDescriptor(proto, 'value');
  if (setter && setter.set) { setter.set.call(el, %(text)s); }
  else { el.value = %(text)s; }
  el.dispatchEvent(new Event('input', {bubbles: true}));
  el.dispatchEvent(new Event('change', {bubbles: true}));
  if (%(submit)s) {
    ['keydown', 'keypress', 'keyup'].forEach(function (kind) {
      el.dispatchEvent(new KeyboardEvent(kind, {
        key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true,
      }));
    });
    if (el.form) { el.form.requestSubmit ? el.form.requestSubmit() : el.form.submit(); }
  }
  return 'typed into ' + el.tagName.toLowerCase() + (%(submit)s ? ' (submitted)' : '');
})()
"""

_JS_SCROLL = """
(function () {
  window.scrollBy(0, %(dy)d);
  return 'scrolled to y=' + Math.round(window.scrollY) +
         ' / ' + Math.round(document.body.scrollHeight);
})()
"""


# ── frame 定位与 JS 桥接 ──────────────────────────────────────────────────

def _find_frame(page: Any, url_substr: str) -> tuple[Any, list[str]]:
    """按 URL 子串匹配子 frame。返回 (frame|None, 所有子 frame 的 URL 列表)。

    页面内跳转后 frame.url 会漂（搜索结果页 URL ≠ 初始 URL），匹配不到时
    调用方把 URL 列表回给 AI，由它换关键字重试。
    """
    kids = page.mainFrame().children()
    urls = [f.url().toString() for f in kids]
    for frame, url in zip(kids, urls):
        if url_substr and url_substr in url:
            return frame, urls
    return None, urls


async def _run_js(frame: Any, code: str, timeout: float = _JS_TIMEOUT_S) -> Any:
    """frame.runJavaScript 的 Qt 回调 → asyncio future 桥接（qasync 同 loop）。"""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future = loop.create_future()

    def _cb(result: Any) -> None:
        if not fut.done():
            fut.set_result(result)

    frame.runJavaScript(code, _cb)
    return await asyncio.wait_for(fut, timeout)


def _no_frame_observe(url: str, urls: list[str]) -> Observe:
    listing = "\n".join(f"  - {u}" for u in urls) or "  （当前没有打开任何网页窗）"
    return Observe.new(
        f"没有 URL 包含 '{url}' 的网页窗。当前网页窗:\n{listing}\n"
        f"换一个子串重试，或先用 <apps.ui_reflex:append_web_urls>...</apps.ui_reflex:append_web_urls> 打开网页。"
    )


# ── channel 构建 ──────────────────────────────────────────────────────────

def build_browse_channel(window: "MoshiWindow") -> Channel:
    """构建 browse 子 channel。window 提供 QWebEnginePage（frame 树的根）。"""

    channel = new_channel(
        name="browse",
        description=(
            "网页窗遥控器：读取/点击/输入/滚动玻璃窗里正在展示的网页。"
            "先 web_read 看页面上有什么（编号元素列表），再按编号操作。"
            "url 参数是网页窗地址的子串（如 'baidu'），用于指定操作哪个网页窗。"
        ),
    )

    def _page() -> Any:
        return window.webview.page()

    @channel.build.command()
    async def web_read(url: str) -> Observe:
        """读取网页窗内容：页面标题、正文摘要、编号的可交互元素列表。

        操作网页前必须先调用本命令，后续 web_click / web_type 按返回的编号定位。
        页面跳转后编号会失效，需要重新 web_read。
        示例: <apps.ui_moshi.browse:web_read url="baidu"/>
        """
        frame, urls = _find_frame(_page(), url)
        if frame is None:
            return _no_frame_observe(url, urls)
        raw = await _run_js(frame, _JS_READ)
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return Observe.new(f"页面读取失败（返回异常: {raw!r}），稍后重试。")
        lines = [f"[{n}] {tag} {text}".rstrip() for n, tag, text in data["elements"]]
        elements = "\n".join(lines) or "（没有可交互元素）"
        return Observe.new(
            f"标题: {data['title']}\n"
            f"摘要: {data['summary']}\n"
            f"可交互元素（用编号操作）:\n{elements}"
        )

    @channel.build.command()
    async def web_click(url: str, n: int) -> Observe:
        """点击网页窗里编号为 n 的元素（编号来自 web_read）。

        示例: <apps.ui_moshi.browse:web_click url="baidu" n="3"/>
        """
        frame, urls = _find_frame(_page(), url)
        if frame is None:
            return _no_frame_observe(url, urls)
        result = await _run_js(frame, _JS_CLICK % {"n": n})
        return Observe.new(str(result))

    @channel.build.command()
    async def web_type(url: str, n: int, text: str, submit: bool = False) -> Observe:
        """向网页窗里编号为 n 的输入框填入文本（编号来自 web_read）。

        submit=True 时填完模拟回车提交（搜索框常用）。
        示例: <apps.ui_moshi.browse:web_type url="baidu" n="0" text="天气" submit="true"/>
        """
        frame, urls = _find_frame(_page(), url)
        if frame is None:
            return _no_frame_observe(url, urls)
        code = _JS_TYPE % {
            "n": n,
            "text": json.dumps(text),
            "submit": "true" if submit else "false",
        }
        result = await _run_js(frame, code)
        return Observe.new(str(result))

    @channel.build.command()
    async def web_scroll(url: str, dy: int = 600) -> Observe:
        """滚动网页窗页面。dy 为像素，正数向下、负数向上。

        示例: <apps.ui_moshi.browse:web_scroll url="baidu" dy="600"/>
        """
        frame, urls = _find_frame(_page(), url)
        if frame is None:
            return _no_frame_observe(url, urls)
        result = await _run_js(frame, _JS_SCROLL % {"dy": dy})
        return Observe.new(str(result))

    return channel
