"""browse 子 channel 测试。

纯逻辑 + CTML 调通：Qt 对象全部用鸭子类型 fake（FakeFrame.runJavaScript
同步回调），不依赖 Qt 运行时，离线快跑。

跨域 iframe 枚举/注入的真实性由 2026-07-14 的 offscreen spike 验证过
（example.com 跨域 frame 可枚举、runJavaScript 可取回结果），不在单测重复。
"""

import json

import pytest
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.channel_builder import test_channel as run_channel

from src.browse_channel import _find_frame, build_browse_channel


# ── fakes（鸭子类型，替代 Qt 对象）──────────────────────────────────────────

class FakeUrl:
    def __init__(self, url: str):
        self._url = url

    def toString(self) -> str:  # noqa: N802 (Qt style)
        return self._url


class FakeFrame:
    """runJavaScript 同步回调，按脚本内容返回 canned 结果。"""

    def __init__(self, url: str, js_result=None):
        self._url = url
        self._js_result = js_result
        self.executed: list[str] = []

    def url(self) -> FakeUrl:
        return FakeUrl(self._url)

    def runJavaScript(self, code: str, callback) -> None:  # noqa: N802
        self.executed.append(code)
        callback(self._js_result)


class FakeMainFrame:
    def __init__(self, children: list[FakeFrame]):
        self._children = children

    def children(self) -> list[FakeFrame]:
        return self._children


class FakePage:
    def __init__(self, frames: list[FakeFrame]):
        self._main = FakeMainFrame(frames)

    def mainFrame(self) -> FakeMainFrame:  # noqa: N802
        return self._main


class FakeWebview:
    def __init__(self, page: FakePage):
        self._page = page

    def page(self) -> FakePage:
        return self._page


class FakeWindow:
    def __init__(self, frames: list[FakeFrame]):
        self.webview = FakeWebview(FakePage(frames))


READ_RESULT = json.dumps({
    "title": "百度一下",
    "summary": "百度首页摘要",
    "elements": [[0, "input[text]", "搜索框"], [1, "button", "百度一下"]],
})


# ── _find_frame 纯逻辑 ──────────────────────────────────────────────────────

def test_find_frame_matches_substring():
    frames = [FakeFrame("https://www.baidu.com/"), FakeFrame("https://www.bilibili.com/")]
    page = FakePage(frames)
    frame, urls = _find_frame(page, "baidu")
    assert frame is frames[0]
    assert urls == ["https://www.baidu.com/", "https://www.bilibili.com/"]


def test_find_frame_no_match_returns_urls():
    page = FakePage([FakeFrame("https://example.com/")])
    frame, urls = _find_frame(page, "baidu")
    assert frame is None
    assert urls == ["https://example.com/"]


def test_find_frame_empty_substr_never_matches():
    page = FakePage([FakeFrame("https://example.com/")])
    frame, _ = _find_frame(page, "")
    assert frame is None


def test_find_frame_first_match_wins():
    frames = [FakeFrame("https://a.baidu.com/"), FakeFrame("https://b.baidu.com/")]
    frame, _ = _find_frame(FakePage(frames), "baidu")
    assert frame is frames[0]


# ── CTML 调通（channel 注册 + 命令执行）────────────────────────────────────

@pytest.mark.asyncio
async def test_web_read_via_ctml():
    window = FakeWindow([FakeFrame("https://www.baidu.com/", READ_RESULT)])
    chan = build_browse_channel(window)
    tasks = await run_channel(chan, ctml='<browse:web_read url="baidu"/>')
    result = await tasks[0]
    text = str(result)
    assert "百度一下" in text
    assert "[0] input[text] 搜索框" in text
    assert "[1] button 百度一下" in text


@pytest.mark.asyncio
async def test_web_read_no_frame_lists_urls():
    window = FakeWindow([FakeFrame("https://www.bilibili.com/", READ_RESULT)])
    chan = build_browse_channel(window)
    tasks = await run_channel(chan, ctml='<browse:web_read url="baidu"/>')
    text = str(await tasks[0])
    assert "bilibili.com" in text  # 漏配时附当前 frame URL 列表


@pytest.mark.asyncio
async def test_web_click_via_ctml():
    frame = FakeFrame("https://www.baidu.com/", "clicked: button 百度一下")
    window = FakeWindow([frame])
    chan = build_browse_channel(window)
    tasks = await run_channel(chan, ctml='<browse:web_click url="baidu" n="1"/>')
    assert "clicked" in str(await tasks[0])
    assert 'data-moss-n="1"' in frame.executed[-1]


@pytest.mark.asyncio
async def test_web_type_submit_via_ctml():
    frame = FakeFrame("https://www.baidu.com/", "typed into input (submitted)")
    window = FakeWindow([frame])
    chan = build_browse_channel(window)
    tasks = await run_channel(
        chan, ctml='<browse:web_type url="baidu" n="0" text="天气" submit="true"/>'
    )
    assert "typed" in str(await tasks[0])
    code = frame.executed[-1]
    assert json.dumps("天气") in code  # 文本经 json.dumps 转义注入
    assert "requestSubmit" in code


@pytest.mark.asyncio
async def test_web_scroll_via_ctml():
    frame = FakeFrame("https://www.baidu.com/", "scrolled to y=600 / 2400")
    window = FakeWindow([frame])
    chan = build_browse_channel(window)
    tasks = await run_channel(chan, ctml='<browse:web_scroll url="baidu" dy="600"/>')
    assert "scrolled" in str(await tasks[0])
    assert "scrollBy(0, 600)" in frame.executed[-1]


# ── 子 channel 挂载（import_channels 后路径为 parent.browse:cmd）───────────

@pytest.mark.asyncio
async def test_browse_as_sub_channel_of_moshi():
    window = FakeWindow([FakeFrame("https://www.baidu.com/", READ_RESULT)])
    parent = new_channel(name="moshi", description="parent")
    parent.import_channels(build_browse_channel(window))
    tasks = await run_channel(parent, ctml='<moshi.browse:web_read url="baidu"/>')
    assert "百度一下" in str(await tasks[0])
