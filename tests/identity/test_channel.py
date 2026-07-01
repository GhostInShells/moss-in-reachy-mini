"""IdentityChannel:pin command + context_messages 是 pin 池的对外体现。

直接调方法(不走 CTML),用假 IdentityService 验证委派与守卫:
- pin 认得的名字 → service.pin(pid);认不出 → 静默忽略(不抛)。
- context_messages 把 pinned_context 的每行包成一条 Message。
"""

import pytest

from framework.identity.channel import IdentityChannel


class _FakeIdentity:
    def __init__(self, known: dict[str, str], pinned_lines=None):
        self._known = known  # name -> person_id
        self._pinned_lines = pinned_lines or []
        self.pinned: list[str] = []  # person_id 调用记录

    def find_by_name(self, name):
        return self._known.get(name)

    def pin(self, person_id):
        self.pinned.append(person_id)

    def pinned_context(self):
        return list(self._pinned_lines)


@pytest.mark.asyncio
async def test_pin_known_name_delegates():
    ident = _FakeIdentity({"陈老师": "chen_a3f8"})
    await IdentityChannel(ident).pin("陈老师")
    assert ident.pinned == ["chen_a3f8"]


@pytest.mark.asyncio
async def test_pin_unknown_name_ignored():
    ident = _FakeIdentity({})
    await IdentityChannel(ident).pin("路人")
    assert ident.pinned == []


@pytest.mark.asyncio
async def test_pin_blank_ignored():
    ident = _FakeIdentity({"陈老师": "chen_a3f8"})
    await IdentityChannel(ident).pin("   ")
    assert ident.pinned == []


@pytest.mark.asyncio
async def test_pin_strips_whitespace():
    ident = _FakeIdentity({"陈老师": "chen_a3f8"})
    await IdentityChannel(ident).pin("  陈老师  ")
    assert ident.pinned == ["chen_a3f8"]


@pytest.mark.asyncio
async def test_context_messages_wraps_pinned_lines():
    ident = _FakeIdentity({}, pinned_lines=["陈老师:做机器人教育。", "王世奇"])
    msgs = await IdentityChannel(ident).context_messages()
    assert len(msgs) == 2
    texts = [m.to_content_string() for m in msgs]
    assert "陈老师:做机器人教育。" in texts
    assert "王世奇" in texts


@pytest.mark.asyncio
async def test_context_messages_empty_pool():
    ident = _FakeIdentity({})
    assert await IdentityChannel(ident).context_messages() == []
