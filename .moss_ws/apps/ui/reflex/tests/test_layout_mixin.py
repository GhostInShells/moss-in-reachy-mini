"""LayoutMixin.apply_event 通用 reducer 纯离线单测。

reducer 从 moss_in_reflex._apply_event_to_state 收编进 LayoutMixin 后,
在这里独立测纯逻辑(鸭子伪 state,不依赖 Reflex 运行时)。
home 的联动覆写(_sync_focus)在 test_home_layout.py 单独测。
"""

import pydantic
import wrapt

from viewkit.events import (
    AppendEvent,
    ClearEvent,
    PopEvent,
    RemoveEvent,
    ReplaceEvent,
    SetEvent,
    StreamEvent,
    UpdateEvent,
)
from viewkit.helpers.mixin import LayoutMixin


class Card(pydantic.BaseModel):
    title: str = ""


class FakeLayout(LayoutMixin):
    """带注解的鸭子 state:apply_event 按 self.__class__.__annotations__ 分发。"""

    text: str
    items: list[str]
    cards: list[Card]
    card: Card

    def __init__(self):
        self.text = ""
        self.items = []
        self.cards = []
        self.card = Card()

    def name(self) -> str:
        return "fake"


def test_stream_and_set_str():
    st = FakeLayout()
    st.apply_event(StreamEvent(field="text", chunk="he"))
    st.apply_event(StreamEvent(field="text", chunk="llo"))
    assert st.text == "hello"
    st.apply_event(SetEvent(field="text", data="world"))
    assert st.text == "world"
    st.apply_event(ClearEvent(field="text"))
    assert st.text == ""


def test_list_append_stream_pop_remove_clear():
    st = FakeLayout()
    st.apply_event(AppendEvent(field="items", data="a"))
    st.apply_event(AppendEvent(field="items", data=""))
    st.apply_event(StreamEvent(field="items", chunk="b"))
    assert st.items == ["a", "b"]
    st.apply_event(RemoveEvent(field="items", index=0))
    assert st.items == ["b"]
    st.apply_event(PopEvent(field="items"))
    assert st.items == []
    st.apply_event(PopEvent(field="items"))  # 空列表 no-op
    assert st.items == []
    st.apply_event(AppendEvent(field="items", data="x"))
    st.apply_event(ClearEvent(field="items"))
    assert st.items == []


def test_pydantic_list_append_update():
    st = FakeLayout()
    st.apply_event(AppendEvent(field="cards", data='{"title": "a"}'))
    assert st.cards == [Card(title="a")]
    st.apply_event(UpdateEvent(field="cards", index=0, data='{"title": "b"}'))
    assert st.cards == [Card(title="b")]
    # 越界 update → append
    st.apply_event(UpdateEvent(field="cards", index=9, data='{"title": "c"}'))
    assert st.cards == [Card(title="b"), Card(title="c")]


def test_pydantic_scalar_set_clear():
    st = FakeLayout()
    st.apply_event(SetEvent(field="card", data=Card(title="t")))
    assert st.card == Card(title="t")
    st.apply_event(ClearEvent(field="card"))
    assert st.card == Card()


def test_replace_by_value():
    st = FakeLayout()
    st.apply_event(AppendEvent(field="items", data="old"))
    st.apply_event(ReplaceEvent(field="items", old="old", new="new"))
    assert st.items == ["new"]
    # 找不到 old → no-op
    st.apply_event(ReplaceEvent(field="items", old="gone", new="x"))
    assert st.items == ["new"]


def test_unknown_field_noop():
    st = FakeLayout()
    st.apply_event(SetEvent(field="nope", data="x"))
    assert not hasattr(st, "nope")


def test_apply_event_through_object_proxy():
    """回归:2026-07-14 实机 bad case —— 焦点窗全部打不开。

    Reflex background task(moss_listener)里 get_state 返回的 substate 是
    StateProxy(wrapt.ObjectProxy 子类)。若 reducer 用 type(self) 查注解表,
    拿到的是 proxy 类 → 注解为空 → 每个事件静默 no-op:命令侧 future 正常
    resolve、不报错,但状态一个字不写。必须用 self.__class__(wrapt 转发,
    返回被包裹对象的真实类)。这里用裸 ObjectProxy 复刻代理层,守住该语义。
    """

    class FakeStateProxy(wrapt.ObjectProxy):
        """最小 StateProxy 替身:与真身同为 ObjectProxy,type()/​__class__ 分叉行为一致。"""

    st = FakeLayout()
    proxy = FakeStateProxy(st)

    # 前提自检:type() 与 __class__ 在代理上确实分叉,分叉消失则本测试失去意义
    assert type(proxy) is FakeStateProxy
    assert proxy.__class__ is FakeLayout

    # 经代理应用事件,必须穿透写到真实对象上
    proxy.apply_event(SetEvent(field="text", data="hello"))
    assert st.text == "hello"
    proxy.apply_event(AppendEvent(field="items", data="a"))
    assert st.items == ["a"]
    proxy.apply_event(StreamEvent(field="items", chunk="bc"))
    assert st.items == ["abc"]
