# Layout 创建原则

Layout 是 AI 实时渲染的画布：一个 `rx.ComponentState` 子类 = 一个 ChannelState = 一个可切换的全屏布局。模型通过自动生成的字段命令（`stream_/append_/set_/...`）驱动它，通过 `switch_layout` 在布局间切换。

## 标准形态：目录 + LAYOUT.md（唯一规范）

**新建 layout 一律目录化**，不再写单文件：

```
viewkit/layouts/<name>/
├── __init__.py       # 重导出入口类
├── LAYOUT.md         # 模型向说明（必须有）
├── layout.py         # State + get_component
└── *.js / *.css      # 资产超过一屏就拆真文件
```

`layouts/` 下现存的单文件 layout（media.py、courtroom.py 等）是**历史做法，全部待迁移**。docstring 回退机制只是迁移期兜底，不是可选方案。

**顺手迁移纪律：改到哪个 layout，就把它迁到哪个规范。** 要动某个单文件 layout（改字段、改 prompt、修 bug），先目录化 + 补 LAYOUT.md，再做手头的改动。不允许在旧形态上继续堆代码。

## 最小契约

```python
# layouts/foo/layout.py
import reflex as rx
from viewkit.helpers.mixin import LayoutMixin

class FooLayout(rx.ComponentState, LayoutMixin):
    """开发者向一句话。模型向说明在 LAYOUT.md，不在这里。"""

    title: str = ""              # 每个带注解的字段自动获得一组命令

    @classmethod
    def name(cls) -> str:
        return "foo"             # 短名 = 目录名，switch_layout 用它，全局唯一

    @classmethod
    def get_component(cls, **props) -> rx.Component:
        return rx.vstack(...)
```

注册：加进 `moss_in_reflex/config.yaml`（或 `config.{mode}.yaml`）的 `layouts:` 列表，写**完整 Python 类路径**。不在 config 里的 layout 不装配、模型不可见。目录化迁移时 `__init__.py` 重导出入口类，config 旧类路径不用改。

## LAYOUT.md 规范

frontmatter 四字段 + markdown 正文：

```markdown
---
name: foo            # = 目录名 = LayoutMixin 短名
class: FooLayout     # = 入口类名，归属互验用，不进模型上下文
summary: 一行简述     # 进层级 0 常驻目录
status: stable       # stable / experimental
---

（正文原样注入模型上下文）
```

写作纪律（docstring 时代实机 bad case 的教训）：

- 命令示例必须写**完整 channel 路径 CTML**：`<apps.ui_reflex:append_texts .../>`；
- 只写正确用法，不写错误示例；
- **不枚举命令清单**——命令 doc 由 event_generator 自动生成、自动同步，MD 抄一遍必然过期。MD 只写语义：注意力模型、使用时机、禁忌；
- 写作纪律等给人看的内容放 HTML 注释，注入前会被剥除（参考 `home/LAYOUT.md` 头部）。

披露三级：正文只在模型切进该 layout 时注入（层级 1）；`summary`/`status` 进常驻目录（层级 0）；源码永不注入（层级 2）。

一致性由 `tests/test_layout_manifest.py` 兜底：MD 里出现的 CTML 命令名必须 ⊆ `build()` 实际命令面。新 layout 照此加测试。

## 字段即命令面（最重要的心智）

命令不是手写的——`viewkit/runtime/event_generator.py` 的 `build()` 按 `__annotations__` 扫字段类型自动生成，永远与代码同步：

| 字段类型 | 生成的命令 |
|---|---|
| `str` | `stream_X` / `set_X` / `clear_X` |
| `list[str]` | `append_X` / `stream_X`（追加流）/ `pop_X` / `remove_X` / `clear_X` |
| `list[BaseModel]` / `list[dict]` | `append_X` / `update_X` / `pop_X` / `remove_X` / `clear_X` |
| `pydantic.BaseModel` | `set_X`（JSON）/ `clear_X` |
| `Image.Image` / `list[Image.Image]` | `set_X` / `append_X`（locator 参数）|
| `VideoLocator` / `list[VideoLocator]` | `set_X` / `append_X`（locator 参数）|

推论：

- **设计字段就是设计模型的操作界面**。字段名会原样出现在命令名里，取有语义的名字（`danmaku_text` 而非 `list1`）。
- 不想暴露给模型的内部状态，不要写类型注解——有注解就有命令。
- 结构化内容优先 `list[BaseModel]`：模型拿到 `model_json_schema()` 作命令 doc，比裸 dict 可靠。

## 资产与规模

JS/CSS 超过一屏就拆成真文件（`home/orb.js`、`home/home.css` 模式）：`Path(__file__).parent / "x.js"` 读入，编辑器高亮、diff 干净、免 Python 转义。home 拆分前 1483 行中资产占 920 行，是反面教材。

## 联动与周期钩子（LayoutMixin 协议）

`LayoutMixin`（`viewkit/helpers/mixin.py`）是每个 layout 必须混入的公共契约，提供三个协议位：

- **`name()`**：短名，子类必须实现；
- **`apply_event(event)`**：通用事件 reducer，按字段注解把总线事件应用到 self。**需要跨字段联动的 layout 覆写它**——`super().apply_event(event)` 之后直接改 self 即可，无需申报改了哪些字段（快照由 moss_listener 事后全量投影 `refresh_from`，永不漂移）。home 用它做「新内容到达自动抢焦点 + 焦点悬空修复」（见 `home/layout.py` 的 `apply_event` / `_sync_focus`）；
- **`on_poll()`**：周期钩子，layout_poller 定期调用，默认 no-op。用于事件流之外的时间驱动更新（home 的文件夹重扫 + diff）。

两个钩子都在 `async with self` 内被调用，模型命令和页面用户交互走同一条事件总线、同一个入口——联动覆盖所有变更来源。

## 禁忌

- 不要在 layout 里直接碰 QUEUE / Matrix / 存储路径——layout 只管渲染，事件流由 runtime 统一走。
- 不要给模型看 Python 类路径（frontmatter `class` 不注入就是为此）：模型切 layout 只认短名。
- `name()` 短名必须全局唯一且与目录名一致。
- 不要在单文件旧形态上继续堆代码——先迁移，再改动。
