from typing import Generic, TypeVar

T = TypeVar("T")


class NotInjectedError(RuntimeError):
    """访问了尚未通过 bootstrap 注入的依赖。"""


class Inject(Generic[T]):
    """声明由容器在 bootstrap 阶段注入的依赖。

    用法::

        class MyChannel(PyChannel):
            _ws = Inject(Workspace)
            _session = Inject(Session)

        def bootstrap(self, container):
            self.inject_from(container)

    注入后 _ws / _session 直接返回实际对象，类型为 T 而非 Inject[T]。
    """

    def __init__(self, contract: type[T]) -> None:
        self._contract = contract
        self._name: str | None = None

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, obj: object | None, objtype: type | None = None) -> T:
        if obj is None:
            return self  # type: ignore[return-value]
        name = self._name
        if name not in obj.__dict__:
            raise NotInjectedError(
                f"{type(obj).__name__}.{name} 尚未注入，"
                f"请确保 bootstrap 中调用了 inject_from(container)。"
            )
        return obj.__dict__[name]

    def __repr__(self) -> str:
        return f"Inject({self._contract.__name__})"


def inject_from(obj: object, container) -> None:
    """扫描 obj 所在类链上所有 Inject 描述符，从 container 取值写入实例 __dict__。"""
    for cls in type(obj).__mro__:
        for name, desc in cls.__dict__.items():
            if isinstance(desc, Inject):
                obj.__dict__[name] = container.force_fetch(desc._contract)
