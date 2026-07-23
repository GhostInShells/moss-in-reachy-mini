from typing import Protocol

from numpy.typing import NDArray


class FrameSource(Protocol):
    """帧源协议。消费者只依赖此协议，不依赖任何具体硬件 SDK。"""
    def get_frame(self) -> NDArray: ...
    def close(self) -> None: ...
