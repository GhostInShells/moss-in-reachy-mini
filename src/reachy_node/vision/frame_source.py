from typing import Protocol

from numpy.typing import NDArray


class FrameSource(Protocol):
    """Frame source protocol. Consumers depend only on this protocol, not on any concrete hardware SDK."""
    def get_frame(self) -> NDArray: ...
    def close(self) -> None: ...
