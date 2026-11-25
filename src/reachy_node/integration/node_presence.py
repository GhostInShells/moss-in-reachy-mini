from ghoshell_moss.core.blueprint.parameter import ParameterModel

__all__ = ["NodePresence"]


class NodePresence(ParameterModel):
    """Online status and mesh alias of a node."""

    started: bool = False
    """True = the node considers itself ready. Pushed once more as False on graceful
    shutdown (if it crashes, it stays True)."""

    alias: str = ""
    """matrix.mesh path prefix used by peers to build CTML:
    ``matrix.mesh.{alias}.{child}:{command}``."""

    @classmethod
    def parameter_key(cls) -> str:
        return "node_presence"
