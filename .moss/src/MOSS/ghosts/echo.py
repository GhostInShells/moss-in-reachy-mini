from ghoshell_moss.ghosts.atom import AtomMeta
from ghoshell_moss.channels.introspect_channel import new_introspect_channel

ghost = AtomMeta(
    name="echo",
    description="The first echo within the shell. The default Ghost prototype of MOSS — perceiving, thinking, responding.",
    soul_path="soul.md",
    channel=new_introspect_channel(scope="ghoshell_moss"),
)
