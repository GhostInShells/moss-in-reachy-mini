# Main channel — the single entry point for this mode's CTML shell.
#
# This is the ONLY channel file: it remains a flat module (not a package).
# Matrix scans for name() == '__main__' Channel instances.
#
# Light injection: system primitives + moss_cli (a self-bootstrapping, authorization-free moss CLI channel).
# Heavy channels such as Speech/AppStore are not part of the degraded default mode.
# --
# Main Channel — the sole entry point of the CTML shell for the current mode.
# It stays a single-file module (not a package). Matrix scans for Channel instances whose name() == '__main__'.

from ghoshell_moss import new_shell_main_channel
from ghoshell_moss.channels.matrix_channel import build_matrix_channel
from ghoshell_moss.core.ctml.shell.ctml_main import inject_system_primitives
from ghoshell_moss.channels.macro_store import MacroStoreModule
from ghoshell_moss.channels.moss_cli import build_moss_cli_channel
from ghoshell_moss.channels.runtime_error_channel import new_runtime_error_channel

main = new_shell_main_channel()

# -- System primitives -----------------------------------------
inject_system_primitives(main, extended=True)

# -- matrix: node / network governance + capability projection -
# Channels provided by a node do not appear in the model tree automatically: they are attached
# under mesh as channel_proxy and projected by virtual_children of matrix.mesh (matrix.mesh.<node>).
# Without this line, this repository's root would be "running but invisible to the model".
# If you only need projection and not node governance, attaching build_mesh_channel() alone is enough.
main.import_channels(build_matrix_channel())

# -- moss_cli: self-bootstrapping, authorization-free moss CLI -
main.import_channels(build_moss_cli_channel(name="moss_cli"))

# -- Macro Store: procedural memory (root = project path, permission boundary) --
main.with_module(MacroStoreModule.new_from_moss_project())

# -- Runtime Error: runtime error self-diagnosis (model pulls background / startup degradation) --
main.import_channels(new_runtime_error_channel())
