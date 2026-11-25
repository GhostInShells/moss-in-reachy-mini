# Project default provider manifest — inherit the openbox baseline.
#
# Re-exports the canonical openbox providers.  Project-specific providers are
# added here or in sibling modules; the scanner walks this whole package.
#
# --
# Project default Provider manifest — inherits the openbox baseline.
# Re-exports the canonical openbox providers. Project-specific providers are appended here
# or in separate modules; the scanner walks the whole package.

from ghoshell_moss.matrix.openbox.providers import *
