# MATRIX — mode-level environment capability declarations.
#
# MATRIX.manifests sits between MOSS.manifests (communication essentials, any cell)
# and HOST (mode-specific overlays, host-only).  It carries cross-cell environment
# capabilities (audio, TTS, capture, ASR — coming later) that any cell with a mode
# context should be able to access, not just the host.
#
# Initial state: empty.  Add providers/configs/topics/... as environment capabilities
# mature and need a declaration home that is neither communication-essential nor
# host-exclusive.
#
# --
# MATRIX — mode-level environment capability declarations.
# Sits between MOSS.manifests (communication essentials) and HOST (host-only overrides).
# Carries environment capabilities shared across cells. Empty for now; audio and other
# providers will live here in the future.
