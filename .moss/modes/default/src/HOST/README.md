# HOST — mode-specific declarations

Configuration loaded only when a **host node** starts (host-only).

- `channels.py` — the single entry point of the main channel (a single-file module, not a package).
- `providers/ configs/ topics/ signals/ parameters/ resources/ nuclei/` — mode-specific declarations that override/extend the project layer and the matrix layer.
- Default contents are synced by `moss modes overwrite-stubs <name>`.
