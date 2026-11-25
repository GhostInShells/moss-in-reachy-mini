# MOSS.manifests — project manifests

Workspace-level baseline declarations. They are **wired in every mode** within a moss workspace.

They carry communication-essential / workspace-level baseline capabilities (providers / configs / topics / signals / parameters / resources / nuclei).

- One sub-package per category; `default.py` re-exports the canonical openbox baseline (`ghoshell_moss.matrix.openbox`).
- Project-specific declarations are appended in `default.py`, or added as new sibling modules (the scanner walks the whole package).
- Default contents are synced by `moss project overwrite-stubs`; while unmodified, they automatically follow upstream.
