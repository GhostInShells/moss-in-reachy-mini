# MATRIX.manifests — mode-level environment capability declarations

Declarations that are **shared** (cross-cell) when a node-cell system is started under a given mode.

When you use moss to start a node **outside the current repository**, these environment configurations are still shared.

- Initially empty; modes append to it as needed.
- One sub-package per category; declare any capability that cells can share under this mode.
- The host (`HOST/`) can override this layer.
