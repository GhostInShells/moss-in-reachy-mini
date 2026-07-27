# MOSShell main compatibility slice

This directory contains a deliberately small compatibility copy of the
MOSShell `main` Memento v2 and Ground primitives, based on:

`GhostInShells/MOSShell@1da06a95576a5ceaede53685c9672fda31861c1a`

Reachy Mini still runs the preceding stable MOSS Apps/Host architecture. A
full `ghoshell-moss` wheel upgrade would also change Matrix, Cell, Node,
Workspace, and channel lifecycle contracts, so these filesystem-first
primitives are temporarily isolated here.

TODO(moss-main-rejoin): Reachy Mini 升级到公开兼容 `ghoshell_moss.memento`、
`ghoshell_moss.ground` 和 Ground channel 生命周期 API 的 MOSShell 版本后，
删除此目录。删除前必须保留 v2 磁盘数据、owner 名称、line 名称、Moment ID、
commit ID 和每一个 `Memento-Ref`。

Local changes must remain limited to import paths and explicitly documented
Reachy compatibility fixes. Product policy belongs in the surrounding Lynn
adapters, not in these copied primitives.
