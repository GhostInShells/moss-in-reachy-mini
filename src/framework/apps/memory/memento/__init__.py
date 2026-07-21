"""Vendored Memento contract layer + filesystem reference implementation.

Copied verbatim from MOSShell `ghoshell_moss.core.memento` (branch
feat/aurelius-memory, 2026-07-19) because the pinned wheel 0.1.0b0 predates
it. Contract semantics are FROZEN upstream (see FORMAT.md); do not extend the
ABCs here — when the dependency wheel is upgraded to a release that ships
`ghoshell_moss.core.memento`, delete this package and switch imports back.

Only mechanical change from upstream: absolute import in fs_memento rewritten
to a relative one.
"""

from .abc import (
    BranchMeta,
    BranchNotFoundError,
    BranchWindow,
    Commit,
    CommitKind,
    CommitNote,
    CommitNotFoundError,
    CommitView,
    EmptyStagingError,
    Memento,
    MementoBranch,
    MementoError,
    MomentFrozenError,
    MomentRecord,
    join_trailers,
    split_trailers,
)
from .fs_memento import FsMemento, new_filesystem_memento

__all__ = [
    "BranchMeta",
    "BranchNotFoundError",
    "BranchWindow",
    "Commit",
    "CommitKind",
    "CommitNote",
    "CommitNotFoundError",
    "CommitView",
    "EmptyStagingError",
    "FsMemento",
    "Memento",
    "MementoBranch",
    "MementoError",
    "MomentFrozenError",
    "MomentRecord",
    "join_trailers",
    "new_filesystem_memento",
    "split_trailers",
]
