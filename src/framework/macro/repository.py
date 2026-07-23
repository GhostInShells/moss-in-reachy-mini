"""Macro repository for .ctml script I/O.

A macro is a pre-scripted CTML performance stored as a file with YAML-like
frontmatter and a raw CTML body:

    ---
    name: 晴天_v1
    description: 抒情风格，前奏低压，副歌放开
    ---
    <apps.bodies_reachy_mini.body:dance name="groovy_sway" />
    <sleep duration="2.0" />

The repository uses ghoshell_moss's Storage contract so it is compatible with
local filesystem, remote, or mock backends without code changes.
"""

import logging
import re

from ghoshell_container import IoCContainer, Provider
from ghoshell_moss.contracts import Storage
from ghoshell_moss.contracts.workspace import Workspace


class MacroRepository:
    """Single authority for .ctml I/O within a given Storage."""

    def __init__(self, storage: Storage, *, logger: logging.Logger | None = None):
        self._storage = storage
        self._logger = logger or logging.getLogger(__name__)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self, name: str, description: str, ctml_body: str) -> str:
        """Persist a macro. Overwrites if it already exists.

        Returns:
            The filename (not full path) written.
        """
        filename = _filename_for(name)
        frontmatter = _build_frontmatter(name, description)
        body = ctml_body.strip("\n")
        content = f"{frontmatter}\n{body}\n".encode("utf-8")
        self._storage.put(filename, content)
        self._logger.info("Saved macro '%s' → %s", name, filename)
        return filename

    def load(self, name: str) -> tuple[dict, str]:
        """Load a macro by name.

        Returns:
            (metadata, ctml_body) where metadata is a dict with at least
            'name' and 'description' keys.

        Raises:
            FileNotFoundError: if the macro does not exist.
            ValueError: if the file is malformed.
        """
        filename = _filename_for(name)
        if not self._storage.exists(filename):
            raise FileNotFoundError(f"Macro not found: {name}")

        raw = self._storage.get(filename).decode("utf-8")
        metadata, body = _parse_file(raw)
        return metadata, body

    def list_macros(self) -> list[dict]:
        """Return metadata for all stored macros, sorted by filename."""
        results: list[dict] = []
        root = self._storage.abspath()
        for path in sorted(root.glob("*.ctml")):
            try:
                raw = path.read_text(encoding="utf-8")
                metadata, _ = _parse_file(raw)
                results.append(metadata)
            except Exception:
                self._logger.warning("Skipping corrupt macro file: %s", path)
        return results

    def delete(self, name: str) -> bool:
        """Remove a macro. Returns True if it existed and was deleted."""
        filename = _filename_for(name)
        if self._storage.exists(filename):
            self._storage.remove(filename)
            self._logger.info("Deleted macro '%s'", name)
            return True
        return False


class MacroRepositoryProvider(Provider[MacroRepository]):
    """IoC provider for MacroRepository backed by workspace runtime storage."""

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> MacroRepository:
        ws = con.force_fetch(Workspace)
        storage = ws.runtime().sub_storage("macros")
        return MacroRepository(storage)


# ----------------------------------------------------------------------
# Parsing / serialisation
# ----------------------------------------------------------------------

_FRONTMATTER_DELIM = re.compile(r"^---\s*$", re.MULTILINE)


def _filename_for(name: str) -> str:
    """Map a macro name to its safe filesystem filename."""
    safe = _sanitise_filename(name)
    return f"{safe}.ctml"


def _build_frontmatter(name: str, description: str) -> str:
    lines = ["---", f"name: {name}"]
    if description:
        lines.append(f"description: {description}")
    lines.append("---")
    return "\n".join(lines) + "\n"


def _parse_file(raw: str) -> tuple[dict, str]:
    """Split raw file text into (metadata_dict, ctml_body)."""
    parts = _FRONTMATTER_DELIM.split(raw, maxsplit=2)
    if len(parts) < 3:
        raise ValueError("Missing frontmatter delimiters (---)")

    _, header, body = parts[0], parts[1], parts[2]
    metadata = _parse_header(header)
    return metadata, body.lstrip("\n")


def _parse_header(header: str) -> dict:
    """Parse simple key: value lines. No nested structures supported."""
    result: dict[str, str] = {}
    for line in header.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        result[key.strip()] = value.strip()
    return result


def _sanitise_filename(name: str) -> str:
    """Replace characters that are risky on common filesystems.

    Keeps Unicode letters, digits, underscores, hyphens, and dots.
    Collapses multiple replacements into a single underscore.
    """
    safe = re.sub(r"[^\w\-.\s]+", "_", name, flags=re.UNICODE)
    safe = re.sub(r"\s+", "_", safe)
    safe = re.sub(r"_+", "_", safe)
    return safe.strip("_")
