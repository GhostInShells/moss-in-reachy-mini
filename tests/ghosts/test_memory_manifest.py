import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_MANIFESTS = _ROOT / ".moss_ws" / "src" / "MOSS" / "manifests"


def _imports(path: Path) -> set[tuple[str, str]]:
    tree = ast.parse(path.read_text())
    imports: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imports.update((node.module or "", alias.name) for alias in node.names)
    return imports


def test_legacy_storage_memory_is_orphaned_from_runtime_manifests():
    channel_imports = _imports(_MANIFESTS / "channels.py")
    provider_imports = _imports(_MANIFESTS / "providers.py")

    assert (
        "framework.apps.memory.lynn_memento_channel",
        "memory_chan",
    ) in channel_imports
    assert all("storage_memory" not in module for module, _ in channel_imports)
    assert all("storage_memory" not in module for module, _ in provider_imports)
    assert all(name != "SimpleMemoryProvider" for _, name in provider_imports)
