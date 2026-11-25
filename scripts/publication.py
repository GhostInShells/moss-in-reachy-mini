"""Shared publication file policy; uses Git's inventory, never reads ignored secrets."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import gzip
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {
    'README.md', 'README.zh-CN.md', 'INSTALL.md', 'NODE.md', 'LICENSE',
    'THIRD_PARTY_NOTICES.md', 'CONTRIBUTING.md', 'SECURITY.md', 'CLAUDE.md',
    'main.py', 'pyproject.toml', 'uv.lock', '.gitignore', '.gitattributes', '.editorconfig', '.env.example',
}
PUBLIC_DIRS = {'src', 'tests', 'configs', 'assets', 'docs', 'scripts', '.github', '.moss'}
SECRET_PATTERNS = (
    re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    re.compile(r'\b(?:ghp_|github_pat_)[A-Za-z0-9_]{30,}\b'),
    re.compile(r'\bhf_[A-Za-z0-9]{30,}\b'),
    re.compile(r'\bsk-[A-Za-z0-9_-]{24,}\b'),
)


def inventory(root: Path = ROOT, *, tracked_only: bool = False) -> list[str]:
    args = ['git', 'ls-files', '-z', '--cached']
    if not tracked_only:
        args += ['--others', '--exclude-standard']
    result = subprocess.run(args, cwd=root, check=True, capture_output=True)
    return sorted(set(result.stdout.decode().split('\0')) - {''})


def private_path(name: str) -> bool:
    p = PurePosixPath(name)
    if p.name.startswith('.env') and not p.name.endswith('.example'):
        return True
    if any(part in {'runtime', '__pycache__', '.dsh', '.venv', '.git'} for part in p.parts):
        return True
    if name.startswith('.moss/ghosts/'):
        if 'journal' in p.parts and any(part.startswith('Y') and part[1:].isdigit() for part in p.parts):
            return True
        if 'people' in p.parts and len(p.parts) > p.parts.index('people') + 2:
            return True
    if name.startswith('.moss/networks/') and p.name not in {'README.md', 'local.json', 'lan.json'}:
        return True
    return p.name in {'.node_id', '.installed', 'project_id'}


def public_path(name: str) -> bool:
    p = PurePosixPath(name)
    # Third-party motions are fetched from their pinned upstream into the HF cache.
    if name.startswith('configs/reachy_mini_emotions/'):
        return False
    return (name in ROOT_FILES or p.parts[0] in PUBLIC_DIRS) and not private_path(name)


def candidate_files(root: Path = ROOT) -> list[str]:
    return [name for name in inventory(root) if public_path(name) and (root / name).is_file()]


def secret_findings(path: Path) -> list[str]:
    if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.wav', '.mp4'}:
        return []
    try:
        content = (gzip.decompress(path.read_bytes()).decode('utf-8')
                   if path.name.endswith('.json.gz') else path.read_text(encoding='utf-8'))
    except UnicodeDecodeError:
        return []
    # Report only line numbers, never credentials or matching text.
    return [f'{path.name}:{i}: possible credential/private key'
            for i, line in enumerate(content.splitlines(), 1)
            if any(pattern.search(line) for pattern in SECRET_PATTERNS)]
