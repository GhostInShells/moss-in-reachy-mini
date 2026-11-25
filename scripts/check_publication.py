#!/usr/bin/env python3
"""Check distributable files; --release additionally enforces unresolved release gates.

This is a conservative local check, not a full secret/history or license audit.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from urllib.parse import unquote

from check_assets import is_lfs_pointer
from publication import ROOT, candidate_files, inventory, private_path, secret_findings

SOURCE_BUDGET_BYTES = 8 * 1024 * 1024


def check(root: Path, release: bool = False) -> int:
    errors: list[str] = []
    files = candidate_files(root)
    total_bytes = sum((root / name).stat().st_size for name in files)
    if total_bytes > SOURCE_BUDGET_BYTES:
        errors.append('Public source exceeds the 8 MiB budget; move generated data out of the repository')
    for name in files:
        path = root / name
        if path.is_symlink():
            errors.append(f'{name}: symlinks are not distributable')
            continue
        errors.extend(f'{name}: {finding}' for finding in secret_findings(path))
        if path.suffix == '.md':
            for target in re.findall(r'\]\(([^\s)]+)(?:\s+[^)]*)?\)', path.read_text()):
                if target.startswith(('http:', 'https:', 'mailto:', '#')):
                    continue
                local = unquote(target.split('#', 1)[0])
                resolved = (path.parent / local).resolve()
                if not resolved.is_relative_to(root.resolve()) or not resolved.exists():
                    errors.append(f'{name}: missing/unsafe relative link: {target}')
    for name in ('README.md', 'README.zh-CN.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md'):
        if not (root / name).is_file():
            errors.append(f'Missing required file: {name}')
    pointers = [name for name in files if is_lfs_pointer(root / name)]
    if pointers:
        message = f'{len(pointers)} unmaterialized LFS assets; see INSTALL.md'
        if release:
            errors.append(message)
        else:
            print('RELEASE BLOCKER:', message)
    memories = [name for name in inventory(root, tracked_only=True) if private_path(name)]
    if memories:
        message = f'{len(memories)} tracked private/runtime paths: use a clean public export; do not push existing history'
        (errors if release else []).append(message)
        if not release:
            print('RELEASE BLOCKER:', message)
    notices = root / 'THIRD_PARTY_NOTICES.md'
    if notices.exists() and 'provenance review pending' in notices.read_text().lower():
        message = 'Third-party provenance review pending; see THIRD_PARTY_NOTICES.md'
        if release:
            errors.append(message)
        else:
            print('RELEASE BLOCKER:', message)
    for error in errors:
        print('ERROR:', error)
    print(f'Checked {len(files)} public candidate files; {len(errors)} error(s).')
    print(f'Public source: {total_bytes / 1024 / 1024:.2f} MiB (budget: 8 MiB).')
    print('Scope: current candidate files only; Git history and arbitrary secret formats are not audited.')
    return bool(errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', action='store_true')
    args = parser.parse_args()
    sys.exit(check(ROOT, args.release))
