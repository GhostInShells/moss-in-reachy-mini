#!/usr/bin/env python3
"""Export a reviewable source snapshot with no history, personal memories or ignored files.

This prepares local files only. It never commits, pushes, uploads or clears licensing gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from publication import ROOT, candidate_files, secret_findings


def export(destination: Path) -> None:
    destination = destination.expanduser().resolve()
    if destination.is_relative_to(ROOT) or ROOT.is_relative_to(destination):
        raise ValueError('Choose an output directory outside the source repository and its parents')
    if destination.exists():
        raise ValueError('Output must not already exist; existing files will never be overwritten')
    files = candidate_files()
    for name in files:
        path = ROOT / name
        if path.is_symlink():
            raise ValueError(f'Symlink is not distributable: {name}')
        if secret_findings(path):
            raise ValueError(f'Possible credential in {name}; export stopped without printing its value')
    manifest = {}
    destination.mkdir(parents=True)
    for name in files:
        source, target = ROOT / name, destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    (destination / 'PUBLIC_SOURCE_MANIFEST.json').write_text(json.dumps({
        'source_revision': revision,
        'snapshot': 'working tree, including uncommitted public candidate changes',
        'notice': 'Prepared for review only. Verify provenance and scan history before publishing.',
        'sha256': manifest,
    }, indent=2) + '\n')
    print(f'Exported {len(files)} files to {destination}')
    print('No Git history copied. Third-party authorization remains a release gate.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        export(args.output)
    except ValueError as error:
        parser.exit(1, f'ERROR: {error}\n')
