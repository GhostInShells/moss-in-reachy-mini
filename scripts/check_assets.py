#!/usr/bin/env python3
"""Validate bundled motion JSON and WAV availability without connecting to a robot."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
LFS_HEADER = b'version https://git-lfs.github.com/spec/v1\n'


def is_lfs_pointer(path: Path) -> bool:
    with path.open('rb') as stream:
        return stream.read(len(LFS_HEADER)) == LFS_HEADER


def check(root: Path = ROOT, *, require_audio: bool = False) -> int:
    directory = root / 'configs/reachy_mini_emotions'
    if not directory.exists():
        lock = root / 'configs/emotions.lock.json'
        if not lock.is_file():
            print('ERROR: Missing configs/emotions.lock.json')
            return 1
        data = json.loads(lock.read_text())
        if not data.get('files') or len(data.get('revision', '')) != 40:
            print('ERROR: Invalid external emotion asset lock')
            return 1
        print(f"External motions: {len(data['files'])} files pinned to {data['revision']}.")
        print('Prefetch and verify with: uv run --locked --no-sync python -m reachy_node.emotions')
        if require_audio:
            print('ERROR: No audio is bundled; the external motion prefetch excludes audio.')
            return 1
        return 0
    errors = []
    pointers = []
    motions = sorted([*directory.glob('*.json'), *directory.glob('*.json.gz')])
    audio = sorted(directory.glob('*.wav'))
    if not motions:
        errors.append('No motion JSON files found')
    for path in motions:
        try:
            raw = path.read_bytes()
            data = json.loads(gzip.decompress(raw) if path.name.endswith('.gz') else raw)
            times, targets = data['time'], data['set_target_data']
            if not times or len(times) != len(targets):
                raise ValueError('timestamps/target counts differ or are empty')
            if any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError('timestamps must increase strictly')
        except (ValueError, KeyError, TypeError, OSError, EOFError) as error:
            errors.append(f'{path.name}: invalid motion data ({error})')
    for path in audio:
        if is_lfs_pointer(path):
            pointers.append(path.name)
            continue
        try:
            with wave.open(str(path), 'rb') as stream:
                if stream.getnframes() <= 0:
                    raise ValueError('empty WAV')
        except (wave.Error, EOFError, ValueError) as error:
            errors.append(f'{path.name}: invalid WAV ({error})')
    missing = {path.name.removesuffix('.gz').removesuffix('.json') for path in motions} - {path.stem for path in audio}
    if missing:
        print(f'MISSING AUDIO: {len(missing)} motion files have no matching WAV.')
        if require_audio:
            errors.append('Matching WAV files are missing')
    if pointers:
        print(f'MISSING AUDIO: {len(pointers)} WAV files are Git LFS pointers, not audio.')
        print('Install Git LFS, then fetch from the original authorized LFS remote. See INSTALL.md.')
        if require_audio:
            errors.append('Audio assets must be materialized before an audio-complete release')
    for error in errors:
        print('ERROR:', error)
    print(f'Validated {len(motions)} motion JSON files; {len(audio) - len(pointers)}/{len(audio)} WAV files available.')
    return bool(errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-audio', action='store_true')
    args = parser.parse_args()
    sys.exit(check(require_audio=args.require_audio))
