"""Load external motion data from a pinned, verified Hugging Face cache."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def load_emotions(directory: Path) -> dict:
    emotions = {}
    if not directory.is_dir():
        return emotions
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if path.name.endswith('.json.gz'):
            name = path.name[:-len('.json.gz')]
            content = gzip.decompress(path.read_bytes())
        elif path.suffix == '.json':
            name = path.stem
            content = path.read_bytes()
        else:
            continue
        if name in emotions:
            raise ValueError(f'Duplicate emotion asset: {name}; keep either JSON or JSON.gz')
        emotions[name] = json.loads(content)
    return emotions


def fetch_emotions(lock_path: Path) -> Path:
    """Use a complete verified cache, or download only the pinned motion files."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    lock = json.loads(lock_path.read_text())
    files = lock['files']
    if any(Path(name).name != name or not name.endswith('.json') for name in files):
        raise ValueError('Emotion lock contains an unsafe filename')

    def complete(directory: Path) -> bool:
        return all((directory / name).is_file()
                   and hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
                   for name, digest in files.items())

    args = dict(repo_id=lock['repository'], repo_type='dataset',
                revision=lock['revision'], token=False,
                allow_patterns=[*files, 'README.md', 'LICENSE*'])
    try:
        cached = Path(snapshot_download(**args, local_files_only=True))
        if complete(cached):
            return cached
    except LocalEntryNotFoundError:
        pass
    downloaded = Path(snapshot_download(**args))
    if not complete(downloaded):
        raise ValueError('Downloaded emotion assets do not match configs/emotions.lock.json')
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, default=Path('configs/emotions.lock.json'))
    args = parser.parse_args()
    directory = fetch_emotions(args.lock)
    print(f'Verified {len(load_emotions(directory))} motions in external cache: {directory}')


if __name__ == '__main__':
    main()
