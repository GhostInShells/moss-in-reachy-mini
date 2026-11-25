"""External expressions are pinned and cached without vendoring motion data."""
import ast
import gzip
import json
from pathlib import Path

import pytest

from reachy_node.emotions import load_emotions

ROOT = Path(__file__).resolve().parents[1]


def test_external_asset_lock_covers_every_advertised_expression():
    # Read command metadata without requiring the optional hardware SDK in CI.
    tree = ast.parse((ROOT / 'src/reachy_node/components/body.py').read_text())
    mapping = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'EMOJI_MAP'
                           for target in node.targets))
    lock = json.loads((ROOT / 'configs/emotions.lock.json').read_text())
    assert {Path(name).stem for name in lock['files']} == set(mapping.values())
    assert len(lock['revision']) == 40
    assert all(len(digest) == 64 for digest in lock['files'].values())
    assert not (ROOT / 'configs/reachy_mini_emotions').exists()


def test_custom_plain_json_and_compressed_json_load_together(tmp_path):
    data = {'description': '示例', 'time': [0, 1], 'set_target_data': [{}, {}]}
    raw = json.dumps(data, ensure_ascii=False).encode()
    (tmp_path / 'plain.json').write_bytes(raw)
    (tmp_path / 'compressed.json.gz').write_bytes(gzip.compress(raw))
    (tmp_path / 'README.md').write_text('Not motion data')
    assert load_emotions(tmp_path) == {'plain': data, 'compressed': data}


def test_duplicate_motion_names_are_rejected(tmp_path):
    (tmp_path / 'same.json').write_text('{}')
    (tmp_path / 'same.json.gz').write_bytes(gzip.compress(b'{}'))
    with pytest.raises(ValueError, match='Duplicate emotion asset: same'):
        load_emotions(tmp_path)


def test_missing_optional_custom_directory_is_empty(tmp_path):
    assert load_emotions(tmp_path / 'missing') == {}


@pytest.mark.parametrize('cached', [True, False])
def test_fetch_verifies_external_cache_and_downloads_only_when_needed(tmp_path, monkeypatch, cached):
    import hashlib
    import sys
    from types import ModuleType
    from reachy_node.emotions import fetch_emotions

    directory = tmp_path / 'hf-cache'
    directory.mkdir()
    raw = b'{"description":"test","time":[0,1],"set_target_data":[{},{}]}'
    lock = tmp_path / 'emotions.lock.json'
    lock.write_text(json.dumps({
        'repository': 'pollen-robotics/reachy-mini-emotions-library',
        'revision': 'a' * 40,
        'files': {'test.json': hashlib.sha256(raw).hexdigest()},
    }))
    if cached:
        (directory / 'test.json').write_bytes(raw)
    calls = []
    hub = ModuleType('huggingface_hub')
    errors = ModuleType('huggingface_hub.errors')

    class CacheMiss(FileNotFoundError):
        pass

    def download(**kwargs):
        calls.append(kwargs)
        if kwargs.get('local_files_only') and not cached:
            raise CacheMiss()
        (directory / 'test.json').write_bytes(raw)
        return str(directory)

    hub.snapshot_download = download
    errors.LocalEntryNotFoundError = CacheMiss
    monkeypatch.setitem(sys.modules, 'huggingface_hub', hub)
    monkeypatch.setitem(sys.modules, 'huggingface_hub.errors', errors)
    assert fetch_emotions(lock) == directory
    assert len(calls) == (1 if cached else 2)
    assert all(call['token'] is False for call in calls)
    assert all(call['revision'] == 'a' * 40 for call in calls)
    assert all('.wav' not in ' '.join(call['allow_patterns']) for call in calls)

    # Corrupt cached/downloaded bytes must not be accepted as the pinned move.
    def corrupt_download(**kwargs):
        (directory / 'test.json').write_bytes(b'{}')
        return str(directory)

    hub.snapshot_download = corrupt_download
    with pytest.raises(ValueError, match='do not match'):
        fetch_emotions(lock)
