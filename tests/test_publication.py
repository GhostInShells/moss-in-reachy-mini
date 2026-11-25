"""The export policy must exclude credentials and private memories without losing templates."""

import importlib.util
from pathlib import Path
import sys

import pytest


_spec = importlib.util.spec_from_file_location(
    'publication', Path(__file__).resolve().parents[1] / 'scripts/publication.py',
)
publication = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(publication)


@pytest.mark.parametrize('name', [
    '.moss/ghosts/deepseek/journal/Y2026/M11/D21/daily.md',
    '.moss/ghosts/deepseek/people/alice/PERSON.md',
    '.moss/ghosts/deepseek/.dsh/session.json',
    '.moss/.env',
    '.env.production',
    '.moss/modes/default/runtime/recording.mp4',
    '.moss/networks/customer.json',
    '.moss/project_id',
    '.ai_partners/features/private.md',
    'configs/reachy_mini_emotions/amazed1.wav',
    'configs/reachy_mini_emotions/amazed1.json',
    'configs/reachy_mini_emotions/amazed1.json.gz',
])
def test_export_excludes_private_paths(name):
    assert not publication.public_path(name)


@pytest.mark.parametrize('name', [
    '.env.example', '.moss/ghosts/deepseek/.env.example',
    '.moss/ghosts/deepseek/journal/GROUND.md',
    '.moss/ghosts/deepseek/people/GROUND.md',
    '.moss/networks/local.json', '.moss/networks/lan.json',
    'configs/emotions.lock.json', 'main.py', 'LICENSE',
])
def test_export_keeps_runnable_source_and_templates(name):
    assert publication.public_path(name)


def test_secret_detection_reports_location_without_value(tmp_path):
    path = tmp_path / 'example.txt'
    token = 'ghp_' + 'A' * 36
    path.write_text('example\n' + token + '\n')
    findings = publication.secret_findings(path)
    assert len(findings) == 1
    assert ':2:' in findings[0]
    assert token not in findings[0]


def test_secret_detection_checks_compressed_json(tmp_path):
    import gzip
    path = tmp_path / 'example.json.gz'
    token = 'ghp_' + 'A' * 36
    path.write_bytes(gzip.compress(('"' + token + '"').encode()))
    findings = publication.secret_findings(path)
    assert len(findings) == 1
    assert token not in findings[0]


def test_public_source_stays_within_release_size_budget():
    files = publication.candidate_files()
    assert sum((publication.ROOT / name).stat().st_size for name in files) <= 8 * 1024 * 1024


def test_export_rejects_existing_destination_without_modifying_it(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'publication', publication)
    spec = importlib.util.spec_from_file_location(
        'export_public_source', publication.ROOT / 'scripts/export_public_source.py',
    )
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    marker = tmp_path / 'keep.txt'
    marker.write_text('keep me')
    with pytest.raises(ValueError, match='already exist'):
        exporter.export(tmp_path)
    assert marker.read_text() == 'keep me'


@pytest.mark.parametrize('audio_kind,expected', [('pointer', 1), ('valid', 0), ('missing', 1)])
def test_asset_check_requires_real_audio(tmp_path, audio_kind, expected):
    import json
    import wave

    spec = importlib.util.spec_from_file_location(
        'check_assets', publication.ROOT / 'scripts/check_assets.py',
    )
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    folder = tmp_path / 'configs/reachy_mini_emotions'
    folder.mkdir(parents=True)
    (folder / 'sample.json').write_text(json.dumps({
        'time': [0, 1], 'set_target_data': [{}, {}],
    }))
    wav = folder / 'sample.wav'
    if audio_kind == 'pointer':
        wav.write_bytes(checker.LFS_HEADER + b'oid sha256:example\nsize 100\n')
    elif audio_kind == 'valid':
        with wave.open(str(wav), 'wb') as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(b'\x00\x00' * 160)
    assert checker.check(tmp_path, require_audio=True) == expected
