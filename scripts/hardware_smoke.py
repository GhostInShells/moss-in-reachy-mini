#!/usr/bin/env python3
"""Opt-in real daemon → offline Ghost → mesh → hardware CTML acceptance.

Default mode only reads daemon health. --motion moves the real robot and plays a
short quiet generated tone. No cloud model, TTS, ASR or captured media is saved.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from unittest.mock import patch
import wave

from publication import ROOT, candidate_files

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(base: str, path: str):
    with OPENER.open(base.rstrip('/') + path, timeout=3) as response:
        return json.load(response)


def free_port() -> int:
    with socket.socket() as connection:
        connection.bind(('127.0.0.1', 0))
        return connection.getsockname()[1]


def temporary_node(folder: Path, env: dict) -> int:
    for name in candidate_files():
        if name.startswith(('.moss/', 'configs/', 'assets/')) or name in {'main.py', 'NODE.md', 'INSTALL.md'}:
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
    # Preserve the active virtual environment rather than the base interpreter.
    (folder / '.venv').symlink_to(Path(sys.executable).parent.parent)
    for name in ('cells', 'locks', 'logs', 'sessions'):
        (folder / '.moss/runtime' / name).mkdir(parents=True, exist_ok=True)
    port, stream_port = free_port(), free_port()
    config = {
        'name': 'local', 'driver': 'zenoh', 'scope': f'reachy_hardware_{port}',
        'config': {role: {key: f'tcp/127.0.0.1:{port}', 'extra': {
            'scouting/multicast/enabled': 'false', 'scouting/gossip/enabled': 'false',
        }} for role, key in [('host', 'listen'), ('worker', 'connect')]},
    }
    (folder / '.moss/networks/local.json').write_text(json.dumps(config))
    import yaml
    vision_file = folder / 'configs/vision.yml'
    vision = yaml.safe_load(vision_file.read_text())
    vision['stream_port'] = stream_port
    vision_file.write_text(yaml.safe_dump(vision))
    logging_file = folder / '.moss/configs/logging.yml'
    logging_config = yaml.safe_load(logging_file.read_text())
    logging_config['handlers']['debug']['mode'] = 'a'
    logging_file.write_text(yaml.safe_dump(logging_config))
    music = folder / 'configs/music_visual.yml'
    music_config = yaml.safe_load(music.read_text())
    music_config['enabled'] = False
    music.write_text(yaml.safe_dump(music_config))
    result = subprocess.run(
        [str(Path(sys.executable).with_name('moss')), 'nodes', 'install', '.'],
        cwd=folder, env=env, capture_output=True, text=True, timeout=20,
    )
    if result.returncode:
        raise RuntimeError('Temporary hardware node installation failed: ' + result.stderr[-2000:])
    return stream_port


async def exercise(folder: Path, base: str, stream_port: int, report: dict) -> None:
    from ghoshell_moss.core.blueprint.environment import Environment
    from ghoshell_moss.host import Host
    from ghoshell_moss.contracts.audio import AudioCaptureSource
    from pydantic_ai.models.test import TestModel

    env = Environment(ghost='echo')
    env.seal()
    host = Host(env=env)
    with (
        patch.dict(os.environ, {'ANTHROPIC_MODEL': 'offline-hardware-acceptance'}),
        patch('ghoshell_moss.ghosts.atom._meta.AnthropicProvider'),
        patch('ghoshell_moss.ghosts.atom._meta.AnthropicModel', return_value=TestModel()),
    ):
        async with host.run_ghost('echo', speech=False, listen=False) as ghost:
            runtime = ghost.moss
            mesh = await runtime.matrix.network()
            async with asyncio.timeout(40):
                while True:
                    online = any(cell.name == 'bodies_reachy_mini' and address in mesh.channel_proxies()
                                 for address, cell in mesh.view().items())
                    if online:
                        await runtime.refresh_metas()
                        break
                    await asyncio.sleep(0.1)
            prefix = 'matrix.mesh.bodies_reachy_mini'

            async def call(suffix: str):
                async with asyncio.timeout(25):
                    return await runtime.exec_logos(f'<{prefix}{suffix}/>')

            # Read actual provider metadata; static model instructions intentionally
            # omit these warm command definitions and cannot be a readiness probe.
            async with asyncio.timeout(40):
                while True:
                    await runtime.refresh_metas()
                    proxy = next(proxy for address, proxy in mesh.channel_proxies().items()
                                 if mesh.view()[address].name == 'bodies_reachy_mini')
                    provider = proxy._runtime.own_metas()
                    surface = {path: {command.name for command in meta.commands}
                               for path, meta in provider.items()}
                    if all(name in surface.get(path, set()) for path, name in (
                        ('', 'status'), ('vision', 'look'),
                        ('body', 'head_move'), ('sound', 'set_volume'),
                    )):
                        report['channels'] = sorted(path for path in surface if path)
                        report['primary_channels'] = ['vision', 'body', 'sound']
                        break
                    await asyncio.sleep(0.3)
            status = await call(':status')
            print('Mesh hardware status ready', flush=True)
            if 'hardware connected (daemon running)' not in str(status):
                raise RuntimeError('Mesh status did not confirm healthy hardware')
            report['mesh_status'] = 'PASS'
            # Real PCM from the robot; do not publish synthetic audio on this bus.
            capture = runtime.matrix.container.force_fetch(AudioCaptureSource)
            chunks = []
            dispose = capture.on_audio_chunk(lambda chunk: chunks.append(chunk.meta.rms_db))
            await capture.start()
            try:
                async with asyncio.timeout(12):
                    while len(chunks) < 3:
                        await asyncio.sleep(0.1)
                report['onboard_pcm'] = {'result': 'PASS', 'chunks_received': len(chunks)}
                print('Onboard robot PCM received', flush=True)
            finally:
                dispose()
                await capture.close()
            await asyncio.sleep(1)
            await runtime.refresh_metas()
            look = await call('.vision:look')
            from ghoshell_moss import Base64Image
            images = [image for message in look for content in message.as_contents()
                      if (image := Base64Image.from_content(content)) is not None]
            if not images:
                raise RuntimeError('vision:look returned no camera image')
            report['vision_look'] = {'result': 'PASS', 'image_size': images[0].to_pil_image().size}
            print('Camera image returned through vision:look', flush=True)
            stream_url = f'http://127.0.0.1:{stream_port}'
            with OPENER.open(stream_url + '/stream', timeout=4) as response:
                boundary = response.readline()
                if not boundary.startswith(b'--moss-vision-frame'):
                    raise RuntimeError('MJPEG boundary missing')
            report['mjpeg'] = 'PASS'
            present = request(stream_url, '/present')
            report['face_count'] = len(present['present']) + present['strangers']
            track_before = str(await call('.body:tracking_status'))
            if 'head_tracking' not in track_before:
                raise RuntimeError('Body did not enter default idle tracking')
            report['idle_tracking_policy'] = 'PASS'
            async def measured_motion():
                command = asyncio.create_task(call('.body:head_move yaw="8" duration="1.0"'))
                samples = []
                try:
                    while not command.done():
                        samples.append(await asyncio.to_thread(request, base, '/api/state/present_head_pose'))
                        await asyncio.sleep(0.1)
                    result = await command
                    if any('error' == message.meta.tag for message in result):
                        raise RuntimeError('CTML head_move returned an error')
                finally:
                    if not command.done():
                        command.cancel()
                        await asyncio.gather(command, return_exceptions=True)
                if not samples or max(abs(math.degrees(sample['yaw'])) for sample in samples) < 3:
                    raise RuntimeError('Head movement not observed in actual joint feedback')
                return {'result': 'PASS', 'samples': len(samples),
                        'max_abs_yaw_deg': round(max(abs(math.degrees(sample['yaw'])) for sample in samples), 2)}
            try:
                report['head_motion'] = await measured_motion()
                await call('.body:antennas_move left="8" right="-8" duration="0.6"')
                await call('.body:antennas_reset duration="0.6"')
                report['antenna_ctml'] = 'PASS'
                await call('.body:emoji emoji="😊"')
                report['emoji_ctml'] = 'PASS'
                # One bounded official dance, selected from the installed library.
                from reachy_mini_dances_library.collection.dance import AVAILABLE_MOVES
                from reachy_mini_dances_library import DanceMove
                dance = min(AVAILABLE_MOVES, key=lambda name: DanceMove(name).duration)
                await call(f'.body:dance name="{dance}"')
                report['dance_ctml'] = {'result': 'PASS', 'name': dance}
                await asyncio.sleep(0.5)
                if 'head_tracking' not in str(await call('.body:tracking_status')):
                    raise RuntimeError('Idle tracking did not resume after body actions')
                report['tracking_resumed'] = 'PASS'
                # Generated noncopyrighted 300ms tone, mixed at 10% master gain.
                tone = folder / 'tone.wav'
                with wave.open(str(tone), 'wb') as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(16000)
                    stream.writeframes(b''.join(struct.pack('<h', round(3000 * math.sin(2 * math.pi * 440 * n / 16000)))
                                                for n in range(4800)))
                await call('.sound:set_volume level="10"')
                await call(f'.sound:play_sound sound_file="{tone}"')
                await asyncio.sleep(1)
                await call('.sound:stop_sound')
                report['sound_ctml'] = 'PASS (command path; audibility requires operator confirmation)'
            finally:
                await call('.body:stop_tracking_face')
                await call('.body:head_reset idle_mode="hold" duration="0.7"')
                await call('.sound:stop_sound')
                await asyncio.sleep(0.5)
                report['final_head_pose_radians_meters'] = await asyncio.to_thread(request, base, '/api/state/present_head_pose')
            report['face_tracking_physical'] = ('NOT VERIFIED: no face detected during this run'
                                                if not report['face_count'] else 'Face detected; see motor handoff logs')
            report['cloud_model_tts_asr'] = 'NOT RUN: offline model and TTS disabled'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / '.local-private/hardware-report.json')
    args = parser.parse_args()
    base = os.getenv('REACHY_DAEMON_URL') or ('http://' + os.environ['REACHY_NODE_HOST'] + ':8000'
                                            if os.getenv('REACHY_NODE_HOST') else 'http://127.0.0.1:8000')
    health = request(base, '/api/daemon/status')
    report = {'daemon_state': health.get('state'), 'daemon_version': health.get('version'),
              'simulation': health.get('simulation_enabled'), 'result': 'PRECHECK'}
    print(json.dumps(report), flush=True)
    if health.get('state') != 'running' or health.get('error') or health.get('simulation_enabled'):
        raise RuntimeError('Real hardware daemon is not healthy; no motion sent')
    if not args.motion:
        print('Read-only check complete. --motion opts into real movements and a quiet tone.')
        return 0
    for port in (20380, 8088):
        with socket.socket() as connection:
            connection.settimeout(0.2)
            if connection.connect_ex(('127.0.0.1', port)) == 0:
                raise RuntimeError(f'Existing host/node on port {port}; exit it before hardware acceptance')
    saved_cwd = Path.cwd()
    env = {key: value for key, value in os.environ.items() if not key.startswith('MOSS_')}
    env.pop('REACHY_NODE_SIMULATION', None)
    env['REACHY_NODE_DISABLE_TTS'] = '1'
    with tempfile.TemporaryDirectory(prefix='reachy-hardware-') as temporary:
        folder = Path(temporary)
        stream_port = temporary_node(folder, env)
        try:
            os.chdir(folder)
            with patch.dict(os.environ, env, clear=True):
                asyncio.run(exercise(folder, base, stream_port, report))
            report['result'] = 'PASS (see individual capability limits)'
        except Exception as error:
            report['result'] = 'FAIL'
            report['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            os.chdir(saved_cwd)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            log = folder / 'debug.log'
            if log.exists():
                log_target = args.output.with_suffix('.log')
                shutil.copyfile(log, log_target)
            print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    sys.exit(main())
