"""Exercise both distribution modes with a real Ghost and Zenoh, offline."""

import asyncio
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from unittest.mock import patch

import pytest


ROOT = Path(__file__).resolve().parents[1]
SIMULATION = "simulation (no hardware)"
MOSS = str(Path(sys.executable).with_name("moss"))


@pytest.mark.parametrize("external", [False, True], ids=["bringup", "external"])
def test_matrix_status(tmp_path, external):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def workspace(name):
        folder = tmp_path / name
        shutil.copytree(
            ROOT / ".moss",
            folder / ".moss",
            ignore=shutil.ignore_patterns(".env", "project_id", "runtime", "__pycache__", "*.log"),
        )
        for name in ("cells", "locks", "logs", "sessions"):
            (folder / ".moss/runtime" / name).mkdir(parents=True)
        network = folder / ".moss/networks/local.json"
        network.write_text(json.dumps({
            "name": "local", "driver": "zenoh", "scope": "reachy_smoke",
            "config": {
                role: {
                    endpoint: f"tcp/127.0.0.1:{port}",
                    "extra": {
                        "scouting/multicast/enabled": "false",
                        "scouting/gossip/enabled": "false",
                    },
                }
                for role, endpoint in (("host", "listen"), ("worker", "connect"))
            },
        }))
        return folder

    body = workspace("body")
    for name in ("main.py", "NODE.md", "INSTALL.md"):
        shutil.copyfile(ROOT / name, body / name)
    (body / ".venv").symlink_to(Path(sys.executable).parent.parent, target_is_directory=True)
    host = workspace("host") if external else body
    if external:
        modes = host / ".moss/modes/default/HOST.md"
        modes.write_text(modes.read_text().replace("bringup_nodes:\n- .", "bringup_nodes: []"))

    env = {k: v for k, v in os.environ.items() if not k.startswith("MOSS_")}
    env["REACHY_NODE_SIMULATION"] = "1"
    install = subprocess.run(
        [MOSS, "nodes", "install", "."],
        cwd=body, env=env, capture_output=True, text=True, timeout=15,
    )
    assert install.returncode == 0 and (body / ".installed").is_file(), (
        install.stdout + install.stderr
    )
    call = subprocess.run(
        [sys.executable, __file__, str(body) if external else ""],
        cwd=host, env=env, capture_output=True, text=True, timeout=80 if external else 42,
    )
    assert call.returncode == 0, call.stdout + call.stderr
    assert SIMULATION in call.stdout, call.stdout + call.stderr


async def drive(external_body):
    from ghoshell_moss.core.blueprint.environment import Environment
    from ghoshell_moss.host import Host
    from pydantic_ai.models.test import TestModel

    env = Environment(ghost="echo")
    env.seal()
    host = Host(env=env)
    # Load the workspace's real Echo definition, replacing only its cloud model.
    with (
        patch.dict(os.environ, {"ANTHROPIC_MODEL": "offline-smoke"}),
        patch("ghoshell_moss.ghosts.atom._meta.AnthropicProvider"),
        patch("ghoshell_moss.ghosts.atom._meta.AnthropicModel", return_value=TestModel()),
    ):
        async with host.run_ghost("echo", speech=False, listen=False) as ghost:
            assert ghost.is_running()
            await check_robot_capture(ghost.moss.matrix)
            first = await check_status(ghost.moss, external_body)
            if external_body:
                second = await check_status(ghost.moss, external_body, exclude=first)
                assert second != first


async def check_robot_capture(matrix):
    """The actual mode manifest must replace miniaudio and use the Zenoh session."""
    import time
    import numpy as np
    from ghoshell_moss.contracts.audio import AudioCaptureSource, AudioChunk, AudioFrameMeta
    from reachy_node.audio.stream_capture import ReachyStreamCapture, REACHY_PCM_STREAM
    from reachy_node.integration.audio_wire import pack_chunk_v2, PcmFormat

    capture = matrix.container.force_fetch(AudioCaptureSource)
    assert isinstance(capture, ReachyStreamCapture)
    received = asyncio.Event()
    # Session callbacks run outside the event loop.
    loop = asyncio.get_running_loop()
    dispose = capture.on_audio_chunk(lambda chunk: loop.call_soon_threadsafe(received.set))
    await capture.start()
    try:
        async with asyncio.timeout(3):
            while not received.is_set():
                chunk = AudioChunk(
                    seq=0, timestamp=time.time(),
                    samples=np.full((320, 1), 10000, dtype=np.int16),
                    meta=AudioFrameMeta(rms_db=-10, bands={}, is_silent=False),
                )
                matrix.session.pub_stream_delta(REACHY_PCM_STREAM, pack_chunk_v2(chunk, PcmFormat(rate=16000)))
                try:
                    await asyncio.wait_for(received.wait(), timeout=0.1)
                except TimeoutError:
                    pass
    finally:
        dispose()
        await capture.close()


async def check_status(runtime, external_body, *, exclude=None):
    from ghoshell_moss.core.blueprint.cell import CellAddressCodec
    from ghoshell_moss.core.concepts.errors import InterpretError

    async with asyncio.timeout(36):
        child = None
        if external_body:
            child = await asyncio.create_subprocess_exec(
                MOSS, "nodes", "run", ".",
                cwd=external_body, env={
                    k: v for k, v in os.environ.items() if not k.startswith("MOSS_")
                },
            )
        try:
            mesh = await runtime.matrix.network()
            async with asyncio.timeout(30):
                while True:
                    if child is not None and child.returncode is not None:
                        raise RuntimeError(f"Standalone node exited: {child.returncode}")
                    for cell in mesh.view().values():
                        if cell.name == "bodies_reachy_mini" and cell.address != exclude:
                            address = cell.address
                            break
                    else:
                        await asyncio.sleep(0.1)
                        continue
                    if external_body:
                        await mesh.accept(address)
                    if address in mesh.channel_proxies():
                        alias = (
                            CellAddressCodec(address).normalized
                            if external_body else "bodies_reachy_mini"
                        )
                        await runtime.refresh_metas()
                        try:
                            result = await runtime.exec_logos(f"<matrix.mesh.{alias}:status/>")
                        except InterpretError as error:
                            if "not found" not in str(error):
                                raise
                        else:
                            assert SIMULATION in str(result), result
                            await runtime.exec_logos(
                                '<macro_save label="reachy_status"><![CDATA['
                                f'<matrix.mesh.{alias}:status/>'
                                ']]></macro_save>'
                            )
                            for _ in range(2):
                                result = await runtime.exec_logos('<macro ref="reachy_status"/>')
                                assert SIMULATION in str(result), result
                            print(SIMULATION)
                            return address
                    await asyncio.sleep(0.1)
        finally:
            if child is not None and child.returncode is None:
                child.terminate()
                try:
                    await asyncio.wait_for(child.wait(), timeout=6)
                except TimeoutError:
                    child.kill()
                    await child.wait()


if __name__ == "__main__":
    asyncio.run(drive(sys.argv[1]))
