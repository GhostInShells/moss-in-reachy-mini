import logging
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reachy_node.video import recorder_worker as recorder


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "get_video_recorder_logger", lambda _: logging.getLogger(__name__))
    mini = SimpleNamespace(media=SimpleNamespace(
        get_output_audio_samplerate=lambda: 16000, get_output_channels=lambda: 1,
    ))
    worker = recorder.VideoRecorderWorker(
        mini, SimpleNamespace(get_frame=lambda: None),
        SimpleNamespace(abspath=lambda: str(tmp_path)), mic_enabled=False,
    )
    yield worker
    worker.stop()


def test_stop_waits_for_start_and_blocks_new_recording(worker, monkeypatch):
    starting, unblock, finishing = (threading.Event() for _ in range(3))

    def open_encoder(*args, **kwargs):
        starting.set()
        assert unblock.wait(3)
        worker._ffmpeg = Mock(poll=lambda: None)

    def finalize(path, **kwargs):
        finishing.set()
        assert finish_allowed.wait(3)
        return path

    finish_allowed = threading.Event()
    monkeypatch.setattr(worker, "_open_ffmpeg", open_encoder)
    monkeypatch.setattr(worker, "_finalize_recording", finalize)
    name = worker.start_recording()
    assert starting.wait(3)
    with ThreadPoolExecutor() as pool:
        stop = pool.submit(worker.stop_recording)
        try:
            unblock.set()
            assert finishing.wait(3)
            with pytest.raises(RuntimeError, match="still finalizing"):
                worker.start_recording()
        finally:
            finish_allowed.set()
        assert stop.result(timeout=3).endswith(name)


def test_failed_encoder_is_cleared_and_next_recording_can_start(worker, monkeypatch):
    encoder_started = threading.Event()
    exit_codes = iter([1, 0])

    def open_encoder(*args, **kwargs):
        worker._ffmpeg = Mock(poll=lambda: None, returncode=next(exit_codes))
        encoder_started.set()

    def finalize(path, **kwargs):
        worker._close_ffmpeg()
        return path

    monkeypatch.setattr(worker, "_open_ffmpeg", open_encoder)
    monkeypatch.setattr(worker, "_finalize_recording", finalize)

    first = worker.start_recording()
    assert encoder_started.wait(3)
    with pytest.raises(RuntimeError, match="ffmpeg exited with code 1"):
        worker.stop_recording()
    assert worker._ffmpeg is None

    second = worker.start_recording()
    assert second != first
    assert worker.stop_recording().endswith(second)


def test_camera_error_does_not_kill_worker(worker, monkeypatch):
    camera_read = threading.Event()

    def read_frame():
        camera_read.set()
        raise RuntimeError("camera disconnected")

    monkeypatch.setattr(worker, "_get_latest_video_frame", read_frame)
    monkeypatch.setattr(worker, "_open_ffmpeg", lambda *a, **kw: setattr(
        worker, "_ffmpeg", Mock(poll=lambda: None, returncode=0),
    ))
    worker.start_recording()
    assert camera_read.wait(3)
    try:
        assert worker.stop_recording() == ""
    except RuntimeError as exc:
        assert str(exc) == "camera disconnected"
    assert worker._thread.is_alive()
    assert worker._ffmpeg is None
    assert not worker.status().recording


def test_mux_timeout_keeps_partial_output_private(worker, tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    staging.mkdir()
    video = staging / "video.mp4"
    video.write_bytes(b"x" * 1024)
    (staging / "audio_in.wav").write_bytes(b"x" * 45)
    worker._rec_dir = str(staging)
    worker._tmp_video_path = str(video)
    output = tmp_path / "published.mp4"

    def timeout(cmd, *, capture_output, timeout):
        assert capture_output and timeout > 0
        (staging / "final.mp4").write_bytes(b"partial")
        assert cmd[-1] == str(staging / "final.mp4")
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(recorder.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        worker._finalize_recording(str(output), started_at=0)
    assert not output.exists()
