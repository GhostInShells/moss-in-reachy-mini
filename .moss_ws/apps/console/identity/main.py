"""Identity Console —— identity 面板 + 音频波纹圆球 GUI(pywebview)。

进程/线程模型:
- 本进程(Matrix app):aiohttp server + 订阅总线 audio/pcm + identity/enroll 逻辑。
- 窗口子进程:纯 pywebview,独占其进程主线程跑 Cocoa loop,指向本地 aiohttp。

数据源全部现成:audio_capture 发布的 audio/pcm、runtime/identity 名册、enroll_voice
的 ECAPA 通路、以及 8088 vision_debug_server(前端 iframe 直嵌)。
"""

import asyncio
import logging
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

from aiohttp import web
from ghoshell_moss.contracts.audio import AudioCaptureConfig
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.topics.audio import SpeechTopic

from audio_bus import AudioBus
from enroll_service import EnrollService
from identity_store import IdentityStore
from server import build_app
from speech_bus import SpeechStore

_HERE = Path(__file__).resolve().parent
_WEB_DIR = _HERE / "web"

_PORT = int(os.environ.get("MOSS_CONSOLE_PORT", "20780"))


async def main(matrix: Matrix) -> None:
    logger = matrix.logger or logging.getLogger("console.identity")

    cfg = AudioCaptureConfig()
    bus = AudioBus(sample_rate=cfg.sample_rate, channels=cfg.channels)
    identity = IdentityStore(matrix.workspace)
    enroll = EnrollService(matrix.workspace, bus, matrix.session)
    speech = SpeechStore()

    # ECAPA 后台预热(慢),不阻塞界面拉起。
    threading.Thread(target=enroll.warmup, name="enroll-warmup", daemon=True).start()

    # 订阅总线音频(消费者,不启动采集)。回调在 Matrix 内部线程触发。
    unsub = matrix.session.sub_stream("audio/pcm", lambda s: bus.on_chunk(s.payload))
    logger.info("Subscribed to audio/pcm for orb waveform")

    # 订阅 listener 的 SpeechTopic(ASR 转写),推前端字幕。
    async def watch_speech() -> None:
        sub = matrix.session.topics.subscribe_model(SpeechTopic)
        async with sub:
            while True:
                try:
                    topic = await sub.poll_model()
                except Exception:
                    break
                speech.on_topic(topic)

    speech_task = asyncio.create_task(watch_speech())
    logger.info("Subscribed to SpeechTopic for ASR transcript")

    # 起 aiohttp。
    app = build_app(bus, identity, enroll, speech, _WEB_DIR)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", _PORT)
    await site.start()
    url = f"http://127.0.0.1:{_PORT}/"
    logger.info("Identity Console server on %s", url)

    # spawn 窗口子进程(pywebview 独占其主线程)。
    proc = subprocess.Popen([sys.executable, str(_HERE / "window.py"), url])
    logger.info("pywebview window spawned (pid=%s)", proc.pid)

    stop_event = asyncio.Event()

    # Circus 停 app / ghost 退出时发 SIGTERM;asyncio.run 默认不接管 SIGTERM,
    # 进程会被直接处置、跳过下面的 finally(不关窗口)。装 handler 转成优雅收尾,
    # 让 proc.terminate() 一定跑到,窗口随 ghost 一起退。
    loop = asyncio.get_running_loop()
    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(_sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass

    async def watch_window() -> None:
        await asyncio.to_thread(proc.wait)  # 窗口关闭 → app 退出
        logger.info("Window closed → shutting down console")
        stop_event.set()

    watcher = asyncio.create_task(watch_window())
    try:
        await stop_event.wait()
    except asyncio.CancelledError:
        pass
    finally:
        watcher.cancel()
        speech_task.cancel()
        try:
            unsub()
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        await runner.cleanup()
        logger.info("Identity Console stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
