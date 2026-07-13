"""私有麦按键事件发布者 — 契约② stub。

真机形态是翻页笔双键 HID(一键 mic_open、一键 mic_mute); 硬件到位前用本 stub
驱动 primary listener 的逻辑静音闸门。两种触发方式并存:

1. **全局热键**(默认开, pynput 系统级捕获, 焦点在任何窗口都生效——
   在 GhostTUI 终端里直接按即可):
       ctrl+o     -> mic_open      page_up   -> mic_open (翻页笔上键)
       ctrl+p     -> mic_mute      page_down -> mic_mute (翻页笔下键)
   macOS 需给终端 App "输入监控"权限(系统设置→隐私与安全性→输入监控),
   无权限时监听静默无效, 退回 stdin。
   注意不用 ctrl+m: 终端里 ctrl+m 就是回车, 会误触 TUI 提交。
   MIC_KEY_HOTKEYS=0 关闭热键只留 stdin。
2. **stdin**(前台 `moss apps test sensors/mic_key` 时): o=open, m=mute, q=quit。

翻页笔到手后本 stub 即真机发布者(page_up/page_down 已接), source 字段改报 hid。
"""
import asyncio
import os
import sys

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import unique_id

from framework.audio import MicKeyTopic


def _start_hotkeys(emit, logger) -> object | None:
    """启动 pynput 全局热键监听。返回 listener(失败返回 None, 仅 stdin 可用)。"""
    if os.environ.get("MIC_KEY_HOTKEYS", "1") == "0":
        return None
    try:
        from pynput import keyboard

        listener = keyboard.GlobalHotKeys({
            "<ctrl>+o": lambda: emit("open"),
            "<ctrl>+p": lambda: emit("mute"),
            "<page_up>": lambda: emit("open"),
            "<page_down>": lambda: emit("mute"),
        })
        listener.start()
        logger.info(
            "[mic_key] global hotkeys active: ctrl+o/page_up=mic_open, "
            "ctrl+p/page_down=mic_mute (macOS 需输入监控权限)"
        )
        return listener
    except Exception:
        logger.exception("[mic_key] global hotkeys unavailable — stdin only")
        return None


async def main(matrix: Matrix) -> None:
    logger = matrix.logger
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[str] = asyncio.Queue()

    def emit(cmd: str) -> None:
        # pynput 回调在自己的线程里, 必须线程安全地投递回事件循环。
        loop.call_soon_threadsafe(events.put_nowait, cmd)

    hotkey_listener = _start_hotkeys(emit, logger)

    async def _stdin_reader() -> None:
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:  # EOF(后台运行无 TTY): 不退出, 热键仍在工作
                logger.info("[mic_key] stdin closed (hotkeys still active)")
                return
            cmd = line.strip().lower()
            if cmd in ("o", "open"):
                emit("open")
            elif cmd in ("m", "mute"):
                emit("mute")
            elif cmd in ("q", "quit"):
                emit("quit")
            elif cmd:
                print("o=mic_open m=mic_mute q=quit", file=sys.stderr)

    stdin_task = asyncio.create_task(_stdin_reader())
    logger.info("[mic_key] stub publisher started — stdin: o/m/q; hotkeys: ctrl+o / ctrl+p")

    turn_id = ""
    try:
        while True:
            cmd = await events.get()
            if cmd == "quit":
                logger.info("[mic_key] quit")
                return
            if cmd == "open":
                turn_id = unique_id()
                topic = MicKeyTopic(event="mic_open", source="stub", turn_id=turn_id)
            else:
                topic = MicKeyTopic(event="mic_mute", source="stub", turn_id=turn_id)
                turn_id = ""
            matrix.session.topics.pub(topic)
            logger.info("[mic_key] published %s (turn_id=%s)", topic.event, topic.turn_id or "-")
            print(f"-> {topic.event} turn_id={topic.turn_id or '-'}")
    finally:
        stdin_task.cancel()
        if hotkey_listener is not None:
            hotkey_listener.stop()


if __name__ == "__main__":
    Matrix.discover().run(main)
