"""私有麦按键事件发布者 — 契约②。

真机形态 = 无线四键小键盘设快捷键(07-14 落定, 翻页笔 HID 直读方案撤销)——
pynput 全局热键即真机路径, 驱动 primary listener 的逻辑静音闸门。
默认静音(标准 PTT 语义): 静音态每 2s 心跳重发 mic_mute——单发一条会被
listener 启动竞态错过(TopicWindow 无回放), open 后停发。两种触发方式并存:

1. **全局热键**(默认开, pynput 系统级捕获, 焦点在任何窗口都生效——
   在 GhostTUI 终端里直接按即可):
       ctrl+o     -> mic_open      page_up   -> mic_open (保留绑定)
       ctrl+p     -> mic_mute      page_down -> mic_mute (保留绑定)
   macOS 需给终端 App "输入监控"权限(系统设置→隐私与安全性→输入监控),
   无权限时监听静默无效, 退回 stdin。
   注意不用 ctrl+m: 终端里 ctrl+m 就是回车, 会误触 TUI 提交。
   MIC_KEY_HOTKEYS=0 关闭热键只留 stdin。
2. **stdin**(前台 `moss apps test sensors/mic_key` 时): o=open, m=mute, q=quit。

source 字段统一报 stub 不改(下游只认 event 不认 source)。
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

    # 默认态 = 启动即静音(标准 PTT 语义, 07-14 定)。单发一条有启动竞态:
    # TopicWindow 是活订阅无回放, listener(加载 ECAPA, 启动慢)订阅建立在
    # 发布之后就永久错过 → 空窗口=恒开, 首句裸奔。改为**静音态心跳**:
    # 静音期间每 2s 重发 mic_mute(闸门只看最新一条, 幂等), open 后停发——
    # open 不心跳, 其 ts 是 T2-5 onset 锚点, 重发会污染。心跳顺带覆盖
    # listener 中途重启(重启落在开麦态 = 空窗口 = 开, 语义本就一致)。
    muted = True

    async def _mute_heartbeat() -> None:
        while True:
            if muted:
                matrix.session.topics.pub(
                    MicKeyTopic(event="mic_mute", source="stub", turn_id="")
                )
            await asyncio.sleep(2.0)

    heartbeat_task = asyncio.create_task(_mute_heartbeat())
    logger.info("[mic_key] mic starts muted (mute heartbeat every 2s) — press open key to talk")

    turn_id = ""
    try:
        while True:
            cmd = await events.get()
            if cmd == "quit":
                logger.info("[mic_key] quit")
                return
            if cmd == "open":
                muted = False
                turn_id = unique_id()
                topic = MicKeyTopic(event="mic_open", source="stub", turn_id=turn_id)
            else:
                muted = True
                topic = MicKeyTopic(event="mic_mute", source="stub", turn_id=turn_id)
                turn_id = ""
            matrix.session.topics.pub(topic)
            logger.info("[mic_key] published %s (turn_id=%s)", topic.event, topic.turn_id or "-")
            print(f"-> {topic.event} turn_id={topic.turn_id or '-'}")
    finally:
        stdin_task.cancel()
        heartbeat_task.cancel()
        if hotkey_listener is not None:
            hotkey_listener.stop()


if __name__ == "__main__":
    Matrix.discover().run(main)
