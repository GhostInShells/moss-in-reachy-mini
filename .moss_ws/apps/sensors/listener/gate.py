"""麦克风闸门 — 三态状态机 + 全局热键(mic-key-retirement 后控制 deliberate 标签)。

deliberate-speech-model 后: 闸门从 audio_capture 进程移入 listener 进程,
gate.is_open 决定 HearingSignal.deliberate 标签而非截断 PCM。
PCM 持续流, ASR 持续跑, gate 关时 utterance 标 deliberate=false 进 side-buffer。
MicKeyTopic 跨进程广播完全退役 —— 闸门只是 listener 进程内的状态机。

三态:

    passive ── open_key ──> active(常开) ── ptt_press ──> ptt_active
      ^                       |                              |
      └── mute_key / ptt_release(打穿常开, 有意设计) ──────┘

初始态由 listener.yml `deliberate_mode` 声明(ptt=passive / always_open=active),
不做运行时推断。

键位(07-14 落定小键盘路径, 2026-07-19 用户改键 ctrl+o/p → F1/F2):

    F1         -> 常开          page_up   -> 常开 (无线小键盘绑定)
    F2         -> 静音          page_down -> 静音 (无线小键盘绑定)
    右 Option / 右方向键 -> 长按说话 PTT (按下开, 松开必静音, 不管麦是谁打开的)

    注: MacBook 内置键盘 F1/F2 默认是亮度键, 需按住 fn 或在系统设置开
    "将 F1、F2 等键用作标准功能键"; 外接键盘无此问题。
    PTT 支持右 Option 和右方向键: 右 Option 是低频修饰键不易误触;
    右方向键单手操作便利, 适合移动场景。

macOS 需给宿主终端 App "输入监控"权限(系统设置→隐私与安全性→输入监控)。
权限随本次迁移从 audio_capture 进程转到 listener 进程, 需重新授权一次;
无权限时热键静默失效, stdin o/m 仍可驱动闸门(优雅降级)。
"""
import asyncio
import sys
from typing import Callable

__all__ = ["MicGate"]

# 状态常量。闸门开 ⟺ 状态 != passive。
passive = "passive"
active = "active"       # 常开: 保持到下一次 mute
ptt_active = "ptt_active"  # 按住说话: 松开必静音


class MicGate:
    """三态状态机 + 闸门布尔量(deliberate 标签控制, listener 进程内)。

    `is_open` 被 listener 主循环每 utterance 周期读取(deliberate 标签:
    关时 HearingSignal.deliberate=false) —— bool 赋值/读取 GIL 原子, 无锁。
    状态迁移只发生在 asyncio 侧(apply), 无并发写。

    封装 pynput 热键、stdin 控制台输入、事件同步、边沿回调, 调用方只看到:
        gate = MicGate(logger, initial_open=...)
        await gate.start()
        await gate.wait_open()
        gate.on_close(lambda: abort_event.set())
        await gate.stop()
    """

    def __init__(self, logger, *, initial_open: bool):
        self._logger = logger
        self._state = active if initial_open else passive
        self._open = initial_open
        self._open_event = asyncio.Event()
        self._close_event = asyncio.Event()
        if initial_open:
            self._open_event.set()
        else:
            self._close_event.set()
        self._cmd_queue: asyncio.Queue[str] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []
        self._hotkey_listeners: list = []
        self._on_close_cb: Callable[[], None] | None = None

    # -- 状态机(向后兼容, 测试直接调用) --

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def state(self) -> str:
        return self._state

    def apply(self, cmd: str) -> None:
        """施加输入: open_key / mute_key / ptt_press / ptt_release。

        真值表见模块 docstring。调用方也可通过 start() 让热键/stdin 间接触发。
        """
        old = self._state
        if cmd == "open_key":
            self._state = active
        elif cmd == "mute_key":
            self._state = passive
        elif cmd == "ptt_press":
            self._state = ptt_active
        elif cmd == "ptt_release":
            self._state = passive
        else:
            self._logger.warning("[mic_gate] unknown command %r ignored", cmd)
            return

        self._open = self._state != passive
        if self._state != old:
            self._logger.info(
                "[mic_gate] %s --%s--> %s (gate %s)",
                old, cmd, self._state, "open" if self._open else "closed",
            )

    # -- 封装 API(替代 main.py 的手工接线) --

    async def start(self) -> None:
        """启动热键监听 + stdin reader + 内部状态机 task。"""
        loop = asyncio.get_running_loop()

        def _emit(cmd: str) -> None:
            loop.call_soon_threadsafe(self._cmd_queue.put_nowait, cmd)

        async def _gate_loop() -> None:
            while True:
                cmd = await self._cmd_queue.get()
                was_open = self._open
                self.apply(cmd)
                if self._open != was_open:
                    if self._open:
                        self._open_event.set()
                        self._close_event.clear()
                    else:
                        self._close_event.set()
                        self._open_event.clear()
                        if self._on_close_cb is not None:
                            self._on_close_cb()

        self._hotkey_listeners = start_hotkeys(_emit, self._logger)
        self._tasks = [
            asyncio.create_task(_gate_loop()),
            asyncio.create_task(run_stdin_reader(_emit, self._logger)),
        ]

    async def wait_open(self) -> None:
        """阻塞直到闸门开启。"""
        await self._open_event.wait()

    async def wait_closed(self) -> None:
        """阻塞直到闸门关闭。"""
        await self._close_event.wait()

    def on_close(self, cb: Callable[[], None] | None) -> None:
        """注册(或清除)关闸边沿回调。再次调用替换前一次注册。"""
        self._on_close_cb = cb

    def stop(self) -> None:
        """取消所有内部 task + 停止热键监听。"""
        for task in self._tasks:
            task.cancel()
        for listener in self._hotkey_listeners:
            listener.stop()


def start_hotkeys(emit: Callable[[str], None], logger) -> list:
    """启动 pynput 全局热键监听。返回 listener 列表(失败返回空, 仅 stdin 可用)。

    单一原生 Listener 同时管切换键(F1/F2/page_up/page_down, 只有 press 语义)和
    PTT(右方向键, 需要 press/release 成对)。GlobalHotKeys 在 pynput 1.8.1 的
    macOS 后端与特殊键的 _on_press 签名不兼容(缺 injected 参数)已弃用。
    """
    try:
        from pynput import keyboard

        # 切换键: F1/page_up=常开, F2/page_down=静音。不区分左右修饰键。
        _TOGGLE_KEYS = {
            keyboard.Key.f1: "open_key",
            keyboard.Key.f2: "mute_key",
            keyboard.Key.page_up: "open_key",
            keyboard.Key.page_down: "mute_key",
        }

        ptt_down = False

        def _on_press(key):
            nonlocal ptt_down
            cmd = _TOGGLE_KEYS.get(key)
            if cmd is not None:
                emit(cmd)
                return
            if key in (keyboard.Key.alt_r, keyboard.Key.right) and not ptt_down:
                ptt_down = True
                emit("ptt_press")

        def _on_release(key):
            nonlocal ptt_down
            if key in (keyboard.Key.alt_r, keyboard.Key.right) and ptt_down:
                ptt_down = False
                emit("ptt_release")

        listener = keyboard.Listener(on_press=_on_press, on_release=_on_release)
        listener.start()
        logger.info(
            "[mic_gate] global hotkeys active: F1/page_up=attentive, "
            "F2/page_down=passive, hold right-Option/right-arrow=PTT"
        )
        return [listener]
    except Exception:
        logger.exception(
            "[mic_gate] global hotkeys unavailable — macOS 需给宿主终端 App "
            "输入监控权限(系统设置→隐私与安全性→输入监控)。权限已随闸门迁移从 "
            "audio_capture 进程转到 listener 进程, 需重新授权一次。"
            "无热键时 stdin o/m 仍可驱动闸门。"
        )
        return []


async def run_stdin_reader(emit: Callable[[str], None], logger) -> None:
    """前台调试入口(moss apps test): o=常开, m=静音。

    EOF(app manager 下无 TTY)静默返回, 热键继续工作。不提供 quit ——
    停进程走 app manager, 不该从键盘杀掉整个采集进程。
    """
    while True:
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            logger.info("[mic_gate] stdin closed (hotkeys still active)")
            return
        cmd = line.strip().lower()
        if cmd in ("o", "open"):
            emit("open_key")
        elif cmd in ("m", "mute"):
            emit("mute_key")
        elif cmd:
            print("o=常开 m=静音 (PTT 用右 Option / 右方向键)", file=sys.stderr)
