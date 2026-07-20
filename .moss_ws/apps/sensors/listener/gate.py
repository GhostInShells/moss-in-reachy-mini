"""麦克风闸门 — 三态状态机 + 全局热键(mic-key-retirement 后纯化为软件静音闸门)。

mic-key-retirement 后: 闸门从 audio_capture 进程移入 listener 进程(软件静音:
gate 关时 listener 不消费 PCM, audio_capture 持续发流)。MicKeyTopic 跨进程
广播完全退役 —— 闸门只是 listener 进程内的状态机, 不再发布任何 topic。

三态:

    MUTED ── open_key ──> OPEN(常开) ── ptt_press ──> PTT_OPEN
      ^                     |                            |
      └── mute_key / ptt_release(打穿常开, 有意设计) ────┘

初始态由 hearing/listener.yml `mic_mode` 声明(ptt=MUTED / always_open=OPEN),
不做运行时推断。

键位(07-14 落定小键盘路径, 2026-07-19 用户改键 ctrl+o/p → F1/F2):

    F1         -> 常开          page_up   -> 常开 (无线小键盘绑定)
    F2         -> 静音          page_down -> 静音 (无线小键盘绑定)
    右 Option  -> 长按说话 PTT (按下开, 松开必静音, 不管麦是谁打开的)

    注: MacBook 内置键盘 F1/F2 默认是亮度键, 需按住 fn 或在系统设置开
    "将 F1、F2 等键用作标准功能键"; 外接键盘无此问题。
    PTT 特意选**右** Option: 左 Option 是高频修饰键(option+方向词跳/特殊
    字符输入), 全局监听下会被日常打字误触; 右 Option 几乎无人日常使用,
    才配当专用 PTT 键。

macOS 需给宿主终端 App "输入监控"权限(系统设置→隐私与安全性→输入监控)。
权限随本次迁移从 audio_capture 进程转到 listener 进程, 需重新授权一次;
无权限时热键静默失效, stdin o/m 仍可驱动闸门(优雅降级)。
"""
import asyncio
import sys
from typing import Callable

__all__ = ["MicGate", "start_hotkeys", "run_stdin_reader"]

# 状态常量。闸门开 ⟺ 状态 != MUTED。
MUTED = "muted"
OPEN = "open"          # 常开: 保持到下一次 mute
PTT_OPEN = "ptt_open"  # 按住说话: 松开必静音


class MicGate:
    """三态状态机 + 闸门布尔量(软件静音, listener 进程内)。

    `is_open` 被 listener 主循环每 utterance 周期读取(软件静音: 关时
    不消费 PCM) —— bool 赋值/读取 GIL 原子, 无锁。状态迁移只发生在
    asyncio 侧(apply), 无并发写。

    mic-key-retirement 后不再发布 MicKeyTopic: 边沿检测由调用方(listener
    的 _gate_loop)在 apply 前后对比 is_open 自行完成, 触发 gate_open_event
    / gate_close_event。
    """

    def __init__(self, logger, *, initial_open: bool):
        self._logger = logger
        self._state = OPEN if initial_open else MUTED
        self._open = initial_open

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def state(self) -> str:
        return self._state

    def apply(self, cmd: str) -> None:
        """施加输入: open_key / mute_key / ptt_press / ptt_release。

        真值表见模块 docstring。
        """
        old = self._state
        if cmd == "open_key":
            self._state = OPEN
        elif cmd == "mute_key":
            self._state = MUTED
        elif cmd == "ptt_press":
            self._state = PTT_OPEN
        elif cmd == "ptt_release":
            # 打穿常开: 松开就是静音, 不管麦是谁打开的(顺带当快速关麦)。
            # MUTED 态收到 release 是防御分支(去重失效时), 原地不动。
            self._state = MUTED
        else:
            self._logger.warning("[mic_gate] unknown command %r ignored", cmd)
            return

        self._open = self._state != MUTED
        if self._state != old:
            self._logger.info(
                "[mic_gate] %s --%s--> %s (gate %s)",
                old, cmd, self._state, "open" if self._open else "closed",
            )


def start_hotkeys(emit: Callable[[str], None], logger) -> list:
    """启动 pynput 全局热键监听。返回 listener 列表(失败返回空, 仅 stdin 可用)。

    两个监听并存: GlobalHotKeys 管切换键(只有 press 语义), 原生 Listener 管
    PTT(需要 press/release 成对)。同进程两个 event tap, 共享同一份输入监控权限。
    """
    try:
        from pynput import keyboard

        hotkeys = keyboard.GlobalHotKeys({
            "<f1>": lambda: emit("open_key"),
            "<f2>": lambda: emit("mute_key"),
            "<page_up>": lambda: emit("open_key"),
            "<page_down>": lambda: emit("mute_key"),
        })
        hotkeys.start()

        # PTT: 长按右 Option 说话。修饰键无系统连发, ptt_down 只是防御性去重
        # (个别输入法/远程桌面会伪造重复 press)。
        ptt_down = False

        def _on_press(key):
            nonlocal ptt_down
            if key == keyboard.Key.alt_r and not ptt_down:
                ptt_down = True
                emit("ptt_press")

        def _on_release(key):
            nonlocal ptt_down
            if key == keyboard.Key.alt_r and ptt_down:
                ptt_down = False
                emit("ptt_release")

        ptt = keyboard.Listener(on_press=_on_press, on_release=_on_release)
        ptt.start()
        logger.info(
            "[mic_gate] global hotkeys active: F1/page_up=常开, "
            "F2/page_down=静音, hold right-Option=PTT"
        )
        return [hotkeys, ptt]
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
            print("o=常开 m=静音 (PTT 用右 Option 实体键)", file=sys.stderr)
