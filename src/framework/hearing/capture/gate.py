"""麦克风源头闸门 — 三态状态机 + 全局热键(阶段2 自 audio_capture app 平移入 hearing/capture)。

契约② 闸门前移(mic-gate-at-source): 按键与丢 PCM 同进程一个内存变量, 无跨进程
消息依赖 —— listener 何时启动/重启无所谓, 静音心跳(手搓 retained message)与
"空窗口=恒开"歧义一并废除。静音 = 不发 audio/pcm/primary, "静音态无音频进系统"
从下游君子协定变成物理事实。

三态(仅存在于本进程, 总线契约②仍只有 mic_open/mic_mute 边沿事件):

    MUTED ── open_key ──> OPEN(常开) ── ptt_press ──> PTT_OPEN
      ^                     |                            |
      └── mute_key / ptt_release(打穿常开, 有意设计) ────┘

初始态由 hearing/capture.yml `mic_mode` 声明(ptt=MUTED / always_open=OPEN),
不做运行时推断。启动不发初始事件 —— always_open 等价于"未部署按键"场景,
下游全部兼容空窗口; 也避免开机 ts 污染 T2-5 onset 锚点。

发布规则 = 闸门布尔边沿: 闭→开发 mic_open(新 turn_id), 开→闭发 mic_mute
(携当前 turn_id)。mic_open 的 ts 是 T2-5 onset 锚点, 只在边沿发一条, 不得重发。
turn_id 是"开麦窗口"的属性: OPEN 态按下 PTT 闸门未变边, 不发事件不换 turn_id。

键位(07-14 落定小键盘路径, 2026-07-19 用户改键 ctrl+o/p → F1/F2):

    F1         -> 常开          page_up   -> 常开 (无线小键盘绑定)
    F2         -> 静音          page_down -> 静音 (无线小键盘绑定)
    右 Option  -> 长按说话 PTT (按下开, 松开必静音, 不管麦是谁打开的)

    注: MacBook 内置键盘 F1/F2 默认是亮度键, 需按住 fn 或在系统设置开
    "将 F1、F2 等键用作标准功能键"; 外接键盘无此问题。
    PTT 特意选**右** Option: 左 Option 是高频修饰键(option+方向词跳/特殊
    字符输入), 全局监听下会被日常打字误触, 反复开关麦污染 turn_id 与
    T2-5 onset 锚点; 右 Option 几乎无人日常使用, 才配当专用 PTT 键。

macOS 需给宿主终端 App "输入监控"权限(系统设置→隐私与安全性→输入监控)。
权限随本次迁移从 mic_key 进程转到 audio_capture 进程, 需重新授权一次;
无权限时热键静默失效, stdin o/m 仍可驱动闸门(优雅降级, 无需开关——
原 hotkeys 配置开关 2026-07-19 用户裁决删除)。
"""
import asyncio
import sys
from typing import Callable

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import unique_id

from framework.audio import MicKeyTopic, RoleAudioTransport

__all__ = ["MicGate", "GatedRoleAudioTransport", "start_hotkeys", "run_stdin_reader"]

# 状态常量。闸门开 ⟺ 状态 != MUTED。
MUTED = "muted"
OPEN = "open"          # 常开: 保持到下一次 mute
PTT_OPEN = "ptt_open"  # 按住说话: 松开必静音


class MicGate:
    """三态状态机 + 闸门布尔量。

    `is_open` 被采集线程每帧读取(_GatedRoleAudioTransport.pub_pcm) —— bool
    赋值/读取 GIL 原子, 无锁。状态迁移只发生在 asyncio 侧(apply), 无并发写。
    """

    def __init__(self, publish: Callable[[MicKeyTopic], None], logger, *, initial_open: bool):
        # publish = 总线发布回调(装配方传 matrix.session.topics.pub)——
        # hearing 库代码不直接摸 Matrix, 进程装配留在 app 侧。
        self._publish = publish
        self._logger = logger
        self._state = OPEN if initial_open else MUTED
        self._open = initial_open
        self._turn_id = ""

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def state(self) -> str:
        return self._state

    def apply(self, cmd: str) -> None:
        """施加输入: open_key / mute_key / ptt_press / ptt_release。

        真值表见模块 docstring。发布规则 = 闸门布尔边沿, 与内部三态解耦。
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

        now_open = self._state != MUTED
        if now_open != self._open:
            self._publish_edge(now_open)
        self._open = now_open
        if self._state != old:
            self._logger.info(
                "[mic_gate] %s --%s--> %s (gate %s, turn_id=%s)",
                old, cmd, self._state, "open" if now_open else "closed",
                self._turn_id or "-",
            )

    def _publish_edge(self, opening: bool) -> None:
        # source 统一报 stub 不改(字段冻结, 下游只认 event 不认 source)。
        if opening:
            self._turn_id = unique_id()
            topic = MicKeyTopic(event="mic_open", source="stub", turn_id=self._turn_id)
        else:
            topic = MicKeyTopic(event="mic_mute", source="stub", turn_id=self._turn_id)
            self._turn_id = ""
        self._publish(topic)
        self._logger.info(
            "[mic_gate] published %s (turn_id=%s)", topic.event, topic.turn_id or "-"
        )


class GatedRoleAudioTransport(RoleAudioTransport):
    """primary 专用: PCM 发布前过麦克风闸门(原 audio_capture app 的 _GatedRoleAudioTransport)。

    pub_pcm 在采集线程逐帧调用 —— gate.is_open 是 GIL 原子 bool 读, 无锁。
    静音 = 帧在源头丢弃, 总线上零流量("静音态无音频进系统"是物理事实)。
    """

    def __init__(self, *, matrix: Matrix, role: str, gate: MicGate):
        super().__init__(matrix=matrix, role=role)
        self._gate = gate

    def pub_pcm(self, chunk: bytes) -> None:
        if self._gate.is_open:
            super().pub_pcm(chunk)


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
            "mic_key 进程转到 audio_capture 进程, 需重新授权一次。"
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
