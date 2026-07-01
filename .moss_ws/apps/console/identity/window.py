"""pywebview 窗口子进程 —— 独占进程主线程跑 Cocoa loop,只负责显示本地 URL。

拆成独立进程是为了规避「pywebview 必须主线程」与 Matrix 事件循环占用主线程的冲突。
由 main.py 用 subprocess spawn,argv[1] 传 URL。窗口关闭 → 进程退出 → main 感知后收尾。

无边框(frameless)沉浸窗口:去掉系统标题栏,前端自绘窗口控件。关闭/最小化通过
js_api 暴露给前端调用;顶栏用 CSS class `pywebview-drag-region` 拖动。
"""

import os
import sys
import threading
import time

import webview


def _watch_parent_death() -> None:
    """父进程(main.py)一旦消失就自杀,避免变成孤儿窗口。

    覆盖 main.py 来不及 terminate 的场景(SIGKILL / 崩溃):darwin 上父进程死后
    本进程被 reparent 到 launchd,getppid() 从原 pid 变成 1,以此判定父已退。
    纯显示进程,无状态可存,直接 os._exit 立即让窗口消失。
    """
    initial_ppid = os.getppid()
    while True:
        time.sleep(1.0)
        if os.getppid() != initial_ppid:
            os._exit(0)


class WindowApi:
    """暴露给前端的窗口控制(无边框下替代系统按钮)。"""

    def __init__(self) -> None:
        self._window: "webview.Window | None" = None

    def bind(self, window: "webview.Window") -> None:
        self._window = window

    def close(self) -> None:
        if self._window is not None:
            self._window.destroy()

    def minimize(self) -> None:
        if self._window is not None:
            self._window.minimize()


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:20780/"
    api = WindowApi()
    window = webview.create_window(
        "MOSS · Perception Field",
        url,
        width=1440,
        height=900,
        min_size=(1024, 680),
        background_color="#060512",
        frameless=True,
        easy_drag=False,
        js_api=api,
    )
    api.bind(window)
    threading.Thread(target=_watch_parent_death, name="parent-death-watch", daemon=True).start()
    webview.start()


if __name__ == "__main__":
    main()
