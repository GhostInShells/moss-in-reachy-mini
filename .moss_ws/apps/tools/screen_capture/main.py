"""Screen Capture App — 每轮 think 通过 mss 抓全屏。

按需截图：context_messages 被调用时才抓，Ghost 每轮看到的都是最新画面，
没人看时零开销。走 mss 直读 OS 屏幕缓冲——不经 Qt/webview 层，
QWebEngineView 的 GPU 合成内容也能抓到（grabWindow 抓不到）。

迁移自 MOSShell tools/screen_capture。
"""
from __future__ import annotations

import asyncio

import mss
from PIL import Image

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.channel_builder import (
    new_channel,
    Message,
)

# 注入前缩到该宽度：全分辨率 Retina 截图 base64 后体积过兆，缩图后不到十分之一
_MAX_WIDTH = 1280

channel = new_channel(
    name="screen_capture",
    description=(
        "Screen capture via mss — captures the current screen on each think cycle. "
        "Ghost sees the latest screenshot via context_messages. "
        "IMPORTANT: The screenshot is ALREADY injected into your context every round — "
        "you can see the screen without calling anything. Do NOT call exec or any capture "
        "command to get a screenshot; you already have it."
    ),
)

_active_monitor: int = 0


def _get_physical_monitors(all_monitors: list) -> tuple[list[dict], list[int]]:
    """剔除虚拟合并屏（macOS monitor 0），返回物理显示器及其原始索引。"""
    if len(all_monitors) <= 1:
        return list(all_monitors), list(range(len(all_monitors)))

    # 算 monitors 1..n 的包围盒，monitor 0 与之完全重合则为 macOS 虚拟合并屏
    rest = all_monitors[1:]
    min_left = min(m["left"] for m in rest)
    min_top = min(m["top"] for m in rest)
    max_right = max(m["left"] + m["width"] for m in rest)
    max_bottom = max(m["top"] + m["height"] for m in rest)
    combined_w = max_right - min_left
    combined_h = max_bottom - min_top

    m0 = all_monitors[0]
    if (m0["left"] == min_left and m0["top"] == min_top
            and m0["width"] == combined_w and m0["height"] == combined_h):
        return rest, list(range(1, len(all_monitors)))

    return list(all_monitors), list(range(len(all_monitors)))


@channel.build.context_messages
async def context() -> list:
    """抓当前屏幕，连同显示器信息注入 Ghost 上下文。"""
    img, monitors_text = await _capture_with_info(_active_monitor)
    if img is not None:
        return [
            Message.new().with_content(
                f"[screen_capture] Monitor {_active_monitor} ({img.size[0]}x{img.size[1]})"
            ),
            Message.new().with_content(monitors_text),
            Message.new().with_content(img),
        ]
    return [
        Message.new().with_content(
            "[screen_capture] Failed to capture screen."
        )
    ]


async def _capture_with_info(monitor_index: int) -> tuple[Image.Image | None, str]:
    """一次 mss 会话内完成截图 + 显示器列表。"""

    def _grab():
        with mss.mss() as sct:
            physical, _orig_indices = _get_physical_monitors(sct.monitors)
            lines = []
            for i, m in enumerate(physical):
                lines.append(f"  [{i}] {m['width']}x{m['height']} at ({m['left']},{m['top']})")
            monitors_text = "[screen_capture] Available monitors:\n" + "\n".join(lines)

            if monitor_index >= len(physical):
                return None, monitors_text
            mon = physical[monitor_index]
            sct_img = sct.grab(mon)
            img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
            if img.width > _MAX_WIDTH:
                ratio = _MAX_WIDTH / img.width
                img = img.resize(
                    (_MAX_WIDTH, int(img.height * ratio)), Image.LANCZOS
                )
            return img, monitors_text

    return await asyncio.to_thread(_grab)


async def main(matrix: Matrix):
    matrix.logger.info("screen_capture started")
    await matrix.provide_channel(channel)

    quit_event = asyncio.Event()
    try:
        await quit_event.wait()
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    Matrix.discover().run(main)
