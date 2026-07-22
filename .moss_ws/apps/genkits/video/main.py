"""text_to_video — MOSS App for generating videos from text/image prompts.

Panel: 生成任务进度页 + SSE at http://127.0.0.1:20884/ (see panel.html),
经 home layout 的 genvideo pane(kind=panel, tier=float) iframe 内嵌。
端口纪律:20880 resource_server、20881 reminder、20882 email、20883 genimg、20884 genvideo 已占。
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from framework.apps.panel_server import PanelServer
from ghoshell_moss import Matrix
from ghoshell_moss.core.blueprint.channel_builder import (
    new_channel,
    CommandUtil,
)
from ghoshell_moss.core.blueprint.mindflow import Signal, Priority, InputSignal
from ghoshell_moss.message import Message

from video_generator import (
    VideoGenerator,
    VideoGenerationResult,
    VideoGenerationStatus,
    DoubaoVideoGeneratorProvider,
)

# Load .env from .moss_ws root
load_dotenv()

_PANEL_PORT = 20884
_PANEL_TASK_CAP = 20

chan = new_channel(
    name="text_to_video",
    description="文生视频/图生视频:用文字 prompt 生成视频(text-to-video/image-to-video)。"
    "支持参考图片、参考视频、参考音频。返回 task_id，完成后通过 Signal 通知 Ghost。",
)


@chan.build.instruction
def prompt_guide() -> str:
    return (Path(__file__).parent / "prompt_guide.md").read_text(encoding="utf-8")


async def emit_generation_signal(result: VideoGenerationResult) -> None:
    """根据 GenerationResult 统一构造并发送 Signal。"""
    if result.status == VideoGenerationStatus.COMPLETED:
        priority = Priority.NOTICE
        description = f"视频已生成: {result.prompt[:50]}"
        hint = (
            f"tag={result.tag or 'N/A'}, locator={result.locator}\n"
            f"{result.duration}s {result.resolution} {result.ratio}"
            f"{' (含音频)' if result.generate_audio else ''}"
        )
    else:
        priority = Priority.ERROR
        description = f"视频生成失败: {result.prompt[:50]}"
        hint = (
            f"视频生成失败（{result.error}）。"
            f"tag={result.tag or 'N/A'}，请检查后重试。"
        )

    async def _closure() -> Signal:
        return InputSignal().to_signal(
            priority=priority,
            description=description,
            hint=hint,
        )

    await CommandUtil.create_signal_task(closure=_closure)


@chan.build.command(
    name="generate",
    doc="Generate a video from a text prompt (and optionally reference images/videos/audio). "
    "Returns a task_id immediately. When finished, Ghost receives a Signal with the locator "
    "(local-webm://...) for playback. "
    "tag is an opaque identifier returned as-is in the channel status, "
    "not interpreted by the generator.",
    timeout=600.0,
    blocking=False,
)
async def generate(
    prompt: str,
    tag: str = "",
    reference_images: str = "",
    reference_videos: str = "",
    reference_audios: str = "",
    resolution: str = "720p",
    ratio: str = "16:9",
    duration: int = 5,
    generate_audio: bool = True,
) -> str | None:
    """Generate video and return task_id.

    :param prompt: Text description of the video.
    :param tag: Opaque identifier, stored and reported back without interpretation.
    :param reference_images: Comma-separated image URLs for reference.
    :param reference_videos: Comma-separated video URLs for reference.
    :param reference_audios: Comma-separated audio URLs for reference.
    :param resolution: 480p / 720p / 1080p / 4k
    :param ratio: 16:9 / 9:16 / 1:1 / 4:3 / 3:4 / 21:9 / adaptive
    :param duration: Video duration in seconds (4-15, or -1 for auto).
    :param generate_audio: Whether to generate synchronized audio.
    :return: task_id string，失败时返回 None（错误信息通过 Signal 传递）。
    """

    def _split(urls: str) -> list[str]:
        return [u.strip() for u in urls.split(",") if u.strip()]

    generator = CommandUtil.force_get_contract(VideoGenerator)
    task_id = await generator.generate(
        prompt=prompt,
        tag=tag,
        reference_images=_split(reference_images),
        reference_videos=_split(reference_videos),
        reference_audios=_split(reference_audios),
        resolution=resolution,
        ratio=ratio,
        duration=duration,
        generate_audio=generate_audio,
    )

    # 注册轮询完成后的回调：发 Signal
    async def _watch_completion() -> None:
        """每隔一个 poll interval 检查状态，终态时发 Signal。"""
        while True:
            await asyncio_sleep(3)
            state = generator.get_state()
            if task_id not in state:
                return
            result = state[task_id]
            if result.status in (
                VideoGenerationStatus.COMPLETED,
                VideoGenerationStatus.FAILED,
            ):
                await emit_generation_signal(result)
                return

    import asyncio
    asyncio.create_task(_watch_completion())

    return task_id


async def asyncio_sleep(seconds: float) -> None:
    import asyncio
    await asyncio.sleep(seconds)


@chan.build.context_messages
async def channel_context() -> list[Message]:
    """向 Ghost 描述 channel 当前状态（动态）。"""
    messages: list[Message] = []

    messages.append(
        Message.new().with_content(
            "text_to_video channel(文生视频/图生视频):"
            "使用 generate(prompt, tag, ...) 生成视频。\n"
            "返回值:task_id 字符串，完成后 Signal 通知携带 locator。\n"
            "locator 格式:local-webm://workspace-assets/{id}\n"
            "支持参数:reference_images(逗号分隔URL)、reference_videos(逗号分隔URL)、"
            "reference_audios(逗号分隔URL)、resolution(480p/720p/1080p/4k)、"
            "ratio(16:9/9:16/1:1/4:3/3:4/21:9/adaptive)、duration(4-15s 或 -1 智能)、"
            "generate_audio(bool)\n"
        )
    )

    try:
        generator = CommandUtil.force_get_contract(VideoGenerator)
        state = generator.get_state()

        if state:
            pending: list[dict] = []
            running: list[dict] = []
            completed: list[dict] = []
            failed: list[dict] = []
            for _, result in state.items():
                entry = {
                    "tag": result.tag,
                    "prompt": result.prompt[:80],
                    "locator": result.locator or "",
                    "error": result.error or "",
                    "duration": result.duration,
                    "resolution": result.resolution,
                }
                if result.status == VideoGenerationStatus.COMPLETED:
                    completed.append(entry)
                elif result.status == VideoGenerationStatus.FAILED:
                    failed.append(entry)
                elif result.status == VideoGenerationStatus.RUNNING:
                    running.append(entry)
                else:
                    pending.append(entry)

            status_lines = [
                f"当前会话生成状态：pending={len(pending)} running={len(running)} "
                f"completed={len(completed)} failed={len(failed)}"
            ]
            for entry in completed:
                status_lines.append(
                    f"  ✓ tag={entry['tag'] or '-'} prompt='{entry['prompt']}' "
                    f"locator={entry['locator']}"
                )
            for entry in running:
                status_lines.append(
                    f"  ○ tag={entry['tag'] or '-'} prompt='{entry['prompt']}' "
                    f"({entry['duration']}s {entry['resolution']}) (生成中...)"
                )
            for entry in pending:
                status_lines.append(
                    f"  ◌ tag={entry['tag'] or '-'} prompt='{entry['prompt']}' (排队中...)"
                )
            for entry in failed:
                status_lines.append(
                    f"  ✗ tag={entry['tag'] or '-'} prompt='{entry['prompt']}' "
                    f"error={entry['error']}"
                )
            messages.append(Message.new().with_content("\n".join(status_lines)))
        else:
            messages.append(Message.new().with_content("当前无正在生成的任务。"))
    except KeyError:
        messages.append(
            Message.new().with_content("VideoGenerator 未注册 — 请检查 API key 配置。")
        )

    return messages


async def main(_matrix: Matrix) -> None:
    """Connect this channel to the Matrix network.

    Register VideoGenerator IoC Provider based on available API keys.
    Uses VOLCENGINE_API_KEY for Doubao Seedance 2.0.
    """
    if os.getenv("VOLCENGINE_API_KEY"):
        _matrix.container.register(DoubaoVideoGeneratorProvider())

    # ── 进度面板(home 经 genvideo pane iframe 内嵌;设施见 framework.apps.panel_server)──
    def _snapshot() -> dict:
        generator = _matrix.container.fetch(VideoGenerator)
        state = generator.get_state() if generator else {}
        tasks = [
            {
                "id": task_id,
                "tag": r.tag,
                "prompt": r.prompt,
                "status": r.status.value,
                "error": r.error or "",
                "resolution": r.resolution,
                "ratio": r.ratio,
                "duration": r.duration,
                "generate_audio": r.generate_audio,
                "created_at": r.created_at,
                "finished_at": r.finished_at,
            }
            for task_id, r in state.items()
        ]
        tasks.sort(key=lambda t: t["created_at"], reverse=True)
        return {"server_time": time.time(), "tasks": tasks[:_PANEL_TASK_CAP]}

    panel = PanelServer(
        name="genvideo",
        port=_PANEL_PORT,
        html=Path(__file__).parent / "panel.html",
        snapshot=_snapshot,
    )
    await panel.start()

    try:
        await _matrix.provide_channel(chan)
    finally:
        await panel.cleanup()


if __name__ == "__main__":
    matrix = Matrix.discover()
    matrix.run(main)
