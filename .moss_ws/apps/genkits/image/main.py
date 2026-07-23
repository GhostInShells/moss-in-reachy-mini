"""text_to_image — MOSS App for generating images from text prompts.

Panel: 生成任务进度页 + SSE at http://127.0.0.1:20883/ (see panel.html),
经 home layout 的 genimg pane(kind=panel, tier=float)iframe 内嵌。
端口纪律:20880 resource_server、20881 reminder、20882 email 已占。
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
from ghoshell_moss.core.blueprint.session import Session
from ghoshell_moss.core.concepts.topic import Topic
from ghoshell_moss.message import Message

from image_generator import (
    ImageGenerator,
    GenerationResult,
    GenerationStatus,
    DoubaoImageGeneratorProvider,
    QwenImageGeneratorProvider,
)

# Load .env from .moss_ws root
load_dotenv()

_PANEL_PORT = 20883
_PANEL_TASK_CAP = 20

chan = new_channel(
    name="text_to_image",
    description="文生图:用文字 prompt 生成图片(text-to-image)。"
    "Returns a locator (pil-image://...) that can be used to display the image.",
)


@chan.build.instruction
def prompt_guide() -> str:
    return (Path(__file__).parent / "prompt_guide.md").read_text(encoding="utf-8")


async def emit_generation_signal(result: GenerationResult) -> None:
    """根据 GenerationResult 统一构造并发送 Signal。"""
    if result.status == GenerationStatus.COMPLETED:
        priority = Priority.NOTICE
        description = f"图片已生成: {result.prompt[:50]}"
        prompt_text = (
            f"tag={result.tag or 'N/A'}, locator={result.locator}"
        )
    else:
        priority = Priority.ERROR
        description = f"图片生成失败: {result.prompt[:50]}"
        prompt_text = (
            f"图片生成失败（{result.error}）。"
            f"tag={result.tag or 'N/A'}，请检查后重试。"
        )

    async def _closure() -> Signal:
        return InputSignal().to_signal(
            priority=priority,
            description=description,
            hint=prompt_text,
        )

    await CommandUtil.create_signal_task(closure=_closure)


@chan.build.command(
    name="generate",
    doc="Generate an image from a text prompt. Returns a locator (pil-image://...) "
    "that can be used to view or download the image. "
    "tag is an opaque identifier returned as-is in the channel status, "
    "not interpreted by the generator.",
    timeout=180.0,
    blocking=False,
)
async def generate(
    prompt: str,
    tag: str = "",
) -> str | None:
    """Generate image and return its locator.

    :param prompt: Text description of the image.
    :param tag: Opaque identifier, stored and reported back without interpretation.
    :return: locator string (pil-image://...)，失败时返回 None（错误信息通过 Signal 传递）。
    """
    generator = CommandUtil.force_get_contract(ImageGenerator)
    result = await generator.generate(prompt=prompt, tag=tag)
    await emit_generation_signal(result)

    # Publish AssetGenerated topic → resource_channel 自动入桶
    if result.status == GenerationStatus.COMPLETED and result.locator:
        try:
            session = CommandUtil.force_get_contract(Session)
            topic = Topic.from_data({
                "locator": result.locator,
                "scheme": "pil-image",
                "prompt": prompt,
                "tag": tag,
                "source_app": "genkits/image",
            })
            topic.meta.type = "resource/asset_generated"
            topic.meta.name = "resource/asset_generated"
            session.topics.pub(topic, name="resource/asset_generated")
        except Exception:
            pass  # TopicService 可能未就绪

    return result.locator


@chan.build.context_messages
async def channel_context() -> list[Message]:
    """向 Ghost 描述 channel 当前状态（动态）。"""
    messages: list[Message] = []

    # ── 能力描述（静态）──
    messages.append(
        Message.new().with_content(
            "text_to_image channel(文生图):使用 generate(prompt, tag) 生成图片。\n"
            "返回值:pil-image://workspace-assets/{id} 格式的 locator 字符串。\n"
        )
    )

    # ── 从 ImageGenerator 读取当前会话状态 ──
    try:
        generator = CommandUtil.force_get_contract(ImageGenerator)
        state = generator.get_state()

        if state:
            pending: list[dict] = []
            completed: list[dict] = []
            failed: list[dict] = []
            for _, result in state.items():
                entry = {
                    "tag": result.tag,
                    "prompt": result.prompt[:80],
                    "locator": result.locator or "",
                    "error": result.error or "",
                }
                if result.status == GenerationStatus.COMPLETED:
                    completed.append(entry)
                elif result.status == GenerationStatus.FAILED:
                    failed.append(entry)
                else:
                    pending.append(entry)

            status_lines = [
                f"当前会话生成状态：pending={len(pending)} completed={len(completed)} failed={len(failed)}"
            ]
            for entry in completed:
                status_lines.append(
                    f"  ✓ tag={entry['tag'] or '-'} prompt='{entry['prompt']}' locator={entry['locator']}"
                )
            for entry in pending:
                status_lines.append(
                    f"  ○ tag={entry['tag'] or '-'} prompt='{entry['prompt']}' (生成中...)"
                )
            for entry in failed:
                status_lines.append(
                    f"  ✗ tag={entry['tag'] or '-'} prompt='{entry['prompt']}' error={entry['error']}"
                )
            messages.append(Message.new().with_content("\n".join(status_lines)))
        else:
            messages.append(Message.new().with_content("当前无正在生成的任务。"))
    except KeyError:
        messages.append(
            Message.new().with_content("ImageGenerator 未注册 — 请检查 API key 配置。")
        )

    return messages


async def main(_matrix: Matrix) -> None:
    """Connect this channel to the Matrix network.

    Register ImageGenerator IoC Provider(s) based on available API keys.
    Prefers doubao (VOLCENGINE_API_KEY) over qwen (QWEN_API_KEY).
    """
    # Register ImageGenerator based on available API keys
    if os.getenv("VOLCENGINE_API_KEY"):
        _matrix.container.register(DoubaoImageGeneratorProvider())
    if os.getenv("QWEN_API_KEY"):
        _matrix.container.register(QwenImageGeneratorProvider())

    # ── 进度面板(home 经 genimg pane iframe 内嵌;设施见 framework.apps.panel_server)──
    def _snapshot() -> dict:
        generator = _matrix.container.fetch(ImageGenerator)
        state = generator.get_state() if generator else {}
        tasks = [
            {
                "id": task_id,
                "tag": r.tag,
                "prompt": r.prompt,
                "status": r.status.value,
                "error": r.error or "",
                "created_at": r.created_at,
                "finished_at": r.finished_at,
            }
            for task_id, r in state.items()
        ]
        tasks.sort(key=lambda t: t["created_at"], reverse=True)
        return {"server_time": time.time(), "tasks": tasks[:_PANEL_TASK_CAP]}

    panel = PanelServer(
        name="genimg",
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
