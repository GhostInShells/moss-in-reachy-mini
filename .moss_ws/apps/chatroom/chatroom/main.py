"""Chatroom app — Zenoh P2P broadcast between two MOSS instances."""
import asyncio
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import orjson
import zenoh
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import ConfigType, LocalStorage, YamlConfigStore
from ghoshell_moss.contracts.speech import Speech, TTSSpeech
from ghoshell_moss.core.blueprint.channel_builder import new_channel, CommandUtil
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Priority
from pydantic import Field


class ChatroomConfig(ConfigType):
    @classmethod
    def conf_name(cls) -> str:
        return "chatroom"

    room_id: str = Field(default="love_show", description="Zenoh 聊天室房间 ID，两端必须相同")
    max_history: int = Field(default=20, description="context_messages 返回的最大消息条数")


async def main(matrix: Matrix) -> None:
    store = YamlConfigStore(LocalStorage(Path(__file__).parent / "config"))
    config = store.get_or_create(ChatroomConfig())
    logger = matrix.container.force_fetch(LoggerItf)

    sender_name = os.environ.get("MOSS_GHOST_NAME", "") or os.environ.get("MOSS_MODE_NAME", "") or matrix.this.address
    topic = f"chatroom/{config.room_id}/messages"
    history: deque[dict] = deque(maxlen=config.max_history)

    # 1. 从容器复用 Matrix 已有的 Zenoh session，不另开
    z_session = matrix.container.force_fetch(zenoh.Session)

    channel = new_channel(
        name="chatroom",
        description=f"跨机聊天室（room={config.room_id}）。发送消息时自动 TTS 语音播报，不需要额外使用 <say>",
    )

    speech = matrix.container.force_fetch(Speech)
    await speech.start()

    @channel.build.command()
    async def send(chunks__):
        """
        向聊天室广播一条消息。消息会自动通过 TTS 语音播报，无需也不要在 send 前后额外使用 <say>。
        :param chunks__: 发送的消息文本
        """
        stream = speech.new_stream()
        await stream.start_synthesis()
        await stream.start_play()

        content = ""
        try:
            async for chunk in chunks__:
                if stream.is_closed():
                    break
                content += chunk
                stream.feed(chunk)
            stream.commit()
            await stream.wait_played()
        except Exception as e:
            await stream.fail(e)
        finally:
            await stream.close()
            msg = {
                "sender": sender_name,
                "text": content,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            z_session.put(topic, orjson.dumps(msg))
            history.append(msg)
            logger.debug(f"[chatroom] sent: {content!r}")
            return f"已发送: {content}"

    # 3. context_messages — 向 LLM 汇报当前聊天室状态
    @channel.build.context_messages
    async def context_messages() -> list[str]:
        lines = [f"聊天室 room_id={config.room_id!r}，本端 sender={sender_name!r}"]
        if history:
            lines.append(f"最近 {len(history)} 条消息：")
            for m in history:
                lines.append(f"  [{m['sender']}] {m['text']}")
        else:
            lines.append("（暂无消息记录）")
        return lines

    # 4. 后台订阅任务 — 收到远端消息时推送 input_signal 给本机 Ghost
    sub_holder: list[zenoh.Subscriber] = []

    def on_remote_message(sample: zenoh.Sample):
        try:
            msg = orjson.loads(sample.payload.to_bytes())
        except Exception:
            return
        msg_sender = msg.get("sender", "")
        if msg_sender == sender_name:
            return  # 过滤自己发出的消息
        history.append(msg)
        signal_text = f"[chatroom] [{msg.get('sender', '?')}]: {msg.get('text', '')}"
        matrix.session.add_input_signal(
            signal_text,
            description="chatroom:remote_message",
            priority=Priority.WARNING,  # > NOTICE(1), B 消息抢占弹幕处理
        )

    async def _startup():
        sub = z_session.declare_subscriber(topic, on_remote_message)
        sub_holder.append(sub)
        logger.info(f"[chatroom] subscribed to {topic!r} as {sender_name!r}")

    async def _close():
        if sub_holder:
            sub_holder[0].undeclare()
        logger.info("[chatroom] unsubscribed")

    channel.build.startup(_startup)
    channel.build.close(_close)

    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
