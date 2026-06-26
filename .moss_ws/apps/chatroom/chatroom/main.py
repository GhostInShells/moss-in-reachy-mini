"""Chatroom app — Zenoh P2P broadcast between two MOSS instances."""
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import orjson
import zenoh
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.contracts import ConfigType, LocalStorage, YamlConfigStore
from ghoshell_moss.contracts.speech import Speech
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.mindflow import Priority
from moss_in_reachy_mini.mindflow.chatroom_nucleus import ChatroomSignal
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

    z_session = matrix.container.force_fetch(zenoh.Session)

    channel = new_channel(
        name="chatroom",
        description=f"跨机聊天室（room={config.room_id}）。send TTS 播报 + 发送，flush 标记完成",
    )

    speech = matrix.container.force_fetch(Speech)
    await speech.start()

    @channel.build.command()
    async def send(chunks__):
        """
        发送消息到聊天室。先发 head 包（通知接收方 nucleus 准备接收），
        再 TTS 播报，最后发 body 包（文本内容）。
        :param chunks__: 发送的消息文本
        """
        # head 包 — 告诉接收方 nucleus 有消息来了，取消旧 timer
        z_session.put(topic, orjson.dumps({
            "type": "head",
            "sender": sender_name,
        }))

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
            # body 包 — 文本内容
            msg = {
                "type": "body",
                "sender": sender_name,
                "text": content,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            z_session.put(topic, orjson.dumps(msg))
            history.append(msg)
            return f"已发送: {content}"

    @channel.build.command()
    async def flush():
        """
        标记发送完成。接收方 nucleus 收到后合并 buffer 中所有文本为一条消息推送。
        """
        z_session.put(topic, orjson.dumps({
            "type": "flush",
            "sender": sender_name,
        }))
        return "已标记完成"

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

    # 后台订阅 — 收到远端消息时构造 ChatroomSignal 推给 nucleus
    sub_holder: list[zenoh.Subscriber] = []

    def on_remote_message(sample: zenoh.Sample):
        try:
            msg = orjson.loads(sample.payload.to_bytes())
        except Exception:
            return
        msg_sender = msg.get("sender", "")
        if msg_sender == sender_name:
            return

        msg_type = msg.get("type", "body")

        if msg_type == "flush":
            signal = ChatroomSignal(
                sender=msg_sender,
                message_type="flush",
                text="",
            ).to_signal(description="chatroom:flush")
            matrix.session.add_signal(signal)
            return

        if msg_type == "head":
            signal = ChatroomSignal(
                sender=msg_sender,
                message_type="head",
                text="",
            ).to_signal(description="chatroom:head")
            matrix.session.add_signal(signal)
            return

        # body
        history.append(msg)
        text = msg.get("text", "")
        signal_text = f"[chatroom] [{msg_sender}]: {text}"
        # 旧路径 (InputSignal): 兼容无 ChatroomAggregationNucleus 的 mode
        matrix.session.add_input_signal(
            signal_text,
            description="chatroom:remote_message",
            priority=Priority.WARNING,
        )
        # 新路径 (ChatroomSignal): 供 ChatroomAggregationNucleus 聚合
        matrix.session.add_signal(
            ChatroomSignal(
                sender=msg_sender,
                message_type="body",
                text=text,
            ).to_signal(text, description="chatroom:body", priority=Priority.WARNING)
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
