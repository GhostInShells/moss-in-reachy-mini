"""Chatroom reply channel — host-cell 直接发 Zenoh，绕过 app channel proxy。

Chatroom app 的接收功能（Zenoh sub → input_signal）正常，但 CTML 通过
AppStoreChannel proxy 无法调用 app channel 的 send 命令。此 channel 在
host cell 上直接提供 send，LLM 可直接调用。
"""
import json
from datetime import datetime, timezone

import zenoh
from ghoshell_moss import new_channel
from ghoshell_moss.core import CommandUtil
from ghoshell_moss.core.blueprint.matrix import Matrix

ROOM_ID = "love_show"

chatroom_reply_chan = new_channel(
    name="chatroom_reply",
    description="向聊天室发送消息给对端 Ghost（直接 Zenoh pub，不经过 chatroom app）",
)


@chatroom_reply_chan.build.command(doc="向铁头发送文本消息")
async def send(text: str) -> str:
    z_session = CommandUtil.get_contract(zenoh.Session)
    matrix = CommandUtil.get_contract(Matrix)
    sender = str(matrix.this.address)
    topic = f"chatroom/{ROOM_ID}/messages"

    msg = {
        "sender": sender,
        "text": text,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    z_session.put(topic, json.dumps(msg))
    return f"已发送: {text}"
