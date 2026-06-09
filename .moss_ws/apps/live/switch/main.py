"""Live switch app — channel for platform/room selection, writes config for live apps."""
import asyncio
import json
from pathlib import Path

from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.blueprint.matrix import Matrix

RUNTIME_DIR = Path(__file__).parent.parent.parent.parent / "runtime"
ROOM_ID_FILE = RUNTIME_DIR / "live_room_id.json"


def _write_config(data: dict) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    ROOM_ID_FILE.write_text(json.dumps(data))


async def main(matrix: Matrix) -> None:
    channel = new_channel(
        name="live_switch",
        description="直播间切换：选择平台和房间号，写入配置供 live app 启动时读取",
    )

    @channel.build.command()
    async def start_live(
        platform: str,
        live_id: str = "",
        mode: str = "room_id",
        identity_code: str = "",
    ) -> str:
        """写入直播配置。调用后需通过 apps:start 启动对应 live app。

        Args:
            platform: douyin / bilibili
            live_id: 抖音 live_id 或 B站 room_id
            mode: B站连接模式，room_id 或 open_live（仅 bilibili 有效）
            identity_code: B站 open_live 模式的身份码
        """
        if platform not in ("douyin", "bilibili"):
            return f"错误：不支持的平台 '{platform}'，仅支持 douyin / bilibili"

        config: dict = {"platform": platform}

        if platform == "douyin":
            if not live_id:
                return "错误：抖音需要提供 live_id"
            config["live_id"] = live_id
        else:
            if mode not in ("room_id", "open_live"):
                return f"错误：B站模式仅支持 room_id / open_live，收到 '{mode}'"
            config["mode"] = mode
            if mode == "room_id":
                if not live_id:
                    return "错误：room_id 模式需要提供 live_id"
                config["room_id"] = int(live_id) if live_id.isdigit() else live_id
            else:
                if not identity_code:
                    return "错误：open_live 模式需要提供 identity_code"
                config["identity_code"] = identity_code
                if live_id:
                    config["room_id"] = int(live_id) if live_id.isdigit() else live_id

        _write_config(config)
        desc = config.get("live_id") or config.get("room_id", "")
        return f"直播配置已保存 ({platform}/{desc})"

    await matrix.provide_channel(channel)

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    Matrix.discover().run(main)
