# Mode 的 main channel。
# MergedManifests 合并时 mode 的 __main__ 完全覆盖全局 main channel。
# 从全局 main 继承，保留 apps channel / primitives / speech，仅追加 set_live_config。
import json
from pathlib import Path

from MOSS.manifests.channels import main

# main 已从全局继承: inject_system_primitives + AppStoreChannel('apps') + SpeechChannelModule
# 此处只追加直播相关命令

RUNTIME_DIR = Path(__file__).parent.parent.parent.parent.parent / "runtime"
ROOM_ID_FILE = RUNTIME_DIR / "live_room_id.json"
from moss_in_reachy_mini.channel import reachy_mini_chan

main.import_channels(reachy_mini_chan)

@main.build.command()
async def set_live_config(
    platform: str,
    live_id: str = "",
    mode: str = "room_id",
    identity_code: str = "",
) -> str:
    """写入直播配置，供 live app 启动时读取。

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

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    ROOM_ID_FILE.write_text(json.dumps(config))
    return f"直播配置已保存: {json.dumps(config)}"
