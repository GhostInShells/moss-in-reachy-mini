# Live Switch App

## What it does

直播间配置工具。暴露 `live_switch` channel 的 `start_live` 命令，写入平台和房间号配置。

**注意**：写入配置后，需由 ghost 在 host 进程中调用 `<apps:start fullname="live/{platform}" />` 来真正启动直播 app。switch app 本身在子进程中运行，无法直接管理其他 app 的生命周期。

## Key details

- 默认抖音 live_id: 624070987053，B站 room_id: 22426305
- 房间号写入 `.moss_ws/runtime/live_room_id.json` 供 live app 启动时读取
- MODE.md 已更新为两步 CTML 命令：`apps.live_switch:start_live` + `apps:start`
