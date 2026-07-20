# MOSS App

## 关键文件

- `APP.md` — App 元信息声明
- `main.py` — 进程装配:Matrix 入口、configstore 读取、source 装配与启停。
  库代码全在 app 内:
  - `contracts/audio.py` — 自描述 PCM 流契约(PcmFormat / PcmChunk / pack/unpack_chunk_v2)
  - `contracts/source.py` — AudioSource ABC
  - `config.py` — CaptureConfig(部署开关)
  - `sources/macos_vpio.py` + `sources/miniaudio_source.py` + `sources/vpio_tool/` — 物理源实现
- `CLAUDE.md` — 这个文件

闸门(mic-key-retirement 后)移入 listener 进程(软件静音),本 app 不持闸门。

## 行为要点(细节看各模块 docstring)

- 配置只有一处(2026-07-19 用户裁决: 采集开关全走 configstore, env 开关整体退役):
  `configs/capture.yml`(cell_workspace;source / device)。改文件即切换。
- **议题2 纯化:本进程恒只采 primary 一路,不读 role 拓扑,不 import
  reachy_mini**。ambient(瑞奇板载麦)发布权归 host cell(机体连接唯一
  持有者);listener 订 audio/pcm/{role} 流,不关心发布者。
- primary 源选择:`capture.yml source`(vpio=macOS 系统级回声消除,内置麦
  自由对话,Mac 部署默认 / miniaudio=外设近讲麦按 device 选)。
- 发包为 pack_chunk_v2 自描述格式(meta 三键 rate/channels/dtype,线上兼容旧读端)。
- VPIO 需要 swiftc(Xcode CLT)首次编译工具,缓存于 ~/.cache/moss-hearing/;
  麦克风权限归宿主终端 App。

## 运行时

```bash
moss apps test sensors/audio_capture
```

## 消费者

- listener (ASR, 阶段3 换 recognize)
