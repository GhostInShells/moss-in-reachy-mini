# MOSS App

## 关键文件

- `APP.md` — App 元信息声明
- `main.py` — 进程装配:Matrix 入口、configstore 读取、热键/stdin 接线、
  source×role+gate 组装。**库代码**(闸门状态机、采集源、AudioSource 契约、
  CaptureConfig)于 hearing 阶段2 平移至 `src/framework/hearing/capture/`
  (gate.py / config.py / sources/miniaudio_source.py / sources/macos_vpio.py
  + vpio_tool)—— 装配留在 app 侧,Matrix 依赖不进 hearing 库(2026-07-19 用户裁决)。
- `CLAUDE.md` — 这个文件

## 行为要点(细节看 framework.hearing.capture 各模块 docstring)

- 配置只有一处(2026-07-19 用户裁决: 采集开关全走 configstore, env 开关整体退役):
  `configs/hearing/capture.yml`(source / device / mic_mode)。改文件即切换。
- **议题2 纯化:本进程恒只采 primary 一路,不读 role 拓扑,不 import
  reachy_mini**。ambient(瑞奇板载麦)发布权归 host cell(机体连接唯一
  持有者);listener 订 audio/pcm/{role} 流,不关心发布者。
- primary 源选择:`capture.yml source`(vpio=macOS 系统级回声消除,内置麦
  自由对话,Mac 部署默认 / miniaudio=外设近讲麦按 device 选)。
- 发包为 pack_chunk_v2 自描述格式(meta 三键 rate/channels/dtype,线上兼容旧读端)。
- 契约② 麦克风源头闸门(三态: 静音/常开/PTT)不变:F1/page_up=常开,
  F2/page_down=静音,按住右 Option=PTT,stdin o/m;初始态 `capture.yml
  mic_mode`;MicKeyTopic 只在闸门边沿发布。
  macOS 需给宿主终端"输入监控"权限,无权限时热键静默失效,stdin 仍可用
  (优雅降级,无配置开关——原 `hotkeys` 开关 2026-07-19 用户裁决删除)。
- VPIO 需要 swiftc(Xcode CLT)首次编译工具,缓存于 ~/.cache/moss-hearing/;
  麦克风权限归宿主终端 App。

## 运行时

```bash
moss apps test sensors/audio_capture
```

## 消费者

- listener (ASR, 阶段3 换 recognize)
