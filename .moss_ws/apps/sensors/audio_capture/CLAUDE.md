# MOSS App

## 关键文件

- `APP.md` — App 元信息声明
- `main.py` — 入口脚本。按 AUDIO_CAPTURE_ROLES 一进程跑多条采集 pipeline
  (缺省由 `configs/voice_setup.yml` 的 reachy_present 推导: true=primary,ambient /
  false=只 primary)：primary=本地 miniaudio 私有麦(缺省 force_local +
  voice_setup.yml 的 mic_device), ambient=Reachy 板载 WebRTC → audio/pcm/{role}。
  env (REACHY_AUDIO_{FORCE_LOCAL,DEVICE}[_ROLE]) 仅作临时覆盖。
- `mic_gate.py` — 契约② 麦克风源头闸门(mic-gate-at-source, 从已删除的
  sensors/mic_key 迁入): 进程内三态状态机(静音/常开/PTT), primary 的 PCM
  发布经 `_GatedRoleAudioTransport` 过闸, 静音 = audio/pcm/primary 断流,
  零跨进程消息依赖(原 listener 侧闸门/静音心跳/空窗口歧义一并废除)。
  - 键位: ctrl+o / page_up = 常开; ctrl+p / page_down = 静音;
    按住右 Option = PTT(松开必静音, 打穿常开 —— 有意设计, 顺带当快速关麦);
    前台 stdin o/m 亦可。
  - 初始态由 `voice_setup.yml mic_mode` 声明(ptt=静音 / always_open=开麦),
    env MIC_MODE 临时覆盖; MIC_KEY_HOTKEYS=0 临时禁用热键。
  - 契约② MicKeyTopic 只在闸门边沿发布(mic_open.ts 是 T2-5 onset 锚点,
    不得重发), source 仍报 "stub", 启动不发初始事件。
  - macOS: pynput 需宿主终端 App 的"输入监控"权限(系统设置→隐私与安全性→
    输入监控)。权限随迁移从 mic_key 进程转到本进程, 需重新授权一次;
    无权限时热键静默失效(日志有提示), stdin 仍可驱动闸门。
- `CLAUDE.md` — 这个文件

## 运行时

```bash
moss apps test sensors/audio_capture
```

## 消费者

- waveform: `moss apps test sensors/waveform`
- listener (ASR, 后续 feature)
