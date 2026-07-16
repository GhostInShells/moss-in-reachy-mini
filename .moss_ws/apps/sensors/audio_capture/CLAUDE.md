# MOSS App

## 关键文件

- `APP.md` — App 元信息声明
- `main.py` — 入口脚本。按 AUDIO_CAPTURE_ROLES 一进程跑多条采集 pipeline
  (缺省由 `configs/voice_setup.yml` 的 reachy_present 推导: true=primary,ambient /
  false=只 primary)：primary=本地 miniaudio 私有麦(缺省 force_local +
  voice_setup.yml 的 mic_device), ambient=Reachy 板载 WebRTC → audio/pcm/{role}。
  env (REACHY_AUDIO_{FORCE_LOCAL,DEVICE}[_ROLE]) 仅作临时覆盖。
- `CLAUDE.md` — 这个文件

## 运行时

```bash
moss apps test sensors/audio_capture
```

## 消费者

- waveform: `moss apps test sensors/waveform`
- listener (ASR, 后续 feature)
