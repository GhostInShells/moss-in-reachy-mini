# MOSS App

## 关键文件

- `APP.md` — App 元信息声明
- `main.py` — 入口脚本。按 AUDIO_CAPTURE_ROLES(默认 primary,ambient) 一进程跑多条采集
  pipeline：primary=本地 miniaudio 私有麦, ambient=Reachy 板载 WebRTC → audio/pcm/{role}
- `CLAUDE.md` — 这个文件

## 运行时

```bash
moss apps test sensors/audio_capture
```

## 消费者

- waveform: `moss apps test sensors/waveform`
- listener (ASR, 后续 feature)
