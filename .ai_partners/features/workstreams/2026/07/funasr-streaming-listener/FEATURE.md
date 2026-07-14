---
created: 2026-07-08
depends:
- local-qwen-asr
- fast-response-filler
- speaker-identity-fusion
description: 'Third listener ASR backend (LISTENER_ASR_BACKEND=funasr): stream audio
  to a self-hosted FunASR (Fun-ASR-Nano, vLLM) realtime WS server on the 5090 box
  for true text-bearing partials — feeding all three lines: listening feedback, fast
  response, and voiceprint.'
milestone: null
priority: P1
status: completed
status_note: mock 13/13 绿 + 真机验证（麦克风链路/热词/partial 稳定 1s 定稿）+ home mode 整机语音链路打通；长句截断疑云复测排除（连续说话不会中途锁句）。遗留
  fork：服务端 Docker 化、filler 意图预分类（person 库人名自动热词已由 m1-voice-track T2-6 兑现，2026-07-13）
title: FunASR Streaming Listener
updated: '2026-07-13'
---

# FunASR Streaming Listener

> Use `moss features set-status funasr-streaming-listener <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

聆听反馈 / 快速响应 / 声纹三条线都有雏形，共同的瓶颈在 ASR：

| 线 | 雏形 | 现状与瓶颈 |
|----|------|-----------|
| **聆听反馈** | SPEECH_STARTED → incomplete impulse（interrupt=True）→ 用户一开口机器人闭嘴 + 抢注意力（`filler_audio_nucleus._rebuild_impulse`） | volcengine 靠真 partial 触发（云端依赖）；qwen 只能在能量 VAD onset **空触发**（无文本、误报风险） |
| **快速响应** | `fast-response-filler`（completed）：SPEECH_FINAL 后本地 Qwen 反射脑选垫话掩盖云 LLM 3-5s 延迟 | 触发点依赖 SPEECH_FINAL 到达时机；qwen 后端 batch 转写慢（0.8s 静音 hang + 整段推理），final 到得晚 |
| **声纹** | `speaker-identity-fusion`（completed）：本地 ECAPA + person 库持久身份，与人脸共用 person_id | Mac 上 ECAPA 推理 + ASR 模型同机竞争算力 |

本地 `qwen` 后端的真流式被 vLLM 硬依赖卡死在 Apple Silicon 上（`qwen-asr-real-streaming`
blocked）。现在 5090 服务器（`moss@192.168.1.14`，局域网）跑通了 FunASR **Fun-ASR-Nano-2512**
（800M、31 语种、中文 7 方言、热词、vLLM 流式 RTF<0.08）的流式 WS 服务
（`serve_realtime_ws.py`，端口 8000 已放行）。接入后：

1. **真流式 partial** — SPEECH_STARTED 在第一个带文本 partial 触发（对齐 volcengine 语义、
   甩掉云端依赖），聆听反馈不再空触发。
2. **final 更快到** — 服务端 fsmn-VAD 断句 + vLLM 解码（`--decode-interval` 0.48s），
   filler 的触发点提前；连续 partial 还为将来"final 之前预分类意图"留了口子。
3. **算力卸载** — Mac 端 listener 变纯网络客户端；本地 ECAPA 声纹不再与 ASR 模型抢算力。

FunASR 仓库已 clone 到 `~/projects/FunASR` 作协议与能力参考。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`
- 服务端源码（协议权威参考）：`~/projects/FunASR/examples/industrial_data_pretraining/fun_asr_nano/serve_realtime_ws.py`
- 官方客户端参考：同目录 `client_python.py`（--mic/--file 两种模式）
- vLLM 部署指南：`~/projects/FunASR/docs/vllm_guide.md`
- 上游雏形：`../06/fast-response-filler/`、`../06/speaker-identity-fusion/`、`../06/qwen-asr-real-streaming/`

## Key Decisions

- **选 fun_asr_nano vLLM 线，不选 FunASR 经典 runtime 2pass 线。** FunASR 有两条平行部署线：
  ① `runtime/` C++ 生产级 2pass（online paraformer partial + offline 句尾修正，有官方 docker
  镜像，但**实时服务只有 CPU 版**，GPU 镜像仅离线文件转写）；② `fun_asr_nano` Python+vLLM
  线（GPU、31 语种、原生热词、说话人分离 Beta，**无官方 docker**）。5090 的算力只有 vLLM 线
  用得上，且服务器上已跑通该线——沿用。代价是 Docker 化要自建镜像（后续 workstream 处理）。

- **声纹保持本地 ECAPA，FunASR 只做 ASR。** FunASR 的 `--enable-spk` 是会话内匿名聚类
  （spk 0/1/2，重连重编号），不是持久身份；本地 `framework.speaker`（ECAPA + person 库 +
  与人脸共用 person_id）才是持久身份归属。main.py 在 backend 构造之后完全后端无关，
  声纹链路零改动直接复用。（2026-07-08，与用户确认）
  - 留了升级口子：FunASR 可独立抽说话人 embedding（`eres2netv2_sv/demo_sv.py`，
    `AutoModel.generate → spk_embedding`），`SpeakerEmbeddingBackend` 是可插拔契约，
    将来可把 embedding 也卸载到服务器——不在本次范围。

- **先客户端，Docker 化后做。** 服务器上目前是一次性前台命令（`python serve_realtime_ws.py
  --port 8000 --language 中文`），不是常驻服务。Docker 化（自建 vLLM 镜像、GPU passthrough、
  模型缓存挂载、自启）单独开 workstream，本次不 ssh 服务器。（2026-07-08，与用户确认）

- **契约映射：一次 recognize() = 一个 utterance，首个锁定句即 final。** main.py 的循环模型
  是按 utterance 重开 recognize()（volcengine 靠 end_window_size 断句返回）。FunASR 服务端
  VAD 锁定句子的时机同样是静音停顿，语义对齐：非空 `partial` → yield 非 final；`sentences`
  出现第一个新锁定句 → yield `is_final=True` + 结束本次 recognize。

- **持久 ws 连接跨 utterance 复用。** `asr` 实例在 main() 只建一次；连接挂实例上懒建 +
  断线重连，每个 utterance 只发 `START`（自带服务端会话重置），省每句握手时延。

- **接受句锁边界的吞音窗口。** 每 utterance 重发 START 意味着"服务端锁定句 → 下一个
  START"之间（约一个 decode 间隔 0.48s + 网络往返）已上行的音频被服务端 reset 丢弃，
  紧凑连续说话时句头可能吞字。与 volcengine end_window_size 断句盲区同构，先接受、
  联调实测手感；若吞字明显，升级方案是单 WS 会话连续消费 `sentences` 累积列表
  （需改 recognize 循环模型与声纹音频归属，另立范围）。（2026-07-08，与用户确认）

- **语言配置复用 `LANGUAGE` + 映射，不新增 FUNASR_LANGUAGE。** funasr 分支读现有
  `LANGUAGE`（qwen 后端取值 Chinese/English），经映射表转服务端取值（Chinese→中文、
  Japanese→日本語…），未知值原样透传（冷门语种直接写服务端取值兜底）。切后端零配置
  改动。（2026-07-08，与用户确认）

- **本次交付以离线 mock 测试为界。** app `tests/` 下 mock WS 服务端照协议行为实现
  （started 握手、partial/sentences 节奏、STOP 终局、脏消息、断线重连），pytest 全绿
  即交付；真机联调（VAD 断句手感、热词评估）等局域网打通后作为独立步骤。
  （2026-07-08，与用户确认）

- **final 延迟用客户端 partial 稳定判定解决，不改服务器。** 真机探测发现服务端
  `DynamicStreamingVAD` 默认阈值表对短句（累积<5s）要等 **2000ms 静音**才锁句，
  实测 final 落后语音结束 ~2.2s（volcengine 是 700ms），且 `serve_realtime_ws.py`
  无启动参数可调。用户明确不动服务器，改为客户端策略：非空 partial 连续
  `FUNASR_STABLE_TICKS` 个解码回复（实测间隔 ~1s）文本不变 → 提前定为 final 并结束
  本 utterance，被弃的服务端会话由下一句 START 重置。默认 1（final ≈ 语音结束后
  ~1s），设 0 退回纯服务端 VAD 锁句。代价：提前定稿的文本可能缺句尾标点；说话中途
  停顿 ~1s 会切句（与 volcengine 700ms 同性质）。（2026-07-08，与用户确认）

## Implementation Notes

**服务端协议**（读 `serve_realtime_ws.py` 得出）：

- connect `ws://host:8000` → text `START`（服务端重置会话，回 `{"event":"started"}`）
- 可选指令：`LANGUAGE:中文`、`HOTWORDS:词1,词2`
- 推二进制 16kHz int16 PCM 块
- 服务端按 `--decode-interval`（默认 0.48s）回 JSON：
  `{"sentences":[{text,start,end,spk?}], "partial":str, "partial_start_ms", "duration_ms", "is_final":false}`
  - `partial` = 当前未锁定句的增量文本（每次重解码整段，非追加；partial 窗口默认 15s 上限）
  - `sentences` = 服务端 VAD 锁定的完整句（累积列表）
- text `STOP` → `decode(is_final=True)` 回终局 + `{"event":"stopped"}`

**客户端实现**：

- 新后端：`.moss_ws/apps/sensors/listener/funasr_asr_engine.py`，`FunASRWebSocket(ASR)`，
  纯网络客户端（不依赖 torch）。配置走环境变量：`FUNASR_WS_URI`（默认
  `ws://192.168.1.14:8000`）、`LANGUAGE`、`FUNASR_HOTWORDS`、`FUNASR_STABLE_TICKS`
  （partial 稳定判定阈值，默认 1，0 关闭）。注意 dotenv 先命中 `.moss_ws/.env`，
  会遮蔽项目根 `.env`。
- **partial 稳定比对忽略标点**（真机才暴露：重解码在"莫斯，今天"↔"莫斯今天"间抖动，
  精确比对永远判不稳定，退化回服务端 2s VAD 兜底）。比对用 `_stability_key`
  （去掉非文字字符），yield 的文本保留最新原文。
- **空 partial 必须吞掉，只 yield 带文本的结果。** main.py 的 SPEECH_STARTED 触发
  （~344 行）只看 `not is_final` 不看 text——服务端在噪音/VAD 未出语音时也回
  `partial:""`，原样 yield 会空触发聆听反馈（退回 qwen 误报老毛病）。
- **每次 START 后丢弃一切消息直到收到 `{"event":"started"}`。** 上一 utterance 在锁定句
  后立即返回，WS 缓冲可能残留迟到的 decode 响应，不做握手会污染新 utterance；
  `HOTWORDS:`/`LANGUAGE:` 的 event 确认同样在状态机里吃掉。
- `main.py` 后端选择处（~248 行）加 `funasr` 分支；audio_gen 已输出 16kHz int16，
  直接 `tobytes()` 上行。
- 音频流被 TTS gate 掐断（EOF 无锁定句）→ 发 `STOP` 拿终局兜底；main.py 的
  `_iter_with_silence_timeout` 已有 partial→final 合成兜底，不改。
- 依赖：async `websockets`（venv 已有 15.0.1）；确认 app 的 `uv run` 环境可见，缺则声明。
- 验证分两段：① mock WS 服务端 pytest（离线可做，放 app `tests/`）；② 真机联调
  （Mac 与服务器同局域网，当前不通、稍后能通：
  `LISTENER_ASR_BACKEND=funasr moss apps test sensors/listener`）。

**遗留问题 / 后续观察**：

- 连续 partial 的消费：目前 main.py 只拿首个 partial 触发 SPEECH_STARTED，后续 partial 仅
  日志。"final 之前用 partial 预分类 filler 意图"能再砍 filler 延迟，属于
  `filler-intent-refinement` 范围，本 workstream 只保证 partial 可用。
- 服务端 VAD 停顿阈值与 volcengine `end_window_size=700ms` 的手感差异：已实测确认
  （短句锁定要 2s 静音），用 partial 稳定判定解决（见 Key Decisions）；真机已验，
  final ≈ 语音结束后 ~1s（原 ~2.2s）。
- 长句截断疑云已复测排除（2026-07-08）：连续朗读三句长文完整识别、无截断。连续说话时
  换气停顿 <2s，服务端不会中途锁句，全程留在 partial；此前 16:41 的"截断"实为说话人
  话说一半渐弱收尾、解码在不稳定音尾间抖动后锁定短句——对含糊输入的合理行为，不修。
- 热词：服务端支持 `HOTWORDS:` 动态下发。真机验证有效（不带热词"莫斯"→"陌生"，
  `FUNASR_HOTWORDS=莫斯,幽灵` 后修正）。person 库里的人名自动下发做热词对"认人"场景
  有价值，另立范围（2026-07-13 已由 m1-voice-track T2-6 兑现：listener 启动构造默认
  热词表 = person 库人名 + 项目术语，`FUNASR_HOTWORDS` 改为合并语义只作追加，
  primary/ambient 两路 WS per-connection 各自下发）。
- `VLLM_USE_FLASHINFER_SAMPLER=0` 是否必要：疑似 5090（Blackwell）上 vLLM flashinfer
  采样器的规避项，Docker 化 workstream 里验证（去掉跑一次对比）。
- 服务器当前装的 FunASR 版本与 `~/models/FunASR` 的对应关系，联调时核对（上游 v1.3.12
  仍在滚动修 vLLM 相关 bug）。