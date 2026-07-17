---
created: 2026-07-17
depends: []
description: volcengine ASR 客户端错误契约对齐 funasr + 真错误码可观测——先止血（一句失败 不再杀死 listener）、再凭真实错误定根因修法（懒建连待证实）。
milestone: null
priority: P1
status: completed
status_note: 真机验证通过：零 server error，懒建连+空尾帧+降级收紧三项验收合格
title: Volcengine ASR Resilience
updated: '2026-07-17'
---

# Volcengine ASR 


> Use `moss features set-status volcengine-asr-resilience <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

`moss-run-ghost lynn --mode show_moshi`（voice_setup.yml `asr_backend: volcengine`、`mic_mode: ptt`）下语音完全转不出文字。从 `.moss_ws/apps/sensors/listener/debug.log`（2026-07-17 19:09:42 起一次完整故障）还原的事实链：

1. `19:09:46` — listener 进入 `Waiting for speech` 即调 `asr.recognize()`，`ContextualVolcengineASR._recognize_once` 一进来就建 WebSocket + 发 init（不等音频）。鉴权成功（服务端回了 init 响应，且该空文本响应被 yield，导致用户未开口就 `Emitted SPEECH_STARTED`——假触发聆听反馈，见 Key Decisions 空 partial 条）；
2. ptt 闸门在 audio_capture 源头断流，按键前零 PCM，**连接 1 空闲了 ~34s**；
3. `19:10:20` — 用户按下 mic_open，2 个 chunk 送出，连接 1 收到 server error；
4. 同秒 — 带 context 失败触发降级重连，**连接 2（全新连接、立刻发音频）也立即收到 server error**；
5. `recognize()` 的 `except _ServerError` 分支里，重连路径再抛的 `_ServerError` 无人接住，穿出 ASR contract → `run_pipeline` 外层 `try`（包住整个 while 主循环, main.py）捕获 → **整条 pipeline 退出、listener app 停止**。此后永久失聪，而非丢一句。

**根因已证实（2026-07-17 真机复现，见 Implementation Notes 真机发现条）**。日志里的 `server error: 2065851762` 是假错误码：wheel `protocol.py` 解火山 error 帧偏移错位（火山 error 帧布局 header(4) + error_code(4) + payload_size(4) + payload；wheel 按普通帧解，真错误码落进 `sequence` 字段，`payload[:4]` 读到错误 JSON 文本开头——`2065851762 == 0x7B226572 == '{"er'` 即证据）。真错误码可读后，两个连接的失败模式各有其因：

- 连接 1（闲 34s 后挂）：**45000081 空闲超时证实**——火山对不发音频的连接有 packet 等待超时（实测阈值 ~10-15s，远短于原估的 34s）；
- 连接 2（建连即发音频、秒挂）：**45000000 空尾帧协议错误证实**——`_send_loop` 收尾的 `send_audio(ws, b"", is_last=True)` 经 wheel `gzip_compress(b"")` 短路返回 `b""`，帧头却标 GZIP，服务端 ungzip EOF 拒帧。当初列的并发限额/配额/欠费候选全部排除。

对照系：funasr 后端（团队标配, `funasr_asr_engine.py`）无此类问题——LAN 自建服务器无空闲超时（持久连接 + 每句 START 重置），且错误契约是"异常永不穿出 `recognize()`"（不可达 → log + 1s backoff + return 丢句；半途断连 → drop ws 下句自动重连；内置 `_CONNECT_FAIL_BACKOFF=1.0` 防 main.py 重试热转）。volcengine 客户端把这层契约破了。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`
- 现场诊断日志：`.moss_ws/apps/sensors/listener/debug.log`（2026-07-17 19:09:42 起）
- 对照实现：`.moss_ws/apps/sensors/listener/funasr_asr_engine.py`（错误契约与连接生命周期的既有范式）
- 涉改文件：`.moss_ws/apps/sensors/listener/volcengine_ctx_asr.py`、`main.py`；wheel `ghoshell_moss/host/speech/volcengine_asr/protocol.py` 只读不改（uv sync 管理）

## Key Decisions

- **两阶段推进：先止血 + 可观测，再凭真实错误定根因修法**。第一阶段落三件无条件正确的事（错误契约、逐句隔离、真错误码日志，见下）；然后真机复现一次，读火山真实错误码/错误 JSON；确认是空闲超时才上懒建连——若是配额/并发问题，修法完全不同（等待重试/换 resource_id），懒建连不解决问题。曾考虑直接把"懒建连"当根因修复落地，被否：它只解释连接 1 的失败，解释不了连接 2 秒挂，根因结论未经证实就写死方案是不严谨的。**事后验证了这个否决的价值**：真机读码发现连接 2 秒挂的根因是空尾帧协议错误（45000000），确实不是懒建连能修的。
- **第二阶段三项修法（2026-07-17 真机证据定案）**：① 空尾帧修复——`is_last` 帧发合法空 gzip（`gzip.compress(b"")` ~20 字节）而非裸 `b""`，app 侧包一层不改 wheel，灭 45000000；② 懒建连——等第一帧音频到手再 connect + init，灭 45000081（ptt 按键前零 PCM 不再空耗云端连接；实测超时阈值 ~10-15s，正常对话间隙都会踩中，此修复是生产必需而非仅 ptt 场景优化）；③ 收紧降级重连——45000081/45000000 与 context 格式无关，去 context 重试无意义且重放路径会放大故障（重放完立刻发空尾帧、必踩 45000000），改为仅请求参数类可疑错误码才降级，超时/协议类错误直接丢句。
- **错误契约对齐 funasr："异常永不穿出 `recognize()`"**。降级重连仍失败时 yield 空 final + 日志报错 + **`recognize()` 内部 sleep ~1s 再返回**，丢这一句、pipeline 活着。backoff 必须在客户端内部而非 main.py：契约要求失败不抛异常，main.py 的逐句 try 在此路径根本不触发，backoff 放外面等于没有，服务端持续拒绝时主循环热转。拒绝的替代方案：在 main.py 捕获 `_ServerError` 特判——那会让 listener 认识 volcengine 私有异常类型，破坏 ASR contract 的后端无关性。
- **listener 主循环补逐句 try（独立于客户端修复，纯防御）**。`run_pipeline` 外层 try 包住整个 while 循环，任何后端一句识别抛异常都终止 pipeline。内层 try 把爆炸半径缩到单句，catch 后 sleep ~1s 再回 `Waiting for speech`（对齐 funasr `_CONNECT_FAIL_BACKOFF` 防热转）。对 funasr/qwen 是 no-op。
- **真错误码日志在 app 侧绕，不改 wheel**。error 帧时从 `response.sequence`（错位后真错误码所在字段）+ `response.payload`（火山错误 JSON）取真值打日志。wheel 由 uv sync 管理，改了会被覆盖。
- **懒建连（根因已证实为空闲超时 45000081）：等第一帧音频再 connect + init，而非模仿 funasr 的持久连接**。funasr 敢在 `recognize()` 入口建连是因为 LAN 服务器无空闲超时；火山是云端、一句一连接、服务端有超时。持久连接 + 心跳保活（流静音帧）被否：浪费计费、与火山会话模型相抵触。连接生命周期是后端内部事务，ASR contract 完全封装此不同构，main.py 零改动、funasr/qwen 零影响。
- **空文本 partial 吞掉不 yield，对齐 funasr 硬规则——但明确这是权衡不是免费的**。精确规则：非 final 且 text 为空 → 不 yield；**空 final 保留**（它是失败路径的收尾信号，main.py 对空 text final 本不发布，无副作用）。main.py 的 SPEECH_STARTED 触发不检查文本；现状是 init 握手空响应被 yield，建连瞬间假触发。吞掉的代价：SPEECH_STARTED（barge-in 抢占触发器）推迟到首个带字 partial（晚几百 ms）。不吞的代价：always_open 模式下环境音一来就建连、init 响应又假触发。选吞——跨模式安全、与 funasr 同构，几百 ms 的 barge-in 延迟可接受（funasr 本来就是这个口径）。

## Implementation Notes

- 火山 error 帧偏移错位的判定证据：`2065851762 == 0x7B226572 == '{"er'`（错误 JSON 的前 4 字节被当成错误码）。wheel `parse_response` 的 `sequence` 字段（`data[4:8]`）在 error 帧里恰好是真错误码。
- ASR 凭证已确认无误（2026-07-17 人工核实）：`VOLCENGINE_BM_ASR_APPID/TOKEN` 在 shell env 有效，本次故障两条连接鉴权都是通的（连接 1 拿到过 init 响应）。凭证不在根因候选内。注意变量当前在 shell env、**不在** `.moss_ws/.env`（那里只有 TTS 的 `VOLCENGINE_STREAM_TTS_*`），仅作部署提示。
- 降级重连的音频重放依赖 `recognize()` 里的逐 chunk 缓冲（`buffered`）；若后续上懒建连，缓冲起点仍须覆盖发给第一条连接的全部音频。
- 降级重连本身的语义也值得重审：它设计给"context 格式被服务端拒绝"（火山 corpus schema 来自二手资料），但任何 server error 都会触发它——真错误码可读之后，可考虑只对特定错误码降级。
- 复现方法：`asr_backend: volcengine` + `mic_mode: ptt`，启动后**等 35s 以上**再按键说话，看 debug.log 中两条连接的真实错误码是否不同。（35s 是按原故障"闲 34s 后挂"取的保守上界；真机实测超时阈值 ~10-15s，等 15s 即可复现。）
- 第一阶段验证两层：离线单测进 `tests/`（吞空 partial / server error 不穿出 `recognize()` / 真错误码日志格式，沿用火山模块纯离线单测传统）；真机复现读到真实错误码即第一阶段完成标志，同时是第二阶段定根因的开工输入。第一阶段不动降级重连逻辑本身（"只对特定错误码降级"依赖真错误码可读，留第二阶段）。
- **第一阶段已落地（2026-07-17）**：`volcengine_ctx_asr.py`——`recognize()` 全路径 try（建连失败/server error/降级仍失败都 log + `_CONNECT_FAIL_BACKOFF=1.0` + 空 final 收尾）；`_true_server_error()` 按真实布局从 raw 帧重解错误码+错误 JSON（同时打出 wheel 误解的假码便于对照）；空文本非 final 在 `_recognize_once` 队列出口吞掉。`main.py`——识别循环包逐句 try（`utterance_failed` 路径 sleep 1s 防热转），异常只丢句。单测 `tests/test_volcengine_resilience.py`（7 个，假 WS 回放帧），全套 62 passed。待真机复现读真错误码。
- **真机发现（2026-07-17 20:54-20:57 会话，第一阶段验收 + 第二阶段开工输入）**：止血生效——多次 server error 下 listener 全程存活、长句可识别、"停下来"热词硬停可用。真错误码读出两种：
  - **45000081** `"[Timeout waiting next packet] ... waiting next packet timeout, session has ended"`——建连后不发音频 ~10-15s 即挂（20:56:43 建连 → 20:56:55 报错），空闲超时假说证实，且阈值远短于原估 34s：正常对话间隙都会踩中，懒建连是生产必需。
  - **45000000** `"decode ws request failed: unable to decode V1 protocol message: unable to ungzip payload: EOF"`——`_send_loop` 收尾帧 `send_audio(ws, b"", is_last=True)` 经 wheel `gzip_compress(b"")` 短路返回 `b""`，帧头标 GZIP 但 payload 空，服务端 ungzip EOF。**每次正常识别收尾都会触发**（无害：final 已到手才发尾帧）；但降级重连路径致命——重放缓冲后立刻发空尾帧，服务端还没回任何结果就被拒，连接秒挂。这就是原故障"连接 2 建连即发音频、秒挂"的真因。
  - 降级重连被两种错误码误触发（都与 context 无关），印证"只对特定错误码降级"的必要性。
- **第二阶段已落地（2026-07-17）**：全部改动在 `volcengine_ctx_asr.py`——① `_send_loop` 尾帧发 `_EMPTY_GZIP = gzip.compress(b"")`；② `_recognize_once` 懒建连：先 `__anext__()` 等首帧音频再 connect + init（整句零音频则不建连、直接空 final），首帧经 `_chained()` 拼回音频流，降级重放的 `buffered` 缓冲在 `recognize()` 层、覆盖不受影响；③ `_ServerError` 携带真错误码，`recognize()` 对 `_NO_CONTEXT_RETRY_CODES = {45000081, 45000000}` 不降级直接丢句，其余错误码保留降级兜底（corpus 被拒的错误码仍未知）。新增 4 个单测（零音频不建连 / 首帧前不建连 / 尾帧可 ungzip / 两错误码不触发降级），全套 66 passed。待真机验证：正常识别收尾不再出现 45000000；对话间隙不再出现 45000081。
- **真机验证通过（2026-07-17 21:24-21:25 会话，5 句）**：全 log **零 server error**——① 懒建连生效：`21:24:10 Waiting for speech` → `21:24:49 starting recognition (first audio ready)`，39s 空闲期无云端连接挂着（旧代码此场景必死）；句间 17s 间隙同样干净；② 空尾帧修复生效：全 log 无 45000000（第一阶段每句收尾必现）；③ 降级误触发无（无需错误自然无触发）。功能全通——partial 流式、mic_mute flush、"停下来"热词、长句、声纹归因全部正常。**volcengine-asr-resilience 完成**。