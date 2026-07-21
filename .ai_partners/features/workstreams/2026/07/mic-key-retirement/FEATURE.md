---
created: 2026-07-20
depends: []
description: MicKeyTopic 跨进程控制信号退役。audio_capture 纯化为采集层(持续发 PCM,AEC 持续运行); 按键三态闸门(常开/静音/PTT)移入
  listener(软件静音);Head 聆听姿态改走 UtteranceSignal(started) → nucleus。framework/audio/mic_key.py
  + capture/gate.py 闸门部分删除。
milestone: null
priority: P1
status: completed
status_note: step 2/3/5/6 全部落地,174 测试全绿,真机复测待后续安排
title: Mic Key Retirement
updated: '2026-07-20'
---

# Mic Key Retirement

> Use `moss features set-status mic-key-retirement <status> -m "note"` to update state.

## Motivation

当前 MicKeyTopic 是 audio_capture 进程发的跨进程控制信号 topic,三个消费方:

1. **audio_capture 自己** —— gate.py 三态闸门(常开/静音/PTT)决定是否发 PCM(源头硬件静音)
2. **listener** —— 订 MicKeyTopic 取 turn_id + mute flush(松键时 flush 在途音频给 ASR)
3. **ghost channel.py:190** —— 订 MicKeyTopic 让 Head 摆聆听姿态

问题:**按键事件是控制信号,不是领域事实,用 pub/sub topic 广播绕进程**。而且 audio_capture 持源头闸门(硬件静音)导致 AEC 在 PTT 断流时丢状态,重新按下要重新收敛。

**类比**:audio_capture 持闸门 = 硬件静音(源头断流,AEC 丢状态);listener 持闸门 = 软件静音(PCM 照发,AEC 持续)。

**目标**:audio_capture 纯化为采集层(只管物理事实——采到什么 PCM、AEC 后输出什么),不做语义判断;按键三态闸门移入 listener(听觉域自持语义);Head 聆听姿态走 utterance 生命周期;MicKeyTopic 完全退役。

这也兑现 hearing-architecture 议题2"audio_capture 纯化为电脑外设采集器"——纯化到底,不再持按键闸门。

## Design Index

本次直接在本文档记录设计与实施,未单独开 design/ 文档。

## Key Decisions

- **audio_capture 纯采集层** —— 持续发 PCM(不管订阅者),AEC(VPIO)持续运行不断。删 gate.py 的三态闸门 + hotkeys + stdin reader。audio_capture 只剩:VPIO/miniaudio source + PCM 发布。
- **listener 持三态闸门(软件静音)** —— listener 自己捕键(pynput + stdin reader),持三态机(常开/静音/PTT),控制 feeder 是否消费 PCM。闸门关时 feeder 不读,PCM 订阅持续不取消(避免重新订阅延迟)。
- **MicKeyTopic 完全退役** —— `framework/audio/mic_key.py` 删;`MOSS/manifests/topics.py` 删注册;listener 不再订;ghost channel.py 不再订;`MicGate` 重构为纯状态机(去 publish 回调/turn_id/_publish_edge)。
- **turn_id 字段直接删** —— grep 全仓零外部消费方(ghost/desktop/reflex 无引用),保留字段是为假想未来需求,违反"不为未来设计"原则。`UtteranceTopic.turn_id` / `UtteranceSignal.turn_id`(`HearingSpeechTopic.turn_id` 也一并删)字段删;`recognize/pipeline.py` 的 `turn_id` 参数删;listener `_current_turn_id` 助手删。MicKeyTopic/MicLevelTopic 自身的 turn_id 字段随 topic 退役时一起清(MicLevelTopic 留作单独 cleanup)。
- **mute flush 机制删** —— listener 持按键状态,松键时 gate close 边沿直接 `abort_event.set()`,pipeline 在下个 ASR segment 边界 abort 当前 utterance(reason=`"gate_closed"`)。不需要跨进程边沿事件,feeder 不再持 flush 状态。PCM EOF 也自然到达,双保险。
- **Head 聆听姿态走 Impulse.logos → CTML** —— 不注册 Head 到 Container。`ArbitrationAdapter` 三个 utterance 生命周期方法各发 CTML 经 `Impulse.logos` → Articulator → shell → Head 命令:
  - `user_turn_opened` → `<reachy_mini:enter_listening/>`(incomplete barge-in impulse 携 logos)
  - `user_turn_closed` → 在 `opening_logos` 前拼 `<reachy_mini:exit_listening/>`
  - `user_turn_abandoned` → command-only impulse 携 `<reachy_mini:exit_listening/>`(原空操作占位)
  - Head 加 `enter_listening`/`exit_listening` 公开异步方法(包装 `_enter_listening`/`_exit_listening` 状态助手),WakenState 注册 CTML 命令(同 `set_idle` 位置)。
  - 延迟代价 ~200-500ms(等 ASR 出第一个 partial 触发 started),Head 姿态 100ms 级可接受。
- **ambient 通道不受按键闸门** —— ambient 是 Reachy 板载麦一直采,listener 的 ambient pipeline 不持闸门,持续消费。只 primary pipeline 持按键闸门。

## 已清卡点

### 2. turn_id 消费方 —— 已查清(2026-07-20)

grep `turn_id` 在 `.moss_ws/` + `src/` 全量引用:**无外部消费方**。

- 引用全在生产侧 + 契约层:`listener/main.py:98` `_current_turn_id`、`capture/gate.py`(生成)、`recognize/pipeline.py`(透传)、`contracts/utterance.py:52,75`(`UtteranceTopic/UtteranceSignal` 字段)、`audio/mic_key.py`+`mic_level.py`(字段)、`manifests/topics.py:16`(注释)、`listener/CLAUDE.md`(文档)
- ghost / desktop / reflex **零引用**
- 结论:既然零消费方,保留字段属于"为假想未来需求设计",直接删字段比 listener 自生更彻底。Key Decisions 已相应更新。

### 4. stdin 命令模式迁 listener

`run_stdin_reader`(stdin 命令模拟按键,无头测试用)随闸门一起迁 listener。listener 的测试入口支持 stdin 命令开闸/关闸/常开/静音。

## 已弃卡点(不查)

- ~~Zenoh 流行为 / queue 背压~~ —— 边界条件,先不探索,出问题再处理
- ~~keyboard 库 + macOS 输入权限~~ —— 部署提醒,不阻塞设计
- ~~VPIO 持续运行 CPU 成本~~ —— 不在本次考量范围

## 迁移映射

### audio_capture app 变化

| 当前 | 目标 |
|---|---|
| `capture/gate.py`(`GatedRoleAudioTransport` + `MicGate` + hotkeys + stdin) | `GatedRoleAudioTransport` 删(audio_capture 不再持闸门);`MicGate` + hotkeys + stdin 留在 framework/hearing/capture/gate.py 给 listener import |
| `capture/source.py` / `sources/` | 不动(纯采集) |
| `capture/config.py` 的 mic_mode 字段 | 删(迁 ListenerConfig) |
| `main.py` 装配 `GatedRoleAudioTransport` | 改为直接 `RoleAudioTransport`(无 gate 包装) |

### listener app 变化

| 当前 | 目标 |
|---|---|
| 无键盘监听 | import `framework.hearing.capture.gate` 的 `MicGate` + `start_hotkeys` + `run_stdin_reader`(hearing-app-migration 后再迁入 listener app 本地) |
| 订 MicKeyTopic 取 turn_id / mute flush | 删,改 listener 内部持按键状态 |
| `_ChunkFeeder` 的 mute_flush 机制 | 删,改 gate close 边沿直接 `abort_event.set()` |
| `UtteranceTopic.turn_id` 来自 mic_window | 删字段(零消费方,见 Key Decisions) |
| `_current_turn_id` 助手 | 删 |
| `ListenerConfig` 加 mic_mode 字段 | 闸门归 listener,初始态语义属 listener |

### ghost 变化

| 当前 | 目标 |
|---|---|
| `channel.py:190` 订 MicKeyTopic 调 `head.notify_mic_key` | 删订阅 + 删 import;Head 姿态改由 `ArbitrationAdapter` 发 CTML 经 Impulse.logos 触发 |
| `Head.notify_mic_key` 方法 | 删;加 `Head.enter_listening` / `Head.exit_listening` 公开异步方法(包装 `_enter_listening`/`_exit_listening`) |
| WakenState CTML 命令注册 | 加 `enter_listening` / `exit_listening` 命令(同 `set_idle` 位置) |
| `ArbitrationAdapter.user_turn_opened` | 加 `logos="<reachy_mini:enter_listening/>"` |
| `ArbitrationAdapter.user_turn_closed` | logos 改为 `"<reachy_mini:exit_listening/>" + opening_logos` |
| `ArbitrationAdapter.user_turn_abandoned` | 从空操作改为发 command-only impulse 携 `"<reachy_mini:exit_listening/>"` |
| `manifests/topics.py` 注册 MicKeyTopic | 删注册 |

### framework 变化

| 当前 | 目标 |
|---|---|
| `framework/audio/mic_key.py` | 删 |
| `framework/audio/__init__.py` 导出 MicKeyTopic | 删导出 |
| `framework/hearing/capture/gate.py` 的 `MicGate`(持 publish 回调 + turn_id) | 重构为纯状态机(去 publish 回调 / turn_id / `_publish_edge`) |
| `framework/hearing/recognize/pipeline.py` abort reason `"mute_flush"` | 改名 `"gate_closed"` |
| `framework/hearing/contracts/utterance.py` abort_reason 注释 | 更新 |

## 实施顺序(分 commit,每步全绿再进下一步)

1. **查卡点** —— Zenoh 流行为 + turn_id 消费方 + keyboard 库 + queue 背压 + VPIO 生命周期。卡点未清不实施。
2. **listener 加键盘监听 + 三态闸门 + audio_capture 删闸门** —— 放弃双轨(原 step 2+4 合并)。listener 自持 MicGate + hotkeys + stdin reader(软件静音:gate close 边沿触发 abort_event 替代 MicKeyTopic mic_mute 边沿);audio_capture 删 GatedRoleAudioTransport + hotkeys + stdin,改用 plain RoleAudioTransport 持续发 PCM。mic_mode 从 CaptureConfig 迁 ListenerConfig(闸门归 listener,初始态语义属 listener)。
3. **Head 聆听姿态切 UtteranceSignal** —— ghost channel.py 删 MicKeyTopic 订阅,ArbitrationAdapter 三个 utterance 生命周期方法发 CTML(经 Impulse.logos),Head 加 `enter_listening`/`exit_listening` 公开方法,WakenState 注册命令。
4. **MicKeyTopic 删除** —— framework/audio/mic_key.py 删,topics.py 删注册,`__init__.py` 删导出,MicGate 重构为纯状态机(连 publish 回调一起删),全仓 grep 清零。
5. **清理** —— mute_flush 机制删(feeder 改用 abort_event),abort reason 从 `"mute_flush"` 改名 `"gate_closed"`,turn_id 字段从 contracts/pipeline/listener 全删(已在 step 2 完成)。

## 验证

1. **listener 单测**:`cd .moss_ws/apps/sensors/listener && uv run pytest tests/ -v`(30 passed,本 feature 收官)
2. **audio_capture 单测**:`cd .moss_ws/apps/sensors/audio_capture && uv run pytest tests/ -v`(gate 测试随闸门删,本 feature 不留 audio_capture 侧 gate 测试)
3. **framework 测试**:`pytest tests/hearing/ tests/state/test_head_listening.py -v`(144 passed,含新 test_capture_gate + test_enter_listening_via_async_command)
4. **集成**:`moss apps test sensors/audio_capture` + `moss apps test sensors/listener` 双进程启动,audio_capture 日志出持续 PCM 流,listener 日志出按键闸门状态
5. **真机复测**(需用户在场,未跑):
   - PTT 按住右 Option → listener 出 utterance,Head 摆聆听姿态(经 UtteranceSignal started → Impulse.logos → CTML → Head.enter_listening,延迟 ~200-500ms 可接受)
   - 松开 → utterance 干净 abort(reason=gate_closed,同步停消费,不等 PCM EOF)
   - F1 常开 → 持续消费 PCM,ambient 噪声不触发 utterance(ASR 静音判停)
   - F2 静音 → 不消费 PCM,audio_capture 仍持续发(日志可验)
   - AEC 有效性:扬声器放 TTS 时 listener 不识别出回声(VPIO 持续运行,按键立即有效无收敛延迟)

## 风险与回退

**风险**:
- Zenoh 流行为未确认,可能导致 queue 背压或采集阻塞(卡点 1/5,已弃)
- macOS 输入监控权限跟 listener 进程,可能需重新授权(卡点 3,已弃不查)
- Head 聆听姿态延迟 ~200-500ms,真机感受可能比当前 mic_open 直触发慢(可接受,但要验证)
- AEC 持续运行的 CPU 成本未测(卡点 6,已弃)
- `user_turn_opened` 的 incomplete barge-in impulse 携 logos 是否真能触发 Articulator 派发 CTML —— 未经真机验证,若不派发则 enter_listening 不触发,需改用单独 command-only impulse

**回退**:
- 全部 git revert 即可(MicKeyTopic 删除是最后一步,之前可回退;step 2-5 已全部落地)

## Implementation Notes

### 2026-07-20 落地裁决

- **Impulse.logos 派发路径**:参考 `ArbitrationAdapter.interject` / `meta_command("stop")` 已有用法 —— `interject` 用 `ImpulsePrimitive.command_only(impulse, logos)` 派发 backchannel CTML,`meta_command` 用 `impulse.logos = ...` 派发停止确认语。`user_turn_opened` 走后者(incomplete barge-in impulse 携 logos),`user_turn_abandoned` 走前者(command-only impulse)。`user_turn_closed` 直接拼字符串到 `opening_logos` 前(complete impulse 已有 logos 派发路径)。
- **Head 命令注册位置**:只在 WakenState 注册(同 `set_idle`)。BoringState/AsleepState 不注册 —— 这些状态下 ghost 本来就不该应答用户,Head 不进聆听姿态是正确行为。原 `notify_mic_key` 跨状态直触发的设计反而有问题(睡着了也摆聆听姿态),新设计自然收敛到只在 WakenState 触发。
- **abort reason 改名**:`"mute_flush"` → `"gate_closed"` —— 机制已变(不再是 mute_flush event 而是 gate close edge),string 跟着改避免误读。契约层 `abort_reason` 是 free-form str(非 enum),改名无外部影响。`test_pipeline.py` 两个测试同步改名(`test_abort_on_mute_flush` → `test_abort_on_gate_closed`)。
- **MicGate 重构**:删 `publish` 回调 + `_turn_id` + `_publish_edge` + `unique_id` import + `MicKeyTopic` import。`apply()` 只更新状态机 + 记日志。边沿检测责任下移到 listener 的 `_gate_loop`(apply 前后对比 `is_open`,set/clear `gate_open_event`/`gate_close_event`)。
- **测试清理**:`test_capture_gate.py` 重写(去 MicKeyTopic 断言 + turn_id 断言,只验状态机真值表 + is_open);`test_head_listening.py` 的 `test_notify_mic_key_from_thread` 改为 `test_enter_listening_via_async_command`(直接 await `head.enter_listening()`,不再需要 `call_soon_threadsafe` 跨线程投递)。
- **`MOSS/manifests/topics.py` 注释**:保留一段说明 MicKeyTopic 退役原因 + 日期,替代直接删 import 行 —— 让未来 grep `MicKeyTopic` 的人能找到退役上下文。

### 待办

- 真机复测(§验证 5)—— 用户在场跑一遍 PTT/常开/静音 + AEC 有效性
- `listener/CLAUDE.md` 的 "MicKeyTopic — primary 订阅,用于 turn_id + mute flush" 一段过时,需后续 cleanup(与 hearing-app-migration 合并处理)