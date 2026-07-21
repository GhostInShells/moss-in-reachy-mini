---
created: 2026-07-21
depends:
- hearing-app-migration
description: listener main.py 重构:main 嵌套太深(main→gather→pipeline→while→run_once) 每层都夹装配+运行;热词等
  ASR 实例化细节散在 main;MicGate 接线绕 (pynput→emit→queue→_gate_loop→events→_watch_close→abort)看不懂怎么起作用;
  期望 main 简化为 1,2,3...N 步骤的抽象调用。
milestone: null
priority: P1
status: completed
status_note: '2026-07-21 深度简化: run_pipeline 消除→main 内直接装配+run; Pipeline 自持
  stream/ASR/gate 生命周期,run() 零参数自循环; _create_asr_backend 去耦合
  PersonRegistry→hotwords 外部构建传入; SpeakerIdentityService→VoiceprintSpeakerAttributor
  显式继承 SpeakerAttributor; unique_id 删除; ListenerConfig 新增 stale_seconds/
  silence_timeout 字段; Pipeline 收 config 替代散 float 参数。ContextualVolcengineASRConfig
  YAML 化: conf_name()+resolve(), hotwords 移入 ASR 构造参数, 新增 volcengine_asr.yml。
  run() 双层 while 摊平为单层(_reset() 惰性状态管理); ListenerConfig.asr_backend
  默认 volcengine 替代 funasr; run_once() 删除合并入 run(); __aenter__/__aexit__
  → start()/stop(); 四参数非可选(attributor/transport/session/gate); transport 类型
  AudioTransport 替代 SourceAudioTransport; self._deliberate 消除→显式参数透传;
  ChunkReader 从 __init__.py 导出移除; _ChunkReader 闭包→_read_chunk 方法 +
  Callable/Awaitable 类型别名删除 + _iter_rest 签名简化; _LOGGER 模块全局→构造参数注入。8 绿。'
title: Listener Main Simplify
updated: '2026-07-21T23:59:59'
---

# Listener Main Simplify

> Use `moss features set-status listener-main-simplify <status> -m "note"` to update state.

## Motivation

`listener/main.py`(401 行)hearing-app-migration 后虽然比 Phase 5 前 1157 行的上帝循环好太多,但仍然拧巴——归纳为三条根因、11 个具体问题。本次不重写架构,只做结构整理,让 main 简化为"1, 2, 3...N 步骤"的抽象调用,把装配细节挪到各自归属的子模块。

目标判断标准:读 main.py 能一眼看出 listener 进程做了哪几件事;MicGate 的作用机制不用追 5 层闭包就能看懂;ASR 实例化相关细节(热词、backend 选择)不出现在 main。

## 四个问题

### 问题 1:嵌套太深,每层夹装配+运行

现状调用链:

```
main(matrix)
├── [装配] cfg_store / identity / hotwords / speaker / gate    (148 行平铺)
└── asyncio.gather(run_pipeline(role=primary), run_pipeline(role=ambient))
    └── run_pipeline(role, 11 个 kwargs)
        ├── [装配] transport / source / consumer / asr / sink / pipeline
        └── while True:
            ├── [装配] abort_event / close_watcher / feeder
            └── pipeline.run_once(feeder.read, abort_event)
```

4 层嵌套,每层都夹装配+运行。单看每层都合理,叠起来读要在脑里维护四个上下文(main 装配 / run_pipeline 装配 / while 状态 / run_once 执行)。

**方向**:装配与运行分离。main 只看到装配产物 + run,run_pipeline 只看到装配产物 + while。装配抽函数,运行留主流程。

### 问题 2:热词等 ASR 实例化细节散在 main

现状 `main.py:153-159` 构造 static_hotwords(PersonRegistry 人名 + AsrHotwordsConfig.words 去重保序),然后 258 行传给 run_pipeline → 310 行传给 `_create_asr_backend` → 109/118 行喂给 ASR 构造器。热词完全是 ASR 实例化的内部细节,main 不该关心。

**方向**:热词构造搬进 ASR 创建。`_create_asr_backend` 升级签名,内部读人名 + yml。更进一步把 ASR 工厂搬出 main.py,进 `recognize/backends/__init__.py` 或新 `asr_factory.py`,main 只调 `create_asr(backend, cfg_store, identity, logger)`。

### 问题 3:MicGate 看不懂怎么起作用

现状 `main.py:192-242`(50 行)接线:

```
pynput 回调(自己线程) → emit(cmd) → call_soon_threadsafe → gate_events queue
                                                          ↓
                              _gate_loop(asyncio task)从 queue 取 cmd
                                                          ↓
                              gate.apply(cmd) + 比对 is_open 前后
                                                          ↓
                              set/clear gate_open_event / gate_close_event
                                                          ↓
                              run_pipeline 里 await gate_open_event.wait()
                              run_pipeline 里 _watch_close task 监 gate_close_event
                                                          ↓
                              abort_event.set()
                                                          ↓
                              pipeline 在 ASR segment 边界检测 abort
```

5 层转发(pynput→emit→queue→gate_loop→events→watcher→abort),状态分散在 `gate.is_open` + `gate_open_event` + `gate_close_event` 三处手动同步。读代码要追 5 个闭包/变量才能拼出"按 F1 开麦、按 F2 静音、按右 Option PTT"这一件事。

**方向**:MicGate 重新设计 API,封装 pynput/stdin/event 同步。main 只看到:

```python
gate = MicGate(logger=..., initial_open=...)
await gate.start()                              # 内部起 pynput + stdin + 状态机 task
await gate.wait_open()                          # 阻塞直到开
gate.on_close(lambda: abort_event.set())        # 注册关边沿回调
await gate.stop()                               # 内部 cancel 所有 task
```

状态机内部化,gate.is_open 单一真相源;event / queue / pynput 全藏进 gate。

### 问题 4:role 字符串驱动过多条件分支

role 字符串从 main 一直穿透到 sink 底层,驱动了 6 处条件分支:

```
main → (if "primary" in roles) → gate 装配
    → asyncio.gather for role in roles:
        stale_seconds = 3.0 if role == "primary" else 300.0    (1)
        gate=gate if role == "primary" else None                (2)
        gate_open_event=... if role == "primary" else None      (3)
        gate_close_event=... if role == "primary" else None     (4)
        → run_pipeline(role, gate, gate_open, gate_close, ...)
            → create_sink(role=role)                            (5)
                → if role == "ambient" → AmbientSink
                → 内部 self._role 拼 meta.creator               (6)
            → while: if gate is not None and not gate.is_open... (2 续)
```

primary 和 ambient 的实际差异只有三点:**有/无 MicGate**、**speaker_name 命名方式**、**stale_seconds**。但用 role 字符串做条件分支,每层都要 if-else,参数透传越来越长(11 个 kwargs)。sink 最明显——`create_sink(role=role)` 先根据 role 选类,再把 role 传进构造器存为 `self._role`,两处分支但本质只影响一个 meta.creator 字符串。

**方向**:不做 role 字符串条件分支,直接两个装配函数,各管各的,直线无分支:

```python
primary = PrimaryPipelineAssembly(...)
ambient = AmbientPipelineAssembly(...)
tasks = [primary.run()]
if assembly.ambient_enabled:
    tasks.append(ambient.run())
await asyncio.gather(*tasks)
```

`PrimarySink` / `AmbientSink` 各自独立实例化,不用工厂 + role 字符串绕;primary 有自己的 gate,ambient 不需要 None 占位参数。

### 问题 5:main 期望简化为 1, 2, 3...N 步骤

综合问题 1-4,期望 main 最终形态:

```python
async def main(matrix: Matrix) -> None:
    assembly = ListenerAssembly.build(matrix)
    primary = PrimaryPipelineAssembly(assembly)
    ambient = AmbientPipelineAssembly(assembly) if assembly.ambient_enabled else None
    await asyncio.gather(primary.run(), ambient.run() or asyncio.sleep(0))
```

main 只看到 1.(装配) 2.(并发跑),两步骤。装配细节(MicGate / hotwords / ASR / sink)全在各 Assembly 内部,main 不关心。

### 问题 6:identity 子系统 4 个类在 main 平铺

`main.py:140-149`:

```python
identity_storage = matrix.workspace.runtime().sub_storage("identity")
person_registry = PersonRegistry(identity_storage)
profile_store = ProfileStore(identity_storage)
voice_recognizer = VoiceRecognizer(identity_storage, person_registry)
identity_service = IdentityService(profile_store, [voice_recognizer], person_registry)
```

实际只取走了两样东西:`resolve_name` 函数(给 hotwords 填人名)和 `voice_recognizer`(给声纹 repo 做持久声纹查询)。PersonRegistry / ProfileStore / VoiceRecognizer / IdentityService 四层全摊在 main 面前,main 不该知道这些内部拓扑。

**方向**: `identity = setup_identity(matrix)`,返回一个简单工厂对象,暴露 `resolve_name()` + `voice_recognizer` 两个口。内部 4 层拓扑藏进去。

### 问题 7:SpeakerIdentityService 装配混在 gather 参数里

`main.py:255-257`:

```python
speaker_service=SpeakerIdentityService(
    shared_backend, repo=voiceprint_repo, session_id=unique_id()
),
```

`unique_id()` 有副作用(每次调返回不同 id,给每 role 独立 session),语义对列表推导每迭代创建不同实例。但嵌在 `asyncio.gather` 调用参数里,似普通传参实为装配。应该提前建好 speaker_service 列表,不嵌在 gather 里。

### 问题 8:资源清理分属两层 finally

main 的 finally(267-271)清 gate 任务 + hotkey listener;run_pipeline 的 finally(395-397)清 consumer + asr。读的人追两个 finally 才确认"资源干净了"。ECAPA 模型加载无显式 unload(可接受但不对称)。

**方向**:各层清理各层资源,但 main 不应持有 gate 的 task/listener 指针——gate.stop() 应该内部自己做清理,main 只调 `await gate.stop()`。

### 问题 9:全局共享 vs per-role 独立,装配散布三个层级

| 在哪建 | 对象 |
|--------|------|
| main 全局 | ECAPA 模型、identity、cfg_store、hotwords |
| gather 参数(混合) | speaker_service(per-role 独立 session) |
| run_pipeline 内 | transport、consumer、asr、pipeline、sink |

三类装配散在三个层级,读的人要逐层追踪变量来源。

**方向**:全局装一坨(共享基础设施),per-role 装一坨(独立 pipeline),两坨分开。Assembly 对象就是"全局共享那坨",PipelineAssembly 就是"per-role 那坨"。

### 问题 10:`_on_signal` 闭包捕获变量,调用时机藏 pipeline.py

`main.py:314-318`:

```python
def _on_signal(sig: HearingSignal) -> None:
    signal = sig.to_signal(stale_timeout=stale_seconds)
    matrix.session.add_signal(signal)
```

读 main 的人只知道这个闭包传给 create_pipeline,什么时候被调用要去看 pipeline.py。本质是 pipeline 需要"发信号"的能力,注入方式是 lambda 闭包,非类型安全接口。

**方向**:闭包抽成名命函数 `_publish_utterance_signal`,或给 pipeline 注入 `SignalPublisher` 协议(如果将来 pipeline 有多种 produce 行为)。

### 问题 11:`dotenv.load_dotenv()` 副作用在 import 区

`main.py:29-30`:

```python
import dotenv
dotenv.load_dotenv()
```

wheel 的 VOLCENGINE_BM_ASR_* env 需要,但模块 import 时执行副作用,违背 Python 惯例。

**方向**:移进 `main()` 函数开头。或者因为 listener app 号称"零 env,仅依赖 wheel-level env",这个 dotenv 应该属于 asr factory 的内部行为,随 asr 工厂搬出 main.py。

### Root Cause 归纳

11 个问题归结为三条根因:

| 根因 | 涉及问题 |
|------|---------|
| **装配和运行没分离** | #1(嵌套夹装配) #5(main 不能步骤化) #7(speaker_service 装配在 gather 里) #9(装配散三层) |
| **条件分支(role 字符串)穿透多层** | #4(role 驱动 6 处 if-else) #2(热词散 main—本质是"双后端差异"泄漏) #6(identity 4 类平铺—本质是"共享基础设施"没封装) |
| **子系统边界不清** | #3(MicGate 接线裸露) #8(资源清理跨层) #10(on_signal 闭包) #11(dotenv 副作用) |

重构时按这三条根因分三拨进行,比按 11 个问题逐个改更高效。

本次重构直接在本文档记录设计与实施,未单独开 design/ 文档。

## Key Decisions

<!-- 待讨论清楚后回写 -->

## 实施顺序

10 步，按依赖关系和风险从低到高排列。每步一个 commit，完成后跑 `uv run pytest tests/ -v` 确认 64 passed 基线不破。

### Step 1: #11 dotenv 副作用移入 main() ✅

**依赖**: 无 | **风险**: 零 | **预计改动**: main.py 2 行

`dotenv.load_dotenv()` 从模块级 import 区移到 `main()` 函数开头。`import dotenv` 保留模块顶部，仅 `load_dotenv()` 调用入 `main()` 第一行。

### Step 2: #10 _on_signal 闭包 — 跳过

**原因**: 4 行闭包抽成模块函数 + `functools.partial` 绑定参数，只是把闭包捕获换成 partial 绑定，没解决实质问题（调用时机藏在 pipeline.py），反而多一层 indirection。真正的修复（`SignalPublisher` 协议注入 pipeline）属于更大的设计变更，当前阶段不做。留到将来 pipeline 有多种 produce 行为时再动。

### Step 3: #6 identity 子系统封装 — 跳过

### Step 4: #9 共享基础设施 → Assembly 对象 — 跳过

**原因**: Step 3 跳过后无 identity 封装产物可归拢。且 Step 11(PCM 消费简化)已大幅减少 run_pipeline 内装配对象数量(transport/source/consumer 三个对象消失)，Assembly 的紧迫性下降。全局共享对象(ECAPA/identity/cfg_store)仍平铺在 main 但数量可控，留待后续 identity 封装时一并归拢。

### Step 5: #7 speaker_service 装配出 gather — 跳过

**原因**: `unique_id()` 副作用藏在 gather 表达式里不够理想，但仅影响可读性不影响正确性(每 role 仍得独立 session_id)。后续若做 Assembly 对象归拢可一并收。

### Step 8: #8 资源清理随 MicGate 新 API 自然解决 ✅

**依赖**: Step 7 | **风险**: 低 | **实际改动**: main.py finally 从 4 行手动 cancel/stop 缩为 `gate.stop()` 一行。run_pipeline finally 从 `consumer.close()` 变为 `stream.__aexit__()`(PCM 消费简化后)。资源清理不再跨两层 finally。

### Step 9: #1+#5 装配与运行分离 + main 步骤化 — 部分通过 Step 11 实现

**依赖**: Step 4, 5, 7 | **实际改动**: 未按原设计创建 PipelineAssembly dataclass，但通过以下变更大幅简化了 run_pipeline:

- **Step 11(PCM 消费简化)**: 5 层消费链→1 层 `matrix.session.get_stream()`，删 transport/source/consumer 三个装配对象
- **`_ChunkFeeder` → `read_chunk` 内联闭包**: 删 50 行类，per-utterance 的 feeder.start()/stop() 生命周期消失
- **`create_pipeline` 内联**: 删工厂函数，`HearingPipeline(...)` 直接在 run_pipeline 构造
- **`pipeline_assembly.py` → `_pcm.py`**: 纯工具模块，只保留 `_resample` + `_unpack_pcm`

run_pipeline 从 401 行缩至约 110 行，装配与运行虽未完全分离到不同对象，但装配步骤已大幅减少且全部集中在函数前半部，读起来是清晰的"先装配、后 while True"两段式。

### Step 10: #4 + sink 激进删除 ✅

### Step 6: #2 热词搬入 ASR 工厂 ✅

**依赖**: 无（跳过 Step 3 后直接做） | **风险**: 中 | **改动**: main.py ~25 行

`_create_asr_backend` 签名升级：`static_hotwords: list[str]` → `person_registry: PersonRegistry` + `resolve_name` callable。内部从 PersonRegistry 人名 + AsrHotwordsConfig.words 构造 hotwords 并去重。main.py 的 hotwords 构造块（~10 行）消失，log 随工厂内部化。注意：hotwords 现在 per-pipeline 构造（`_create_asr_backend` 在 `run_pipeline` 内调用），有轻量重复但无害，后续 `run_pipeline` 重构时 ASR 可提为全局单例。

### Step 7: #3 MicGate API 重设计 ✅

**依赖**: 无 | **风险**: 高 | **改动**: gate.py +47 行, main.py -45 行, test_gate.py 零改动（核心状态机接口不变）

**核心变更**: MicGate 从"纯状态机 + 调用方手动接线"升级为自包含 API。

新 API：
```python
gate = MicGate(logger=..., initial_open=...)
await gate.start()       # 内部起 pynput hotkeys + stdin reader + _gate_loop task
await gate.wait_open()   # 阻塞直到开麦
gate.on_close(callback)  # 注册关边沿回调（替换 _watch_close task + abort_event）
gate.stop()              # 内部 cancel task + stop hotkey listeners
```

内部化：`gate_events` queue、`_gate_loop` task、`gate_open_event`/`gate_close_event` asyncio.Event、`emit()` 闭包、`start_hotkeys()`/`run_stdin_reader()` 调用。

main.py 受益：
- gate 接线从 ~35 行缩为 3 行（`MicGate(...)` + `await gate.start()` + log）
- `run_pipeline` 签名 3 参→1 参（`gate` only）
- `run_pipeline` 内 `_watch_close` task 管理消失，改为 `gate.on_close(lambda)` / `gate.on_close(None)`
- finally 4 行手动清理 → `gate.stop()`

`start_hotkeys`/`run_stdin_reader` 保留为 gate.py 模块级函数（内部实现），移出 `__all__`。

### Step 8: #8 资源清理随 MicGate 新 API 自然解决

**依赖**: Step 7 | **风险**: 低 | **预计改动**: main.py ~5 行

Step 7 后 `gate.stop()` 内部做清理，main 的 finally 从：
```python
for task in gate_tasks:
    task.cancel()
for listener in hotkey_listeners:
    listener.stop()
```
变为：
```python
if gate:
    await gate.stop()
```

### Step 9: #1+#5 装配与运行分离 + main 步骤化

**依赖**: Step 4, 5, 7 | **风险**: 中高 | **预计改动**: main.py ~60 行

`run_pipeline` 拆分：
- **装配部分** → `PipelineAssembly` dataclass（transport/source/consumer/asr/pipeline/sink 的创建）
- **运行部分** → `PipelineAssembly.run()` async method（while True 循环 + gate 交互 + abort 机制）

main 最终形态：
```python
async def main(matrix: Matrix) -> None:
    assembly = ListenerAssembly.build(matrix)
    primary = PipelineAssembly(assembly, role="primary", gate=gate)
    ambient = PipelineAssembly(assembly, role="ambient", gate=None) if assembly.ambient_enabled else None
    tasks = [primary.run()]
    if ambient:
        tasks.append(ambient.run())
    await asyncio.gather(*tasks)
```

### Step 10: #4 + sink 激进删除 ✅

**依赖**: Step 7 | **风险**: 中高 | **改动**: sinks.py 删除(-119), pipeline.py +33/-20, pipeline_assembly.py +6/-15, main.py -10, test_pipeline.py +18/-20

三件事一起做:

**A. sinks.py 整体退役。** 四层继承(ABC→_SpeechPublishingSink→PrimarySink/AmbientSink)包裹 3 行业务逻辑(transport.pub_topic + ambient 命名), on_started/on_partial/on_aborted 全是空操作。删除 119 行。

**B. pipeline 直接注入 transport + session。** 删掉 `on_topic`/`on_signal` 回调参数, 改为构造时注入 `transport`(发 SpeechTopic) + `session`(发 Signal) + `stale_seconds`(传 `to_signal`)。`_emit` 从 async 变 sync(session.add_signal 是同步的)。`_finalize` 内联 ambient 匿名命名逻辑(3 行 if 分支)。

**C. main.py 受益。** 删 `from sinks import create_sink`, 删 `_on_signal` 闭包, 删 `sink = create_sink(...)`, `create_pipeline()` 调用从 7 参简化为 6 参(传入 transport/session/stale_seconds 替代 on_topic/on_signal)。

测试更新: `_FakeTransport` + `_FakeSession` 替身替代 lambda 回调观察管道行为, 通过 `signal.metadata["utterance"]["kind"]` 检查事件序列。

### Step 11: PCM 消费 5 层→1 层 + _ChunkFeeder 退役 ✅

**依赖**: 无 | **风险**: 中 | **改动**: main.py -40 行, pipeline_assembly.py → _pcm.py(纯工具 39 行)

**核心变更**: 原来 listener 消费 audio_capture 的 PCM 流要经过 5 层:
`RoleAudioTransport` → `MiniAudioCaptureSource`(工厂) → `MiniAudioSequentialConsumer` → `unpack_chunk` → `_ChunkFeeder`(pump+Queue+重采样)

全部替换为:
```python
stream = matrix.session.get_stream(f"audio/pcm/{role}", maxsize=128)
await stream.__aenter__()

async def read_chunk():
    try:
        sample = await stream.__anext__()
    except StopAsyncIteration:
        return None
    samples, rate = _unpack_pcm(sample.payload)
    return _resample(samples, rate)
```

同时 `pack_chunk` 升级 v2 自描述格式(meta 含 rate/channels/dtype 三键)，`_unpack_pcm` 从包自身取采样率，不再硬编码 44100 或查配置。

**删除的 import/对象**: `AudioTransport`, `MiniAudioCaptureSource`, `RoleAudioTransport`, `AudioCaptureConfig`(消费用), `MiniAudioSequentialConsumer`, `_ChunkFeeder`(50 行类), `create_pipeline`(工厂函数)

**测试**: 60 passed, 无新增失败。test_pipeline.py 同步更新(Step 10 遗留)。

## 风险与回退

**风险**:
- MicGate API 重设计会动 `gate.py` + `main.py` + 可能 `test_gate.py`,改动面不小
- 装配抽函数后调用链变长,若抽象不当反而更难读(过度抽象风险)
- 热词搬进 ASR 工厂后,测试 fixture 可能要跟着调(原来 main 直接拿 static_hotwords)

**回退**:
- 分 commit:每个问题一个 commit,可独立回退
- 测试保护:listener tests/ 现有 64 passed 是基线,每步保持全绿

## Implementation Notes

### 实际交付 vs 原计划

| 原步骤 | 状态 | 说明 |
|--------|------|------|
| Step 1 (#11 dotenv) | ✅ | `load_dotenv()` 移入 `main()` |
| Step 2 (#10 on_signal) | 跳过 | 4行闭包换 partial 无实质改进 |
| Step 3 (#6 identity) | 跳过 | 留后续 identity 封装时一并做 |
| Step 4 (#9 Assembly) | 跳过 | Step 3 跳过后无封装产物可归拢 |
| Step 5 (#7 speaker_service) | 跳过 | 可读性问题，留后续 Assembly 归拢 |
| Step 6 (#2 热词) | ✅ | `_create_asr_backend` 内部消化 PersonRegistry |
| Step 7 (#3 MicGate) | ✅ | 封装 pynput/stdin/event，main 接线 35→3 行 |
| Step 8 (#8 资源清理) | ✅ | `gate.stop()` 一行清；`stream.__aexit__()` 替 `consumer.close()` |
| Step 9 (#1+#5 装配分离) | 部分 | 未做 PipelineAssembly dataclass，但通过 Step 11 大幅简化 run_pipeline |
| Step 10 (#4 sink) | ✅ | sinks.py 退役，pipeline 直注 transport/session |
| Step 11 (PCM 消费) | ✅ | 新增：5层消费链→1层 `get_stream()`，`_ChunkFeeder`→闭包，v2 自描述 PCM |

### 最终 main.py 状态

- `main()`: ~120 行，共享资源初始化(identity/hotwords/ECAPA/gate) + 装配循环 + `asyncio.gather(*(p.run() for p in pipelines))`
- **`run_pipeline` 已消除**——装配和运行全部在 `main()` 内，不经过独立函数
- `HearingPipeline.run()`: 零参数自循环，扁平单层 while，内部采样 `gate.is_open`、内联 `_read_chunk`，`_reset()` 惰性状态管理
- 测试: 8 passed（pipeline 单测，Event-based `_collect` 替 `run_once`）

### 深度简化(2026-07-21，本日交付)

在原 Step 1-11 基础上，进一步消除剩余的间接层:

**消除 `run_pipeline` 函数。** `main()` 内直接用 `_run_source` 闭包→进一步发现 Pipeline 应该自己持有 stream/ASR/gate 生命周期，闭包也不需要。最终:

```python
# 装配
for source in listener_cfg.sources:
    asr = _create_asr_backend(...)
    p = HearingPipeline(asr=asr, config=listener_cfg, source=source, ..., gate=gate)
    await p.start()
    pipelines.append(p)

# 运行
await asyncio.gather(*(p.run() for p in pipelines))
```

**`HearingPipeline` 自持生命周期:**
- `__init__`: 通过 `transport.sub_pcm_stream()` 订阅 PCM 流，注入 `session`/`gate`
- `start()`/`stop()`: 管理 stream + ASR 生命周期（原 `__aenter__`/`__aexit__`，改名去 Python 魔术方法歧义）
- `run()`: 零参数——内部 `self._gate.is_open` 快照 deliberate，内联 `_read_chunk` 闭包
- `run_once()` 已删除：单 utterance 逻辑直接内联入 `run()` 扁平循环

**`_create_asr_backend` 去耦合 PersonRegistry:**
- 签名从 `(backend, cfg_store, logger, person_registry, resolve_name)` → `(backend, cfg_store, hotwords, logger)`
- 热词构建（PersonRegistry 人名 + asr_hotwords.yml 合并去重）上移到 `main()` 共享资源初始化区
- `resolve_name` 不再穿透 ASR 工厂

**`SpeakerIdentityService` → `VoiceprintSpeakerAttributor`:**
- 显式继承 `SpeakerAttributor` ABC，不再鸭子类型
- 类名反映本质：声纹归因器，不是模糊的"服务"

**`ListenerConfig` 收编散落常量:**
- 新增 `stale_seconds`(默认 3.0) 和 `silence_timeout`(默认 5.0)
- Pipeline 收 `config: ListenerConfig` 替代散 float 参数

**删除冗余:**
- `unique_id` import 删除(`VoiceprintSpeakerAttributor` 自己生成 session_id)
- `SpeakerAttributor` import 删除(不再有 `run_pipeline` 签名需要它)

### 关键架构决定

- **不做 Assembly dataclass**: Pipeline 自己持有全部生命周期后，Assembly 对象的必要性消失——`main()` 里的装配循环就是天然的 assembly
- **v2 自描述 PCM 包**: `_unpack_pcm` 从包 meta 取 rate/channels/dtype，listener 不再需要知道 audio_capture 的采样率配置，两端解耦
- **`_pcm.py` 命名**: 下划线前缀表示 listener 内部模块，不对外暴露
- **Pipeline 持有 gate 而非 `is_deliberate` 回调**: gate 是 listener 级共享对象，Pipeline 持有引用直接读 `gate.is_open`，比每轮传 lambda 更直接

### ContextualVolcengineASRConfig YAML 化 (2026-07-21)

将 `ContextualVolcengineASRConfig` 改为与 `FunASRConfig` 同模式——从 YAML 文件读取配置，hotwords 作为 ASR 直接构造参数而非 config 字段。

**动机**: `_create_asr_backend` 中 volcengine 路径硬编码 `ContextualVolcengineASRConfig(sample_rate=16000, end_window_size=700, hotwords=hotwords)`，而 funasr 路径走 `cfg_store.get(FunASRConfig)`。两后端配置方式不统一；且 hotwords 本质是运行时数据（每进程一份），不该混在静态配置里。

**变更**:

- `ContextualVolcengineASRConfig`:
  - 删除 `hotwords` 字段
  - 新增 `conf_name()` → `"volcengine_asr"`（对接 `ConfigStore.get()`）
  - 新增 `resolve()` 方法（`ConfigType` 兼容的 `$VAR` 解析，与 wheel `resolve_env` 等价）
- `_build_corpus(cfg, hotwords)` / `create_init_request(uid, config, hotwords)`: hotwords 从参数传入
- `ContextualVolcengineASR.__init__`: 新增 `hotwords` 参数，存为 `self._hotwords`；`recognize()` 降级重连的 save/restore 从 `self._config.hotwords` 改为 `self._hotwords`
- `main.py`: volcengine 路径 `cfg_store.get(ContextualVolcengineASRConfig)` + `ContextualVolcengineASR(config=..., hotwords=hotwords, logger=...)`，与 funasr 路径 `cfg_store.get(FunASRConfig)` + `FunASRWebSocket(config=..., hotwords=hotwords, logger=...)` 完全一致
- 新增 `configs/volcengine_asr.yml`，包含 appid/token/url/model_name/end_window_size 等 17 个字段及默认值

**测试**: 16 个 volcengine 测试（5 ctx + 11 resilience）全部适配新接口，通过。

### HearingPipeline.run() 双层 while 摊平 (2026-07-21)

`run()` 原为双层 `while True` 嵌套：外层管理 utterance 生命周期（创建 ID、重置 turn_policy、初始化状态），内层处理单个 utterance 的 chunk 流（silence 检测、读 PCM、喂 ASR、判停）。内层 `break` 的四种情况（silence / 无音频 / final segment / turn_policy complete）全部回到外层重置状态后重进。外层本质上只是"状态重置 + 重试"的 wrapper。

**变更**: 摊平为单层 `while True`，用 `_reset()` 局部函数在终态/异常后复位状态。

关键行为差异：
- **utterance_id**: 惰性创建——首个音频块到达时才生成（原外层每轮预创建，空转也浪费 UUID）
- **deliberate**: 每轮迭代读最新 `gate.is_open`（原在外层快照，整个 utterance 不变）。关麦 mid-utterance 的后续信号即时反映当前状态，比快照更正确
- **silence 检测**: 仅 `started=True` 时检查（原 `not started` 时也走到 `break` 触发无谓重置）
- **`peek is None`**: 统一 sleep continue（原 `not started` → break 外层重置，`started` → sleep continue 内层）
- **异常处理**: `CancelledError` 透传不变；非取消异常 abort 当前 utterance + `_reset()` 后继续循环（与原内层 try/except→外层继续 语义等价）

**测试**: 8 个 pipeline 测试全绿，无回归。测试从 `run_once(_chunk_reader())` 迁移为 Event-based `_collect(pipeline, chunks)` 模式，`_FakeStream` 注入 PCM + `_hooked_add_signal` 同步检测终态信号，替代轮询避免事件循环争抢。

### 类型安全与 API 收尾 (2026-07-21，本会话)

摊平完成后进一步清理剩余的类型和 API 问题：

- **四参数非可选**: `attributor`/`transport`/`session`/`gate` 去 `| None` 默认，全部必传
- **`transport` 类型**: 从具体 `SourceAudioTransport` 改为抽象 `AudioTransport`（PCM 消费的契约是 `sub_pcm_stream()`，不需要 source_name 后缀）
- **`__aenter__`/`__aexit__` → `start()`/`stop()`**: 去 Python 魔术方法歧义，显式生命周期管理
- **`self._deliberate` 消除**: 不再用成员变量隐式传状态，`deliberate` 作为显式 `bool` 参数透传 `_emit`/`_finalize`/`_abort`
- **`run_once()` 删除**: 单 utterance 逻辑完全内联入 `run()` 扁平循环，无单独方法
- **`ChunkReader` 导出清理**: `recognize/__init__.py` 移除已删除的 `ChunkReader` 导出
- **`_pcm.py` → `_pcm.py`**: 无变化，保持 listener 内部模块

### ListenerConfig.asr_backend 默认 volcengine (2026-07-21)

`asr_backend` 默认值从 `"funasr"` 改为 `"volcengine"`。volcengine 是线上默认后端，funasr 为自托管备选。三处同步更新：`listener_config.py` 代码默认、`main.py` 注释、`listener.yml` 注释。yml 自身已显式写 `asr_backend: volcengine`，运行时行为不变——改的是无 yml 或 yml 不写此字段时的回退值。

### _ChunkReader 闭包→方法 + Logger 注入(2026-07-21)

深度简化后 `HearingPipeline` 内部剩余两个可简化点：

**_ChunkReader 闭包提取为方法**。原 `_read_chunk` 是 `run()` 内部的闭包，通过
`_ChunkReader` 类型别名(`Callable[[], Awaitable[np.ndarray | None]]`)传给
`_iter_rest`。闭包存在仅因为历史原因(`run_once` 时期的外部注入)，`run()` 摊平后
`_read_chunk` 始终从 `self._stream` 读取，不再需要闭包捕获。改为 `_read_chunk`
实例方法，`_ChunkReader` 类型别名与 `Awaitable`/`Callable` import 一并删除。
`_iter_rest` 签名从 `(reader, first, held_audio)` 简化为 `(first, held_audio)`，
内部直接 `await self._read_chunk()`。

**Logger 注入**。模块级 `_LOGGER` 删除，改为构造参数
`logger: Logger | None = None`，默认
`logging.getLogger("moss.hearing.recognize").getChild(source)`。消除模块级全局状态，
且修复了部分代码路径用模块级 `_LOGGER` 而另一些用 `self._logger` 的不一致。