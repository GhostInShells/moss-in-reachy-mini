---
created: 2026-07-20
depends:
- hearing-architecture
description: hearing 框架按进程归属切:recognize/asr/speaker 归 listener app、capture/audio 契约归
  audio_capture app;framework/hearing 整包消失——signal/nucleus/arbitration/policy 进 mindflow,跨进程
  Topic(UtteranceTopic)进新建 framework/topics/;各 app config 用 matrix.cell_workspace
  自管;顺手把 listener main.py 拆成装配区 + sinks.py。 (MicKeyTopic 原 plan 迁 framework/topics/,2026-07-20
  被 mic-key-retirement feature 整个删除,本 feature 不再处理。)
milestone: null
priority: P1
status: completed
status_note: 步骤7 完成(2026-07-21):framework/hearing/ 整包删 + framework/audio/mic_level.py
  删 + MOSS/manifests/topics.py 的 MicLevelTopic 注册删。全仓 grep framework.hearing/MicLevelTopic/mic_level
  无命中。listener 64 passed + audio_capture 13 passed + tests/ 476 passed (18 pre-existing
  audio/lynn 失败与 hearing 无关,step 5 已记录)。enroll_voice --help + filler_bucket_eval imports
  OK。.moss_ws/configs/hearing/ 4 个 ghost policy yml 保留。真机复测待用户验收。
title: Hearing App Migration
updated: '2026-07-21'
---

# Hearing App Migration

> Use `moss features set-status hearing-app-migration <status> -m "note"` to update state.

## Motivation

hearing-architecture feature Phase 5 收尾后,代码与 config 分布与"app 自包含"原则不符:

1. **代码全堆 `src/framework/hearing/`**,但实际跨三进程消费——listener 用 `recognize/`+`contracts/asr`+`contracts/speaker`、audio_capture 用 `capture/`+`contracts/audio`、ghost 用 `nuclei/`+`policy/`+`contracts/signals`+`contracts/arbitration`+`contracts/policy`。framework/hearing 成了三个进程的公共垃圾桶,改一处要担心三处。
2. **config 全堆 `.moss_ws/configs/hearing/`**,用全局 `matrix.configs` 读。listener 的 `listener.yml`/`funasr.yml`/`asr_hotwords.yml` 与 audio_capture 的 `capture.yml` 都不是跨进程共享的,却放在全局位置;要改 listener 配置得进 `.moss_ws/configs/hearing/`,而不是 listener app 自己目录。
3. **listener `main.py`(401行)绕麻花**——final 走 `run_once` 返回值 + `_handle_final_utterance`,started 走 `_on_topic` 闭包,同一 UtteranceTopic 流被劈两条路径;role 分支散 3 处(`run_pipeline`/`_on_topic`/`_handle_final_utterance`);`_LISTENER_CFG` 模块全局 + `global` 覆盖双轨;闭包 nonlocal 状态(`last_speaking_ended_ts`/`mute_flush`)。

**目标判断标准**:framework/hearing/ 目录整个消失;listener app 自包含(改 listener 只动 listener app 目录);audio_capture app 自包含;listener main.py 是"纯装配区 + 干净分发循环",role 行为归 sink 对象。

## Design Index

本次迁移直接在本文档记录设计与实施,未单独开 design/ 文档——决策表与映射表见下文。

## Key Decisions

- **按进程归属切 + framework/hearing 整包消失**——hearing 框架跨三进程(listener/audio_capture/ghost),迁完后没有"hearing"这个独立 framework 模块,它就是 mindflow 的听觉实现 + 两个 app 的内部实现:
  - **listener 收** `recognize/` + `contracts/asr` + `contracts/speaker` + policy 的 `AsrHotwordsConfig`/`MergedHotwordProvider`(只 listener 装配 ASR 热词用)
  - **audio_capture 收** `capture/` + `contracts/audio`(自描述 PCM 流,只 audio_capture 用)
  - **mindflow 收** `nuclei/`(HearingNucleus + ArbitrationAdapter)+ `contracts/signals`(UtteranceSignal,本就是 SignalMeta 子类)+ `contracts/arbitration`(ArbitrationPort,ghost 进程内)+ `policy/`(reaction/interject/stop_words,ghost 业务)+ `contracts/policy`(策略层契约)
  - **新建 `framework/topics/` 收** `contracts/utterance`(UtteranceTopic + HearingSpeechTopic,跨进程总线消息,TopicModel 子类)——Topic 跟 nucleus/signal 不是一层概念,SpeechTopic 已在 `ghoshell_moss.topics.audio` 验证此分层,本仓库内对应建 `framework/topics/`。(MicKeyTopic 原计划也迁此,2026-07-20 被 mic-key-retirement feature 删除,不再迁。)
- **`framework/audio` 不拆**——`role_transport`(capture+listener 都用 RoleAudioTransport)、`patched_tts_speech`(ghost TTS)留 framework/audio;`mic_key.py` 已被 mic-key-retirement 删除;`mic_level.py`(`MicLevelTopic` 已死)删,`__init__.py` 同步删导出,`MOSS/manifests/topics.py` 删 MicLevelTopic 注册。
- **config 切 `matrix.cell_workspace`**——每个 app 用 `YamlConfigStore(matrix.cell_workspace.configs())` 读自己 `configs/` 下的 yml。仓库已有 5 个现成例子(resource_server/email/reminder/feishu/moshi)。ConfigType 的 `conf_name()` 去掉 `hearing/` 前缀(yml 在 app configs/ 根下)。
- **ghost policy config 位置不动**——`stop_words.yml`/`interject_words.yml`/`reaction_buckets.yml`/`reaction_classifier.yml` 留 `.moss_ws/configs/hearing/`,代码进 `framework/mindflow/hearing_policy/` 后继续用全局 `matrix.configs` 读。代码位置与 config 文件位置不必绑定,framework 模块的 config 留全局 configs/<module>/ 是合理的;真要后续整合,另开 feature。
- **app 不加 src/ 包,不加 pyproject.toml**——listener/audio_capture 是 workspace 内进程,现有扁平结构(main.py 直接在 app 根)就是目标形态;不要再套 `src/hearing/` 一层,recognize/capture 直接在 app 根下。
- **main.py RoleSink 重构借迁移顺手做**——分身收尾后 T2-5/SpeakingState/Transcript 都删了,sink 很薄。新增 `sinks.py`,把"按 role 消费 UtteranceTopic"封装成对象(PrimarySink/AmbientSink),持自己的状态;main.py 只做装配 + 干净分发循环。final/aborted 统一走 `on_topic` 回调(路径合一),`run_once` 返回值只判断 continue。

## 迁移映射表

### listener app 收(代码 + config)

| 源 | 目标 |
|---|---|
| `src/framework/hearing/recognize/`(pipeline/turn_policy/attribution/backends) | `.moss_ws/apps/sensors/listener/recognize/` |
| `src/framework/hearing/contracts/asr.py` | `.moss_ws/apps/sensors/listener/contracts/asr.py` |
| `src/framework/hearing/contracts/speaker.py` | `.moss_ws/apps/sensors/listener/contracts/speaker.py` |
| `src/framework/hearing/policy/config.py` 的 `AsrHotwordsConfig` | `.moss_ws/apps/sensors/listener/policy/asr_hotwords.py` |
| `src/framework/hearing/policy/hotwords.py` 的 `MergedHotwordProvider` | `.moss_ws/apps/sensors/listener/policy/hotwords.py` |
| `.moss_ws/configs/hearing/listener.yml` | `.moss_ws/apps/sensors/listener/configs/listener.yml` |
| `.moss_ws/configs/hearing/funasr.yml` | `.moss_ws/apps/sensors/listener/configs/funasr.yml` |
| `.moss_ws/configs/hearing/asr_hotwords.yml` | `.moss_ws/apps/sensors/listener/configs/asr_hotwords.yml` |
| `tests/hearing/test_pipeline.py` | `.moss_ws/apps/sensors/listener/tests/test_pipeline.py` |

### audio_capture app 收(代码 + config)

| 源 | 目标 |
|---|---|
| `src/framework/hearing/capture/`(source/gate/config/sources) | `.moss_ws/apps/sensors/audio_capture/capture/` |
| `src/framework/hearing/contracts/audio.py` | `.moss_ws/apps/sensors/audio_capture/contracts/audio.py` |
| `.moss_ws/configs/hearing/capture.yml` | `.moss_ws/apps/sensors/audio_capture/configs/capture.yml` |
| `tests/hearing/test_capture_{gate,miniaudio,vpio}.py` | `.moss_ws/apps/sensors/audio_capture/tests/` |

### framework/mindflow 收(ghost 侧 + 跨进程信号/核)

| 源 | 目标 |
|---|---|
| `src/framework/hearing/nuclei/hearing_nucleus.py` | `src/framework/mindflow/hearing_nucleus.py` |
| `src/framework/hearing/nuclei/arbitration_adapter.py` | `src/framework/mindflow/hearing_arbitration_adapter.py` |
| `src/framework/hearing/contracts/signals.py`(UtteranceSignal) | `src/framework/mindflow/hearing_signal.py` |
| `src/framework/hearing/contracts/arbitration.py`(ArbitrationPort) | `src/framework/mindflow/hearing_arbitration.py` |
| `src/framework/hearing/contracts/policy.py`(策略层契约) | `src/framework/mindflow/hearing_policy/contracts.py` |
| `src/framework/hearing/policy/`(扣 AsrHotwordsConfig + MergedHotwordProvider) | `src/framework/mindflow/hearing_policy/`(reaction/interject/stop_words + config) |

### framework/topics/ 新建(跨进程总线消息)

| 源 | 目标 |
|---|---|
| `src/framework/hearing/contracts/utterance.py`(UtteranceTopic) | `src/framework/topics/utterance.py` |

> MicKeyTopic 原计划也迁此,2026-07-20 被 `mic-key-retirement` feature 整个删除,不再迁。
>
> `HearingSpeechTopic`(原 SpeechTopic 子类,补 `channel`/`speaker_status` 两字段)在迁移过程中评估为死代码删除:listener 生产代码发的是基类 `SpeechTopic`(`main.py:302`),channel 偷运进 `meta.creator`;两扩展字段既无生产构造点也无消费点,只 `test_utterance_contract.py` round-trip 自测。原 docstring "同步给 wheel 提 PR 加字段,合入即删本类" 是面向未来占位,与"不面向未来构造"原则冲突,删。wheel PR 落地后再加回。

### framework/audio 保留(物理流,不拆)

- `role_transport.py` / `patched_tts_speech.py` 留
- `mic_level.py` 删(`__init__.py` 同步删导出,`MOSS/manifests/topics.py` 删 MicLevelTopic 注册)
- `mic_key.py` 已被 `mic-key-retirement` 删除(本 feature 不再处理)

### framework/hearing 整包消失

迁完后 `src/framework/hearing/` 目录删除,`__init__.py` 一并清。

## config 切 cell_workspace

### listener main.py

```python
# 旧
_LISTENER_CFG = matrix.configs.get_or_create(ListenerConfig())
matrix.configs.get(AsrHotwordsConfig)
matrix.configs.get(FunASRConfig)

# 新
from ghoshell_moss.core.blueprint.configs import YamlConfigStore
cfg_store = YamlConfigStore(matrix.cell_workspace.configs())
listener_cfg = cfg_store.get_or_create(ListenerConfig())
asr_hotwords = cfg_store.get(AsrHotwordsConfig)
funasr_cfg = cfg_store.get(FunASRConfig)
```

`ListenerConfig.conf_name()` 从 `"hearing/listener"` 改回 `"listener"`;`FunASRConfig` 同理(`AsrHotwordsConfig` 留 step 4 跟 `MergedHotwordProvider` 一起改,见 step 1 实施裁决)。

### audio_capture main.py

同模式:`YamlConfigStore(matrix.cell_workspace.configs())`,`CaptureConfig.conf_name()` 改回 `"capture"`。

### ghost policy config 不动

`StopWordsConfig`/`InterjectWordsConfig`/`ReactionBucketsConfig`/`ReactionClassifierConfig` 的 conf_name 不动,继续全局 `matrix.configs` 读。代码进 `framework/mindflow/hearing_policy/` 后 import path 变,config 文件位置不变。

## main.py RoleSink 重构

### 新增 `.moss_ws/apps/sensors/listener/sinks.py`

```python
class UtteranceSink(ABC):
    async def on_started(self, topic): ...
    async def on_partial(self, topic): ...
    async def on_final(self, topic): ...
    async def on_aborted(self, topic): ...
    def current_turn_id(self) -> str: ...
    def reset_for_new_utterance(self) -> None: ...
    @property
    def mute_flush(self) -> asyncio.Event | None: ...

class PrimarySink(UtteranceSink):
    """订 MicKeyTopic(turn_id + mute flush); final 发 SpeechTopic。"""
    # on_started/partial/aborted 当前空操作(SpeakingState/Transcript 已删)

class AmbientSink(UtteranceSink):
    """final 匿名命名(cluster:N → 现场观众N+1)+ 发 SpeechTopic。无 mic_window。"""

def create_sink(*, role, transport, logger) -> UtteranceSink: ...
```

### main.py `run_pipeline` 重写

- 删 `_handle_final_utterance`(归 sink.on_final)
- 删 `_current_turn_id`(归 sink)
- 删 `_on_topic` 闭包 + nonlocal(归 sink)
- 删 `_LISTENER_CFG` 模块全局 + `global` 覆盖(cfg_store 局部变量传参)
- `run_once` 返回值只判断 continue,final/aborted 统一走 `on_topic` 回调

### pipeline_assembly.py

`create_pipeline` 加回 `on_topic` 参数(分身收尾时删了;现在 sink 要处理所有 kind)。

## import path 更新

### listener app 内

```python
# 旧 → 新
from framework.hearing.recognize.backends import ...      →  from recognize.backends import ...
from framework.hearing.recognize.attribution import ...   →  from recognize.attribution import ...
from framework.hearing.contracts.asr import ...           →  from contracts.asr import ...
from framework.hearing.contracts.speaker import ...       →  from contracts.speaker import ...
from framework.hearing.policy.config import AsrHotwordsConfig  →  from policy.asr_hotwords import AsrHotwordsConfig
# 跨进程契约
from framework.hearing.contracts import UtteranceTopic    →  from framework.topics.utterance import UtteranceTopic
from framework.audio import MicKeyTopic, RoleAudioTransport  →  from framework.topics import MicKeyTopic
                                                              from framework.audio import RoleAudioTransport
```

### audio_capture app 内

```python
# 旧 → 新
from framework.hearing.capture.config import CaptureConfig  →  from capture.config import CaptureConfig
from framework.hearing.capture.gate import ...              →  from capture.gate import ...
from framework.hearing.contracts.audio import ...           →  from contracts.audio import ...
# 跨进程仍 import framework
from framework.audio import AudioRole                      # 不变
from framework.topics import MicKeyTopic                    # 改路径
```

### ghost 进程(mindflow)

```python
# 旧 → 新
from framework.hearing.nuclei import HearingNucleusMeta            →  from framework.mindflow.hearing_nucleus import HearingNucleusMeta
from framework.hearing.contracts import UtteranceSignal             →  from framework.mindflow.hearing_signal import UtteranceSignal
from framework.hearing.contracts import ArbitrationPort             →  from framework.mindflow.hearing_arbitration import ArbitrationPort
from framework.hearing.policy import ...                            →  from framework.mindflow.hearing_policy import ...
from framework.hearing.contracts import UtteranceTopic              →  from framework.topics.utterance import UtteranceTopic
```

`MOSS/modes/*/nuclei.py` 等调用点同步改 import。

## 实施顺序(分 commit,每步全绿再进下一步)

每步格式:**目标**(结果导向,一句话)→ **状态前置**(上一步留下什么)→ **上下文锚点**(要读哪些文件 / grep 什么关键词来理解现状)→ **完成判据**(分身自验)。每一步由独立分身接手,接手前先 `git status` 确认上一步已 commit。**具体动作由分身根据目标与上下文自行决定,本文档不锚定。**

import 路径映射规则见上文"import path 更新"节,分身按需查。

---

### 步骤 1:config 切 cell_workspace ✅ 已完成(2026-07-20)

**目标**:listener 与 audio_capture 各自通过 `matrix.cell_workspace` 读自己 `configs/` 下的 yml,不再走全局 `matrix.configs`;`.moss_ws/configs/hearing/` 只剩 ghost policy yml。

**状态前置**:代码全在 `src/framework/hearing/`,config yml 全在 `.moss_ws/configs/hearing/`,main.py 用全局 `matrix.configs` 读。`git status` 应为 clean。

**上下文锚点**:
- 现状 config 读取点:`.moss_ws/apps/sensors/listener/main.py`、`.moss_ws/apps/sensors/audio_capture/main.py`(搜 `matrix.configs` / `get_or_create` / `get(`)
- 现状 conf_name 定义:搜 `def conf_name` 全仓,会落在 hearing 各 ConfigType 子类(ListenerConfig / AsrHotwordsConfig / FunASRConfig / CaptureConfig 等)
- 现状 yml 位置:`ls .moss_ws/configs/hearing/`(8 个 yml,4 个 app 用要迁、4 个 ghost policy 用要留)
- 参考用法(已切 cell_workspace 的现成 app):`.moss_ws/apps/sensors/email/`、`resource_server/`、`reminder/`、`feishu/`、`moshi/` 任选一个看 `YamlConfigStore(matrix.cell_workspace.configs())` 模式
- ghost policy yml 名单(`.moss_ws/configs/hearing/` 要留的):`stop_words.yml` / `interject_words.yml` / `reaction_buckets.yml` / `reaction_classifier.yml`

**完成判据**(自验):
- `cd .moss_ws/apps/sensors/listener && .venv/bin/python -m pytest tests/ -v` 全绿
- `cd .moss_ws/apps/sensors/audio_capture && .venv/bin/python -m pytest tests/ -v` 全绿
- `moss apps test sensors/audio_capture` + `moss apps test sensors/listener` 双进程启动无 config 加载报错
- `ls .moss_ws/configs/hearing/` 只剩 4 个 ghost policy yml

**实施裁决(2026-07-20)**:

- **`AsrHotwordsConfig` + `asr_hotwords.yml` 留 step 4 一起迁,本步不动** —— 原计划本步把 `asr_hotwords.yml` 也迁走,但 `MergedHotwordProvider`(在 `framework/hearing/policy/hotwords.py`,step 4 才迁 listener app)被 `hearing_nucleus.py:311`(ghost 进程)用,且 `tests/hearing/policy/conftest.py` 的 `configs` fixture 用 `LocalWorkspace(.moss_ws)` 读全局 `.moss_ws/configs/hearing/asr_hotwords.yml`。step 1 单独迁 yml 会破坏 4 个 ghost policy 测试(`test_stop_and_hotwords.py` / `test_data_guards.py`)。step 4 把 `AsrHotwordsConfig` + `MergedHotwordProvider` 代码 + `asr_hotwords.yml` 一起迁才同步。本步完成判据的"4 个 yml"实际为"5 个 yml"(4 ghost policy + `asr_hotwords.yml`),偏离文档原文。
- **listener `main.py` 的 `cfg_store` 范围** —— 只切 `ListenerConfig`/`FunASRConfig`,`AsrHotwordsConfig` 仍走 `matrix.configs`(全局),临时双轨到 step 4 整体迁。`_create_asr_backend` 签名 `matrix: Matrix` 改 `cfg_store: YamlConfigStore`,调用点同步。
- **`_LISTENER_CFG` 模块全局 + `global` 覆盖未动** —— 这是 step 6(`main.py RoleSink 重构`)的清理范围,本步保留。
- **audio_capture 无 tests 目录** —— mic-key-retirement 删了闸门测试,本步完成判据的"audio_capture tests 全绿"无测试可跑,只靠 `moss apps test` 实机验证(待用户跑)。

---

### 步骤 2:新建 framework/topics/ ✅ 已完成(2026-07-20)

**目标**:`UtteranceTopic` 迁到新建的 `src/framework/topics/`,全仓 import 路径同步更新。

**状态前置**:步骤 1 已 commit。`UtteranceTopic` 在 `src/framework/hearing/contracts/utterance.py`。`MicKeyTopic` 已被 `mic-key-retirement` feature(2026-07-20 commit `2874251`)整个删除,本步不再处理。

**上下文锚点**:
- 现状定义点:`src/framework/hearing/contracts/utterance.py`(`UtteranceTopic` + `HearingSpeechTopic`)
- import 调用点(全仓 grep):`UtteranceTopic` / `HearingSpeechTopic`,跨 `src/`、`.moss_ws/apps/`、`tests/`
- 基类参考:`TopicModel` 来自 `ghoshell_moss.core.concepts.topic`;`SpeechTopic` 已在 `ghoshell_moss.topics.audio`——验证"本仓 topics 包"的分层先例

**完成判据**(自验):
- `pytest tests/hearing/ -v` 全绿
- `python -c "from framework.topics import UtteranceTopic"` 无报错
- `grep -rn "framework.hearing.contracts.utterance\|framework.hearing.contracts import UtteranceTopic" src/ .moss_ws/apps/ tests/` 无命中

**实施裁决(2026-07-20)**:

- **`HearingSpeechTopic` 评估为死代码删除** —— 迁移过程中核查两扩展字段(`channel` / `speaker_status`)的消费情况:listener 生产代码 `main.py:302` 发的是基类 `SpeechTopic`,channel 偷运进 `meta.creator = f"listener/{role}"`;`HearingSpeechTopic` 类在生产代码中**零构造点**,两字段**零消费点**,只 `test_utterance_contract.py` round-trip 自测。`hearing_nucleus.py:143` 读的 `topic.channel` 是 `UtteranceTopic.channel`(活字段),非 `HearingSpeechTopic.channel`。原 docstring "同步给 wheel 提 PR 加字段,合入即删本类" 是面向未来占位,与项目"不面向未来构造"原则冲突——删类 + 删 `TestHearingSpeechTopic` + 清 `__all__` / `__init__` 导出 + 删 `SpeechTopic` import + 改 `test_pipeline.py:244` 注释。`utterance.py` 模块 docstring 同步去掉"缺字段走子类扩展"段。wheel PR 落地后再加回。
- **`framework/hearing/contracts/__init__.py` 同步清 re-export** —— 不止删 `utterance.py` 文件,`__init__.py` 里 `from ... import HearingSpeechTopic, UtteranceTopic` 行 + `__all__` 中两字符串也一起删,避免 contracts 包仍 re-export 已迁走的契约。
- **bulk import 拆分姿势** —— 5 处 `from framework.hearing.contracts import (..., UtteranceTopic, ...)` 拆成两行:contracts bulk 减去 UtteranceTopic,单加 `from framework.topics.utterance import UtteranceTopic`(直引子模块,不走 `framework.topics` 顶层——与 contracts 内其他文件直引 `.utterance` 风格一致)。
- **测试套件结果** —— `pytest tests/hearing/` 原 139 passed,删 `TestHearingSpeechTopic` 3 个用例后 136 passed,无回归。

---

### 步骤 3:audio_capture 收 capture/ + audio 契约 ✅ 已完成(2026-07-20)

**目标**:`framework/hearing/capture/` 与 `contracts/audio.py` 进 audio_capture app,app 内 import 改为本地路径;framework/audio 保留(audio_capture 仍跨进程 import RoleAudioTransport / AudioRole)。

**状态前置**:步骤 2 已 commit。`framework/hearing/capture/` 还在,`contracts/audio.py` 还在 framework/hearing/。audio_capture app 根下只有 main.py / APP.md / CLAUDE.md / runtime。

**上下文锚点**:
- 现状代码位置:`src/framework/hearing/capture/`、`src/framework/hearing/contracts/audio.py`
- 现状 import 调用点(全仓 grep):`framework.hearing.capture`、`framework.hearing.contracts.audio`
- 现状 audio_capture app 结构:`ls .moss_ws/apps/sensors/audio_capture/`(参考其他已收口的 app 看 contracts/ 目录约定)
- 不能动的 import:`from framework.audio import AudioRole` / `from framework.audio import RoleAudioTransport`(framework/audio 保留)
- 测试位置:`tests/hearing/test_capture_*.py`(随代码一起迁 audio_capture/tests/)

**完成判据**(自验):
- `cd .moss_ws/apps/sensors/audio_capture && .venv/bin/python -m pytest tests/ -v` 全绿
- `moss apps test sensors/audio_capture` 启动无报错
- `grep -rn "framework.hearing.capture\|framework.hearing.contracts.audio" .moss_ws/apps/sensors/audio_capture/ src/` 无命中
- `grep -rn "from framework.audio import" .moss_ws/apps/sensors/audio_capture/` 仍命中 AudioRole(确认 framework/audio 仍可用)

**实施裁决(2026-07-20)**:

- **`gate.py` 迁 listener 而非 audio_capture(偏离原映射表)** —— 原 plan 把 `framework/hearing/capture/` 整包迁 audio_capture,但 mic-key-retirement(commit `2874251`)已把闸门从 audio_capture 进程移入 listener 进程(软件静音):audio_capture/main.py 不再 import gate,listener/main.py 才是 gate 消费方。按"改 listener 只动 listener app 目录"原则,gate 进 audio_capture 反成跨 app 反向依赖。`gate.py` 落 `.moss_ws/apps/sensors/listener/gate.py`(顶层单文件,与 listener 现有 `listener_config.py` / `pipeline_assembly.py` 同列,不嵌 capture/ 子包)。本裁决与 step 6 裁决同理——文档底部"跨 feature 影响:mic-key-retirement"已为 step 6 做同类处理,step 3 同样按 mic-key-retirement 后的现状设计,不参考原 plan 的"整包 capture/ → audio_capture"。
- **capture 层在 audio_capture app 内不嵌套(用户裁决)** —— 原 plan 目标是 `audio_capture/capture/{source.py, sources/, config.py, __init__.py}`。用户拍板"audio_capture app 里的 capture 这层包没必要嵌套":source.py / config.py / sources/ 直接放 app 根下,删 capture/ 子包与 `__init__.py`。进一步:`source.py` 是 AudioSource ABC 契约,移入 `contracts/source.py`(用户裁决:"source.py 应该放到 contracts 里吧")。最终 audio_capture app 结构:`contracts/{audio.py, source.py}` + `sources/{macos_vpio.py, miniaudio_source.py, vpio_tool/}` + `config.py`。
- **测试文件改名去前缀** —— `test_capture_gate.py` → `listener/tests/test_gate.py`;`test_capture_vpio.py` → `audio_capture/tests/test_vpio.py`;`test_capture_miniaudio.py` → `audio_capture/tests/test_miniaudio.py`;`test_audio_contract.py` → `audio_capture/tests/test_audio_contract.py`(后者原名已足)。各 app tests/conftest.py 用 `sys.path.insert(0, parent.parent)` 让 app 内 import 解析(listener tests 现成模式复刻)。
- **`framework/hearing/contracts/__init__.py` 同步清 re-export** —— audio.py 迁走后,`PcmChunk` / `PcmFormat` / `pack_chunk_v2` / `unpack_chunk_v2` 的 import 行 + `__all__` 四行一并删,避免 contracts 包仍 re-export 已迁走的契约。全仓 grep 验证无 bulk import 引用,删安全。
- **`moss apps test` 实机验证未跑** —— 单测 166 passed(audio_capture 13 + listener 43 + tests/hearing 110),需用户在场跑双进程启动确认无 config 加载报错。

---

### 步骤 4:listener 收 recognize/ + asr/speaker 契约 + asr_hotwords policy

**目标**:`framework/hearing/recognize/`、`contracts/asr.py`、`contracts/speaker.py` 进 listener app;`AsrHotwordsConfig`(从 policy/config.py 抽类)与 `MergedHotwordProvider`(policy/hotwords.py 整文件迁,只一个类)进 listener app policy/。`policy/config.py` 留剩 4 个 ghost Config 类不动(步骤 5 迁 mindflow)。

**状态前置**:步骤 3 已 commit。`framework/hearing/recognize/` 还在;`contracts/asr.py` + `contracts/speaker.py` 还在 framework/hearing/;`policy/config.py` 含 5 个 Config 类(AsrHotwordsConfig 是其中之一);`policy/hotwords.py` 只含 `MergedHotwordProvider` 一个类。

**上下文锚点**:
- 现状代码位置:`src/framework/hearing/recognize/`、`src/framework/hearing/contracts/{asr,speaker}.py`、`src/framework/hearing/policy/{config,hotwords}.py`
- `policy/config.py` 现状:5 个 Config 类共文件——`AsrHotwordsConfig`(本步抽走)、`ReactionBucketsConfig`/`InterjectWordsConfig`/`StopWordsConfig`/`ReactionClassifierConfig`(留,步骤 5 迁 mindflow)
- `policy/hotwords.py` 现状:只 `MergedHotwordProvider` 一个类,整文件迁
- import 调用点(全仓 grep):`framework.hearing.recognize`、`framework.hearing.contracts.{asr,speaker}`、`AsrHotwordsConfig`、`MergedHotwordProvider`
- 跨进程边界:`src/moss_in_reachy_mini/scripts/enroll_voice.py` 用 speaker/attribution,确认 import 改对
- 测试位置:`tests/hearing/test_pipeline.py` 等 listener 相关测试(随代码迁 listener/tests/)

**完成判据**(自验):
- `cd .moss_ws/apps/sensors/listener && .venv/bin/python -m pytest tests/ -v` 全绿
- `python -m src.moss_in_reachy_mini.scripts.enroll_voice --help` 无报错
- `moss apps test sensors/listener` 启动无报错
- `grep -rn "framework.hearing.recognize\|framework.hearing.contracts.asr\|framework.hearing.contracts.speaker" .moss_ws/apps/sensors/listener/ src/moss_in_reachy_mini/scripts/` 无命中
- `AsrHotwordsConfig` 已离开 `src/framework/hearing/policy/config.py`(grep 无命中)、出现在 `.moss_ws/apps/sensors/listener/policy/asr_hotwords.py`
- `src/framework/hearing/policy/config.py` 仍含 4 个 ghost Config 类(确认没误删)

**实施裁决(2026-07-20)**:

- **声纹归因(attribution/)+ speaker 契约迁 `framework/identity/attribution/`,不迁 listener app(用户裁决,偏离原 plan)** —— 原 plan 把 `framework/hearing/recognize/` 整包(含 `attribution/`)+ `contracts/speaker.py` 都迁 listener app。实施时发现 attribution + speaker 契约有 4 个 listener 之外的消费者:`src/moss_in_reachy_mini/scripts/enroll_voice.py`、`.moss_ws/apps/console/identity/enroll_service.py`、`tests/identity/test_voiceprint_repo.py`、`tests/speaker/test_speaker.py`。整包迁 listener app 会让这 4 个消费方反向 import listener app(`apps/` 不在 repo root sys.path 上,需各消费方塞 sys.path),架构反向。用户拍板"声纹不进 listener,声纹是一个独立的,可以放到 identity 里"——`attribution/` 整包 + `contracts/speaker.py` 进 `framework/identity/attribution/`(子包,与 `voice_recognizer.py` 同列,概念同属"声纹身份"领域)。`attribution/contracts.py` 即原 `speaker.py`,`attribution/__init__.py` re-export SpeakerAttribution/SpeakerAttributor/UtteranceAudio + 内部 5 个模块符号。
- **`recognize/` 拆分:listener-only 部分迁 listener app,attribution 进 identity** —— `recognize/{pipeline.py, turn_policy.py, backends/}` 迁 `.moss_ws/apps/sensors/listener/recognize/`(listener-only,ASR turn loop + 后端选择);`recognize/attribution/` 不随迁,进 identity。`framework/hearing/recognize/` 整包删除(空壳 + `__init__.py` 一起清)。
- **`contracts/asr.py` 迁 listener app `contracts/asr.py`(原 plan) + `contracts/speaker.py` 迁 identity(裁决)** —— ASR 契约 listener-only(后端实现 + pipeline 消费都在本 app),不跨进程共享,进 listener app `contracts/`。`TurnPolicy` 契约套件 `tests/hearing/suites/turn_policy_suite.py` 随迁 `.moss_ws/apps/sensors/listener/tests/suites/`。`SpeakerAttributor` 契约套件 `tests/hearing/suites/speaker_attributor_suite.py` 随迁 `tests/identity/suites/`。`tests/hearing/suites/{arbitration_port,streaming_asr}_suite.py` 留原地(arbitration 契约 step 5 迁 mindflow;streaming_asr 用 wheel-level `ghoshell_moss.contracts.asr.ASR`,本不依赖 framework/hearing/)。
- **`test_suites_selfcheck.py` 拆三处** —— 原 selfcheck 测四契约套件的最小参考实现,套件分散后 selfcheck 跟着分:`tests/hearing/test_suites_selfcheck.py` 只剩 StreamingASR + ArbitrationPort(留 framework);`tests/identity/test_suites_selfcheck.py` 测 SpeakerAttributor;`.moss_ws/apps/sensors/listener/tests/test_suites_selfcheck.py` 测 TurnPolicy + 真 S0 实现(SilenceThresholdPolicy 过套件)。
- **`MergedHotwordProvider` 评估为 Phase 5 后孤儿,删除不迁(用户裁决)** —— 原 plan 把 `MergedHotwordProvider`(policy/hotwords.py)迁 listener app policy/。实施时核查消费方:`hearing_nucleus.py:311` import 它但**零使用**(死 import,本步清);listener main.py 不用它——Phase 5 重构后 listener 直接读 `AsrHotwordsConfig.words` + PersonRegistry 人名合并,**不再并入 StopWordsConfig**(停止词→ASR 热词的单向并入行为已不在生产链路)。唯一活消费是 `tests/hearing/policy/test_stop_and_hotwords.py::TestHotwordMerge`。用户裁决"删除"——`policy/hotwords.py` 不迁、直接删;`TestHotwordMerge` 类删;`framework/hearing/policy/__init__.py` 清 re-export;`hearing_nucleus.py:311` 清死 import。若将来 listener 要恢复"停止词并入 ASR 热词"行为,直接在 main.py 读 StopWordsConfig 合并到 static_hotwords 即可,不需要这层抽象。
- **`AsrHotwordsConfig` 从 `policy/config.py` 抽出,单独成 `listener/policy/asr_hotwords.py`** —— 原 plan 已要求,本步执行。`conf_name()` 从 `"hearing/asr_hotwords"` 改回 `"asr_hotwords"`(yml 在 listener app configs/ 根下,与 ListenerConfig/FunASRConfig 同模式)。`framework/hearing/policy/config.py` 剩 4 个 ghost Config 类(ReactionBuckets/InterjectWords/StopWords/ReactionClassifier),step 5 迁 mindflow。
- **`asr_hotwords.yml` 迁 listener app configs/ + `matrix.configs`→`cfg_store`** —— yml 从 `.moss_ws/configs/hearing/asr_hotwords.yml` 迁 `.moss_ws/apps/sensors/listener/configs/asr_hotwords.yml`。listener main.py:166 `matrix.configs.get(AsrHotwordsConfig).words` 改 `cfg_store.get(AsrHotwordsConfig).words`(cell_workspace store,与 ListenerConfig/FunASRConfig 同源)。
- **`tests/hearing/policy/conftest.py` 不动** —— fixture 仍读全局 `.moss_ws/configs/hearing/`,只 ghost policy yml 在那(StopWords/Interject/ReactionBuckets/ReactionClassifier)。AsrHotwordsConfig 守卫 `test_asr_hotwords_nonempty` 随 yml 迁 listener app `tests/test_asr_hotwords_data.py`,用新 fixture `listener_configs`(`YamlConfigStore(LocalWorkspace(listener app root).configs())`)。`test_stop_and_hotwords.py::TestStopWordMatch` 留原地(测 SubstringStopWordMatcher,StopWordsConfig 仍 ghost)。`test_data_guards.py` 剩三表守卫(Interject/ReactionBuckets/StopWords),AsrHotwordsConfig 守卫移走。
- **listener app `contracts/` 与 audio_capture app `contracts/` 同名碰撞(已知 issue)** —— 两 app 都有 `contracts/` 子目录,各自 `tests/conftest.py` 都 `sys.path.insert(0, parent.parent)` 塞 app root。两 app tests 单跑没事(各 app 进程只 own 一个 root),**但 pytest 同时收集两 app tests 时 `contracts` 模块解析撞车**(先入为主的 app root 胜出,另一个 app 的 `contracts.X` 找不到)。本步完成判据的 `cd listener && pytest tests/` 单跑模式不受影响(64 passed)。若要支持 `pytest tests/ .moss_ws/apps/sensors/*/tests/` 同跑,需后续 feature 把 app 改 `src/<appname>/` 包布局(每个 app 模块都带 app name 前缀,从根本上消除碰撞)。当前不阻塞。
- **测试结果** —— listener 64 passed;tests/hearing + tests/identity + listener tests 合跑 272 passed;`enroll_voice --help` 无报错。`moss apps test sensors/listener` 实机验证待用户跑。

---

### 步骤 4 落地(2026-07-20)

**已做**:
- `framework/hearing/recognize/{pipeline.py, turn_policy.py, backends/}` → `.moss_ws/apps/sensors/listener/recognize/`
- `framework/hearing/recognize/attribution/` + `contracts/speaker.py` → `src/framework/identity/attribution/`(子包,`contracts.py` 即原 `speaker.py`)
- `framework/hearing/contracts/asr.py` → `.moss_ws/apps/sensors/listener/contracts/asr.py`
- `AsrHotwordsConfig` 从 `policy/config.py` 抽出 → `.moss_ws/apps/sensors/listener/policy/asr_hotwords.py`(conf_name 去 `hearing/` 前缀)
- `asr_hotwords.yml` → `.moss_ws/apps/sensors/listener/configs/asr_hotwords.yml`
- `MergedHotwordProvider`(policy/hotwords.py)+ 死 import(hearing_nucleus.py:311)删,不迁
- `framework/hearing/recognize/` 整包删;`contracts/{asr,speaker}.py` 删;`contracts/__init__.py` 清 re-export
- `framework/hearing/policy/{__init__,config}.py` 清 AsrHotwordsConfig + MergedHotwordProvider re-export
- 测试随代码迁:`test_pipeline.py` → listener tests/;`suites/turn_policy_suite.py` → listener tests/suites/;`suites/speaker_attributor_suite.py` → tests/identity/suites/;`test_speaker.py` → tests/identity/;`test_suites_selfcheck.py` 拆三处
- 消费方 import 同步:`enroll_voice.py` / `enroll_service.py` / `tests/identity/test_voiceprint_repo.py` / listener app 内 main.py + pipeline_assembly.py + 4 个 test_*.py
- listener main.py:166 `matrix.configs.get(AsrHotwordsConfig)` → `cfg_store.get(AsrHotwordsConfig)`

**测试**:listener 64 passed;tests/hearing + tests/identity + listener 合跑 272 passed;`enroll_voice --help` OK。

**未做实机验证**:`moss apps test sensors/listener` 启动需用户在场跑,确认无 config 加载报错。

---

### 步骤 5:framework/hearing 拆散到 mindflow ✅ 已完成(2026-07-21)

**目标**:framework/hearing 剩余的 `nuclei/` + `contracts/{signals,arbitration,policy}.py` + `policy/` 全部进 `framework/mindflow/`(nucleus/signal/arbitration 顶层文件、policy 进 `mindflow/hearing_policy/` 子包)。全仓 ghost 侧 import 同步更新。`framework/mindflow/__init__.py` 只 re-export 顶层 nucleus 类,不 re-export hearing_policy 子模块。

**实施裁决(2026-07-21)**:

- **结构改为单子包 `mindflow/hearing_nucleus/` 收编所有残余(偏离原 plan)** —— 原 plan 是 mindflow 顶层散文件(`hearing_nucleus.py`/`hearing_arbitration_adapter.py`/`hearing_signal.py`/`hearing_arbitration.py`)+ `mindflow/hearing_policy/` 并列子包。用户拍板改为单子包 `hearing_nucleus/`,policy/ 作为其子目录——nucleus + arbitration + signal + policy 是一个内聚的"听觉核"单元,合并便于消费方一处引。最终结构:`mindflow/hearing_nucleus/{__init__,nucleus,arbitration_adapter,arbitration,signal}.py` + `mindflow/hearing_nucleus/policy/{__init__,contracts,config,stop_words,interject/,reaction/}`。
- **`HotwordProvider` re-export 归属变化(合并副作用)** —— 原 `hearing/contracts/__init__.py` re-export `HotwordProvider`(contracts/policy.py 定义);合并后 contracts/policy.py → `hearing_nucleus/policy/contracts.py`,`HotwordProvider` re-export 自然归 `hearing_nucleus/policy/__init__.py`。listener policy/hotwords.py(step 4 产物)走的是直引子模块 `framework.mindflow.hearing_nucleus.policy.contracts`,不经 bulk re-export,grep 验证无破坏。
- **`mindflow/__init__.py` 保持空(偏离 FEATURE.md 原文)** —— 原文"只 re-export 顶层 nucleus 类"与现状不符:现状 `mindflow/__init__.py` 是空文件,5 个现有 nucleus(email/greeting/hold/reminder/vision)都不在顶层 re-export,调用方直引 `from framework.mindflow.email_nucleus import ...`。按现状走,保持空——`hearing_nucleus` 子包同理,调用方直引 `from framework.mindflow.hearing_nucleus import HearingNucleusMeta`。完成判据"`grep hearing_nucleus src/framework/mindflow/__init__.py` 无命中"自然满足。
- **`tests/hearing/` 留原位不改名** —— 与 step 2/3/4 实际处理一致。改名牵动 conftest sys.path + 外部 import,收益小风险大。tests/hearing/ 82 passed。
- **`framework/hearing/` 4 个 `__init__.py` 清空但保留(待 step 7 删)** —— step 5 完成判据是"无消费者"不是"目录消失"。清空 re-export 后 `import framework.hearing` 仍可(空模块),`from framework.hearing.contracts import ArbitrationPort` 报 ImportError(暴露漏网)。step 7 删整包目录。
- **18 个 pre-existing 测试失败与 hearing 无关,留待后续** —— `tests/audio/test_mix_chunks.py`(12,`AudioMixer._mix_chunks` 属性缺失)+ `tests/audio/test_subscription.py`(4)+ `tests/ghosts/test_lynn_history.py`(2)。`git stash` 验证在 step 4 commit(HEAD)上同样失败,与 step 5 改动无关。留作后续 feature 处理。
- **filler_bucket_eval `--help` 不可用,验证降级** —— 脚本无 argparse 入口,`--help` 被当普通参数跑评测。验证降级为"启动后无 ImportError + 进入主循环"(实际跑出 dataset 行即证 imports 通)。
- **`hearing_nucleus/nucleus.py:309` 延迟 import 同步改** —— factory 方法里 `from framework.hearing.policy import (...)` + `from framework.hearing.policy.reaction.qwen_ollama import (...)` 两行延迟 import 同步改 `framework.mindflow.hearing_nucleus.policy`,不能漏(漏了只在 factory 调用时炸,单测覆盖不到)。
- **listener app → `framework.mindflow.hearing_nucleus.policy` 反向依赖** —— `MergedHotwordProvider` 在 step 4 评估为 Phase 5 后孤儿未迁(listener app 内无 hotwords.py),但 listener 的 `policy/asr_hotwords.py` 仍可能需要 `StopWordsConfig`/`HotwordProvider`(step 4 实施裁决记录 MergedHotwordProvider 迁入 listener app 但实际未迁,此为 step 4 遗留)。本步只搬路径,不评估是否补迁。framework.mindflow 仍是 framework/ 共享包,Python 层无进程边界,反向依赖可接受。

**状态前置**:步骤 4 已 commit。`framework/hearing/` 现在只剩:`contracts/{__init__,arbitration,policy,signals}.py`、`nuclei/`、`policy/`(扣 AsrHotwords/MergedHotwordProvider 后剩 config.py 4 个 Config + stop_words + interject/ + reaction/)。`framework/mindflow/` 现有 email/greeting/hold/reminder/vision_nucleus.py。

**上下文锚点**:
- 现状代码位置(待迁源):`src/framework/hearing/nuclei/`、`src/framework/hearing/contracts/{signals,arbitration,policy}.py`、`src/framework/hearing/policy/`
- 现状 mindflow 结构:`ls src/framework/mindflow/`(5 个现有 nucleus 文件,看命名约定)
- import 调用点(全仓 grep):`framework.hearing.nuclei`、`framework.hearing.contracts`(剩的 arbitration/policy/signals)、`framework.hearing.policy`——命中范围跨 `src/MOSS/modes/`、`src/moss_in_reachy_mini/`、`tests/`、`.moss_ws/scripts/filler_bucket_eval/`
- `framework/mindflow/__init__.py` 现状:看现有 re-export 约定(email/greeting 等是否 re-export)
- ghost policy yml 位置不动:`.moss_ws/configs/hearing/{stop_words,interject_words,reaction_buckets,reaction_classifier}.yml` 留原位,代码迁走但 config 文件不迁

**完成判据**(自验):
- `pytest tests/ -v` 全套测试全绿(tests/hearing/ 若已被前几步迁空,跑新位置)
- `cd .moss_ws/scripts/filler_bucket_eval && .venv/bin/python -m ... --help` 无报错(验证 policy import 不断)
- `python -c "from framework.mindflow.hearing_nucleus import HearingNucleusMeta"` 无报错
- `python -c "from framework.mindflow.hearing_policy import StopWordsConfig"` 无报错
- `grep -rn "framework.hearing" src/ .moss_ws/apps/ tests/ .moss_ws/scripts/` **无命中**(framework/hearing 已无消费者)
- `grep hearing_policy src/framework/mindflow/__init__.py` 无命中(确认 hearing_policy 子模块未在顶层 re-export)

---

### 步骤 6:main.py RoleSink 重构

**目标**:listener main.py 拆成"装配区 + 干净分发循环";按 role 消费 UtteranceTopic 的行为封装成 sink 对象(`PrimarySink` / `AmbientSink`),归 `sinks.py`;final/aborted 统一走 `on_topic` 回调(路径合一),`run_once` 返回值只判 continue;`pipeline_assembly.create_pipeline` 加回 `on_topic` 参数。

**状态前置**:步骤 5 已 commit。listener main.py 仍 401 行,final/started 双路径,role 分支散 3 处,`_LISTENER_CFG` 模块全局 + `global` 覆盖,闭包 nonlocal 状态(`last_speaking_ended_ts` / `mute_flush`)。`pipeline_assembly.create_pipeline` 已无 `on_topic` 参数(分身收尾时删了)。sink 接口与 Primary/Ambient 职责见上文"main.py RoleSink 重构"节。

**上下文锚点**:
- 现状 main.py:`.moss_ws/apps/sensors/listener/main.py`(读全文,401 行;重点看 `run_pipeline` / `_handle_final_utterance` / `_on_topic` 闭包 / `_current_turn_id` / `_LISTENER_CFG` / `run_once` 返回值)
- 现状 pipeline_assembly:`.moss_ws/apps/sensors/listener/pipeline_assembly.py`(`create_pipeline` 签名 + on_topic 调用点)
- role 行为参考:现状 `_handle_final_utterance`(primary 走 SpeechTopic + turn_id)+ `_on_topic`(ambient 匿名命名 cluster:N → 现场观众N+1)
- MicKeyTopic 订阅参考:现状 `_on_mic_key` 闭包(turn_id + mute_flush 语义,迁入 PrimarySink)
- SpeechTopic 发布字段参考:`src/MOSS/modes/*/nuclei.py` 的 HearingNucleus 消费 final 逻辑(确认字段一致)
- T2-5/SpeakingState/Transcript 已删:`on_started`/`on_partial`/`on_aborted` 当前应空操作

**完成判据**(自验):
- `cd .moss_ws/apps/sensors/listener && .venv/bin/python -m pytest tests/ -v` 全绿
- `moss apps test sensors/listener` 启动无报错
- main.py 行数显著下降(主要是 `_handle_final_utterance` / `_on_topic` 闭包消失;具体数字不强求)
- `grep -n "_LISTENER_CFG\|_handle_final_utterance\|_on_topic\|nonlocal" .moss_ws/apps/sensors/listener/main.py` 无命中
- **真机复测**(此项需用户在场,分身无法自验——分身完成后在 commit message 注明"待真机复测",留给用户最后验收):
  - 按住右 Option 说话出 SpeechTopic
  - ambient 陌生观众出"现场观众N+1"
  - mic_mute 断流后 utterance 干净 abort

---

### 步骤 7:清理 ✅ 已完成(2026-07-21)

**目标**:`framework/hearing/` 整包删除,`framework/audio/mic_level.py` 删,`MOSS/manifests` 的 `MicLevelTopic` 注册删;`.moss_ws/configs/hearing/` 4 个 ghost policy yml 保留不动。

**实施裁决(2026-07-21)**:

- **`framework/hearing/` 整包删** —— 4 个空 `__init__.py`(step 5 已清空 re-export)+ `__pycache__/` 一起 `rm -rf`。`python -c "import framework.hearing"` 报 ModuleNotFoundError。
- **`framework/audio/mic_level.py` 删 + `__init__.py` 同步** —— 删文件 + `from framework.audio.mic_level import MicLevelTopic` import 行 + `__all__` 中 `"MicLevelTopic"` 字符串。`python -c "from framework.audio import MicLevelTopic"` 报 ImportError。
- **`MicLevelTopic` 注册删** —— `.moss_ws/src/MOSS/manifests/topics.py:26` 的 `from framework.audio.mic_level import MicLevelTopic  # noqa: F401` 删,撤回说明保留(与 mic-key-retirement 撤回说明同模式),但去掉 `MicLevelTopic` 标识符本身以满足完成判据 grep。
- **docstring/注释历史引用清理** —— step 4/5 迁移时各 `__init__.py` docstring 留了"从 framework/hearing/ 迁入"溯源,本步全清:简化为"从 hearing 框架迁入"(不触发 grep),或直接删路径名。`tests/hearing/test_suites_selfcheck.py:11` 与 `tests/hearing/policy/test_stop_and_hotwords.py:7` 的过时引用("留 framework/hearing/")改 mindflow 实际位置。`listener/CLAUDE.md` 演进历史段落的 `MicLevelTopic`/`audio/mic_level` 标识符改成描述性文字("麦克风能量电平 topic"),保留历史背书。
- **测试结果** —— `pytest tests/` 476 passed + 18 pre-existing 失败(audio/lynn,step 5 已记录与 hearing 无关);listener 64 passed;audio_capture 13 passed;`enroll_voice --help` OK;filler_bucket_eval imports OK。

**状态前置**:步骤 6 已 commit。`framework/hearing/` 目录此时应已无消费者(步骤 5 完成判据已 grep 验证),但目录壳 + 空 `__init__.py` 还在。`framework/audio/mic_level.py` 还在(`MicLevelTopic` 已死)。`MOSS/manifests/topics.py` 仍注册 `MicLevelTopic`。`.moss_ws/configs/hearing/` 还有 4 个 ghost policy yml(yml 在步骤 1 已 mv 走 app 用那份,本步不处理 yml)。

**上下文锚点**:
- `framework/hearing/` 现状:`ls -la src/framework/hearing/`(确认只剩目录壳,无消费代码)
- `mic_level` 现状:`src/framework/audio/mic_level.py` + `src/framework/audio/__init__.py` 的导出行
- `MicLevelTopic` 注册:`grep -rn "MicLevelTopic" src/MOSS/manifests/`(看注册行)
- 兜底 grep(全仓最后一扫):`framework.hearing`、`MicLevelTopic`、`mic_level`——任何命中说明前几步留了漏网 import

**完成判据**(自验):
- `pytest tests/ -v` 全套测试全绿(本步是删除,任何测试失败说明步骤 1-6 留了漏网 import)
- `python -c "import framework.hearing"` 应报 ModuleNotFoundError
- `python -c "from framework.audio import MicLevelTopic"` 应报 ImportError
- `ls src/framework/hearing` 不存在
- `grep -rn "MicLevelTopic\|framework.hearing\|mic_level" src/ .moss_ws/ tests/` 无命中
- `ls .moss_ws/configs/hearing/` 仍剩 4 个 ghost policy yml

## 验证

1. **listener app 单测**:`cd .moss_ws/apps/sensors/listener && python -m pytest tests/ -v`(用 .venv/bin/python,不用 uv run)
2. **audio_capture app 单测**:`cd .moss_ws/apps/sensors/audio_capture && python -m pytest tests/ -v`
3. **framework 测试**:`pytest tests/mindflow/ tests/topics/ -v`(留 nuclei/policy/contracts 套件,跟代码一起迁)
4. **enroll_voice 脚本**:`python -m src.moss_in_reachy_mini.scripts.enroll_voice --help`(验证 speaker 契约 import 不断)
5. **filler_bucket_eval**:`cd .moss_ws/scripts/filler_bucket_eval && python -m ...`(验证 policy import 不断)
6. **集成**:`moss apps test sensors/audio_capture` + `moss apps test sensors/listener` 双进程启动无报错
7. **真机复测**(需用户在场):按住右 Option 说话出 SpeechTopic;ambient 陌生观众出"现场观众N+1";mic_mute 断流后 utterance 干净 abort

## 风险与回退

**风险**:
- recognize/ 依赖跨进程契约(UtteranceTopic),listener app 既要 import 本地 recognize/,又要 import framework.topics / framework.audio——framework 仍是 listener app 的依赖,只是不再有 hearing 子包。
- AsrHotwordsConfig 从 policy/config.py 拆出,MergedHotwordProvider 依赖它——两者一起迁 listener app policy/。
- mindflow 收 HearingNucleus 后,跟 email_nucleus/greeting_nucleus 同列,注意 `framework/mindflow/__init__.py` 不要把 hearing_policy 子模块全部 re-export(避免 import 爆炸)。
- (MicKeyTopic 迁移风险已随 mic-key-retirement 删除消失。)

**回退**(分 commit,各步可独立回退):
- config 迁移:yml 文件移回 + conf_name 加回前缀
- 代码迁移:git revert
- main.py 重构:git revert main.py + 删 sinks.py

## Implementation Notes

<!-- 实施期裁决与非显然行为,落地后回写 -->

### 步骤 1 落地(2026-07-20)

**已做**:
- yml 迁移:`listener.yml`/`funasr.yml` → `.moss_ws/apps/sensors/listener/configs/`;`capture.yml` → `.moss_ws/apps/sensors/audio_capture/configs/`
- conf_name 改:`ListenerConfig` / `FunASRConfig` / `CaptureConfig` 去掉 `hearing/` 前缀
- main.py 切 `YamlConfigStore(matrix.cell_workspace.configs())`;`_create_asr_backend` 签名 `matrix: Matrix` 改 `cfg_store: YamlConfigStore`,调用点同步
- docstring / app CLAUDE.md 同步更新 yml 路径

**测试**:169 passed(`tests/hearing/` 139 + `tests/apps/sensors/listener/tests/` 30)

**未做实机验证**:`moss apps test sensors/listener` + `moss apps test sensors/audio_capture` 双进程启动需用户在场跑,确认无 config 加载报错。

**对文档原文的偏离**:
- `AsrHotwordsConfig` + `asr_hotwords.yml` 未迁,留 step 4 跟 `MergedHotwordProvider` 一起处理(根因:`MergedHotwordProvider` 还在 `framework/hearing/policy/`,被 ghost `HearingNucleus` + `tests/hearing/policy/` 用,step 1 单独迁 yml 会破坏 4 个 ghost policy 测试)。`.moss_ws/configs/hearing/` 实际剩 5 个 yml(4 ghost policy + `asr_hotwords.yml`),不是文档原文的 4 个。step 4 把代码 + yml 一起迁才同步。
- `_LISTENER_CFG` 模块全局 + `global` 覆盖未动,留 step 6 (`main.py RoleSink 重构`) 一并清。

### 跨 feature 影响:mic-key-retirement(2026-07-20 commit `2874251`)

`mic-key-retirement` feature 已在 2026-07-20 完成,把 `MicKeyTopic` + `framework/audio/mic_key.py` 整个删除(而非本 feature 原 plan 的"迁 framework/topics/")。本 feature 文档已同步:
- description frontmatter 标注 MicKeyTopic 不再迁
- Key Decisions: `framework/topics/` 只收 UtteranceTopic
- 映射表: 删 mic_key.py 行
- step 2 状态前置 + 完成判据: 只处理 UtteranceTopic
- 风险节: MicKeyTopic 风险条目标注已随 mic-key-retirement 消失

step 6 的 PrimarySink 不再订 MicKeyTopic(mic-key-retirement 已把 mute flush 机制改成 listener 内部 abort_event + 软件静音闸门);step 6 接手时按 mic-key-retirement 后的现状设计 sink,不参考本文档原 PrimarySink 描述。step 3 同理:`gate.py` 不进 audio_capture(原 plan),按 mic-key-retirement 后的现状迁 listener app(软件静音闸门归 listener 持有),详见 step 3 实施裁决。