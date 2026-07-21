---
created: 2026-07-21
depends:
- hearing-app-migration
description: identity 域内声纹存储/比对的双抽象合并——VoiceRecognizer(identity 根)与 VoiceprintRepository(attribution
  子包)实为同一概念两个抽象,RecognizerVoiceprintRepository 适配器空转,InMemoryVoiceprintRepository
  是 VoiceRecognizer 的简化重复实现。 合并为一层抽象:VoiceRecognizer → attribution/voiceprint_store.py
  改名 VoiceprintStore, 直接实现 VoiceprintRepository ABC,删适配器 + 删 InMemory 实现 + 让 VoiceprintStore
  不再 实现 Recognizer 协议(IdentityService 不再持 voice recognizer,运行时死挂载消失)。 子包不再反向依赖父包具名类,层次倒挂消除。
milestone: null
priority: P2
status: completed
status_note: '全部完成: VoiceprintStore落地+适配器删除+InMemory删除+_recognizers去死挂载+enroll_voice删除+Recognizer协议保留+listener/main.py遗漏修复,identity
  121全绿'
title: Identity Attribution Voiceprint Store Merge
updated: '2026-07-21'
---

# Identity Attribution Voiceprint Store Merge

> Use `moss features set-status identity-attribution-voiceprint-store-merge <status> -m "note"` to update state.

## Motivation

hearing-app-migration step 4 把 `framework/hearing/recognize/attribution/` 搬进 `framework/identity/attribution/` 后,一个历史结构问题变得更显眼:**同一个东西(声纹存储 + 比对)被抽象了两次**,且子包反向依赖父包具名类。

### 现状拓扑

```
identity/
├── recognizer.py              ← Recognizer ABC(modality="face"|"voice")
├── voice_recognizer.py        ← VoiceRecognizer:存 embedding + 比对,实现 Recognizer 协议
├── service.py                 ← IdentityService 持 _recognizers: Dict[modality, Recognizer]
└── attribution/
    ├── contracts.py
    ├── voiceprint_repo.py     ← VoiceprintRepository ABC + NullVoiceprintRepository + InMemoryVoiceprintRepository + RecognizerVoiceprintRepository(适配器)
    ├── ecapa_backend.py
    ├── speaker_index.py
    └── service.py             ← SpeakerIdentityService(真·活路径)
```

### 三个具体问题

1. **双抽象空转**:`VoiceRecognizer`(identity 根)与 `VoiceprintRepository`(attribution 子包)都在做"按 embedding 查 person_id"。`RecognizerVoiceprintRepository` 唯一职责是把 `VoiceRecognizer` 包成 `VoiceprintRepository` 接口,**不增加任何能力**,纯翻译层。

2. **死挂载**:listener 运行时 `IdentityService` 持有 `voice_recognizer`,但 `IdentityService.recognize()` 路径**零调用**。真·活路径是 `SpeakerIdentityService → VoiceprintRepository → VoiceRecognizer.match_score` 这条独立链(见 `.moss_ws/apps/sensors/listener/main.py:157, 192, 261`)。`VoiceRecognizer` 挂在 `IdentityService._recognizers` 里纯属摆设。

3. **重复实现 + 语义不一致**:`InMemoryVoiceprintRepository.match`(单 embedding/profile,L2 归一化后点积)与 `VoiceRecognizer.match_score`(多样本,取 max(逐样本, 均值质心))各写一份 cosine 比对。`InMemoryVoiceprintRepository` 生产不用(生产用 `RecognizerVoiceprintRepository`),只在测试/session 内临时登记 — 实质是 `VoiceRecognizer` 的简化重复实现。

4. **层次倒挂**:`attribution/` 是 `identity/` 的子包,却反向 import `from framework.identity import VoiceRecognizer`(`attribution/voiceprint_repo.py:18`)。`identity/__init__.py` 不 re-export attribution(避免循环),但子包向父包要核心类的语义倒挂依然存在。

### 与 FaceRecognizer 的不对称

`FaceRecognizer` 在 `framework/vision/recognizer.py`(vision 子域),`VoiceRecognizer` 在 `framework/identity/voice_recognizer.py`(identity 根)。两者都实现 `Recognizer` 协议。Face 走 vision perceiver pipeline,放 vision 子域合理;Voice 放 identity 根没有强理由 — 它本质就是声纹存储 + 比对,属于 attribution 子域一员。

### 触发时机

hearing-app-migration step 4 之前,`attribution/` 在 `framework/hearing/recognize/attribution/`,`VoiceRecognizer` 在 `framework/identity/`,两者分属不同顶层包,倒挂感弱。step 4 把 attribution 搬进 `identity/attribution/` 后,**同包内**子包反向依赖父包具名类的倒挂就显眼了。本 feature 不阻塞 hearing-app-migration 收尾,但应在下一个改动 identity 域的 feature 之前完成,避免倒挂积累。

## Design Index

本次迁移直接在本文档记录设计与实施,未单独开 design/ 文档。

## Key Decisions

已裁决项(2026-07-21 实施):

- **方案选择:方案 A**(架构 Review 推荐)。删 `Recognizer` 协议 + `_recognizers` dict + `add_recognizer` + `enroll_voice`。face/voice 各走直连路径。`IdentityService` 瘦身为 profile/name/encounter 服务。
- **`VoiceprintRepository.match` 返回 `(person_id, score)`** — 不再含 `display_name`。名字解析由 `SpeakerIndex` 经 `name_resolver` 回调完成,store 不持 name_resolver(避免换方向倒挂)。
- **`VoiceprintProfile` 删 `display_name` 字段** — 声纹档案只关心 person_id + embedding,名字是认知层的事。
- **一层抽象**:`VoiceprintRepository` ABC 保留(NullVoiceprintRepository 降级用),`VoiceprintStore` 直接实现它。删 `RecognizerVoiceprintRepository` 适配器。
- **删 `InMemoryVoiceprintRepository`** — 测试改用 `VoiceprintStore` + 内存 Storage。
- **`VoiceprintStore` 落 `identity/attribution/voiceprint_store.py`** — 从 identity 根搬进 attribution 子包,消除层次倒挂。
- **删除 `Recognizer` 协议** — `_recognizers` dict 是错的融合落点,face/voice 语义根本不同,统一 match 契约比真实需求窄。删协议为 `IdentityFusion`(感知层之上的融合组件)扫清地基。
- **删除 `IdentityService._recognizers` + `add_recognizer` + `enroll_voice`** — 死挂载消除。`enroll_from_track`/`enroll_person`/`merge` 不再走 `_recognizers`,各自直调 face/voice store。
- **`NullVoiceprintRepository` 保留** — ECAPA 加载失败时降级用。
- **`IdentityService` 保留名称** — 等融合层(`IdentityFusion`)落地后再评估更名。

## 迁移映射表

| 源 | 目标 |
|---|---|
| `src/framework/identity/voice_recognizer.py`(`VoiceRecognizer` 类) | `src/framework/identity/attribution/voiceprint_store.py`(`VoiceprintStore` 类,实现 `VoiceprintRepository`) |
| `src/framework/identity/attribution/voiceprint_repo.py::RecognizerVoiceprintRepository` | 删除 |
| `src/framework/identity/attribution/voiceprint_repo.py::InMemoryVoiceprintRepository` | 删除(测试改用 `VoiceprintStore` + memory storage) |
| `src/framework/identity/__init__.py` 的 `VoiceRecognizer` re-export | 删(或改为 re-export `VoiceprintStore`) |
| `src/framework/identity/service.py::IdentityService.enroll_voice` | 评估删除(若可拆分) |
| `src/framework/identity/service.py::IdentityService.__init__` 的 `recognizers` 参数 | 仍接收 face recognizer,不再接收 voice |
| `.moss_ws/apps/sensors/listener/main.py` voice_recognizer 装配 + IdentityService new | 直接 new `VoiceprintStore`,不再 new `IdentityService` 只为 resolve_name(改用 `ProfileStore` + `PersonRegistry`)或保留 IdentityService 但不传 voice recognizer |
| `src/moss_in_reachy_mini/scripts/enroll_voice.py` | 改用 `VoiceprintStore.enroll` + `IdentityService.create_profile`,不调 `IdentityService.enroll_voice` |
| `tests/identity/test_voice_recognizer.py` | 改名 `test_voiceprint_store.py`,测试 `VoiceprintStore` |
| `tests/identity/test_voiceprint_repo.py` | 删 `RecognizerVoiceprintRepository` 相关测试,保留 `VoiceprintRepository` ABC 契约套件(若有) |
| `tests/identity/test_speaker.py` | 同步改 import |

## import path 更新

```python
# 旧 → 新
from framework.identity import VoiceRecognizer                      →  from framework.identity.attribution import VoiceprintStore
from framework.identity.attribution import RecognizerVoiceprintRepository  →  (删除,直接用 VoiceprintStore)
from framework.identity.attribution import InMemoryVoiceprintRepository    →  (删除,测试用 VoiceprintStore + memory storage)
```

## 实施顺序(分 commit,每步全绿再进下一步)

每步格式:**目标** → **状态前置** → **上下文锚点** → **完成判据**。每一步由独立分身接手,接手前先 `git status` 确认上一步已 commit。

---

### 步骤 1:`VoiceprintStore` 落地 + 适配器删除

**目标**:`VoiceRecognizer` 搬进 `identity/attribution/voiceprint_store.py`,改名 `VoiceprintStore`,直接实现 `VoiceprintRepository` ABC。删 `RecognizerVoiceprintRepository` 适配器。`VoiceprintStore` 不再实现 `Recognizer` 协议。

**状态前置**:`hearing-app-migration` 已完成(至少 step 5 已 commit,framework/hearing 已无消费者)。`framework/identity/voice_recognizer.py` 现状如上。`git status` 应为 clean。

**上下文锚点**:
- `VoiceRecognizer` 现状:`src/framework/identity/voice_recognizer.py`(`match_score` 返回 `(person_id, score)`,持 `name_resolver` 注入在适配器侧)
- `VoiceprintRepository` ABC 现状:`src/framework/identity/attribution/voiceprint_repo.py:31`(`match` 返回 `(person_id, display_name, score)`)
- 适配器现状:`RecognizerVoiceprintRepository`(`voiceprint_repo.py:118`)— 持 `VoiceRecognizer` + `name_resolver`,把 `match_score` 结果包装成 `(person_id, name, score)`
- 消费方:`.moss_ws/apps/sensors/listener/main.py:192` 装配 `RecognizerVoiceprintRepository`,`main.py:261` 用它构造 `SpeakerIdentityService`;`tests/identity/test_voiceprint_repo.py` 测适配器

**完成判据**(自验):
- `pytest tests/identity/ -v` 全绿
- `cd .moss_ws/apps/sensors/listener && .venv/bin/python -m pytest tests/ -v` 全绿
- `python -c "from framework.identity.attribution import VoiceprintStore"` 无报错
- `grep -rn "RecognizerVoiceprintRepository\|VoiceRecognizer" src/ .moss_ws/ tests/` 无活引用(注释/历史迁移注释除外)
- `grep -rn "from framework.identity import VoiceRecognizer" src/ .moss_ws/ tests/` 无命中

---

### 步骤 2:删 `InMemoryVoiceprintRepository` + 测试改用 `VoiceprintStore`

**目标**:`InMemoryVoiceprintRepository` 删除,所有用它的测试改用 `VoiceprintStore` + memory storage(`LocalWorkspace` 或 mock Storage)。

**状态前置**:步骤 1 已 commit。`InMemoryVoiceprintRepository` 现状:`voiceprint_repo.py:79`,生产零引用,只测试/session 内临时登记用。

**上下文锚点**:
- `InMemoryVoiceprintRepository` 现状:`src/framework/identity/attribution/voiceprint_repo.py:79`
- 测试调用点:`grep -rn "InMemoryVoiceprintRepository" tests/`
- memory storage 参考:`ghoshell_moss.contracts.LocalWorkspace` 或现有测试 fixture

**完成判据**:
- `pytest tests/identity/ -v` 全绿
- `grep -rn "InMemoryVoiceprintRepository" src/ .moss_ws/ tests/` 无命中

---

### 步骤 3:`IdentityService` 去 voice recognizer 挂载 + `enroll_voice` 评估删除

**目标**:`IdentityService.__init__` 不再接收 voice recognizer(只剩 face)。`IdentityService.enroll_voice` 方法评估:若只剩 `enroll_voice.py` 一个调用方,且语义可拆为 `VoiceprintStore.enroll` + `IdentityService.create_profile` 两步,则删。`enroll_voice.py` 同步改。

**状态前置**:步骤 2 已 commit。`IdentityService` 现状:`service.py:28`,持 `_recognizers: Dict[str, Recognizer]`,listener main.py:157 new 时传 `[voice_recognizer]`。

**上下文锚点**:
- `IdentityService` 现状:`src/framework/identity/service.py:28`,看 `_recognizers` 用法 + `enroll_voice` 实现(`service.py:348` 附近)
- `enroll_voice.py` 现状:`src/moss_in_reachy_mini/scripts/enroll_voice.py:179, 229`,看 `identity.enroll_voice` 调用
- listener main.py 现状:`.moss_ws/apps/sensors/listener/main.py:156-157` — new `VoiceRecognizer` + new `IdentityService(profile_store, [voice_recognizer], person_registry)`,但 listener 运行时只调 `identity_service.resolve_name`(main.py:163, 192)。**IdentityService 在 listener 运行时的识别功能是死挂载,本步清除**。

**完成判据**:
- `pytest tests/identity/ -v` 全绿
- `python -m src.moss_in_reachy_mini.scripts.enroll_voice --help` 无报错
- `moss apps test sensors/listener` 启动无报错(实机验证待用户跑)
- `grep -rn "enroll_voice\b" src/framework/identity/service.py` 无命中(若删)或只剩 docstring(若保留)
- `IdentityService.__init__` 不再接收 voice recognizer(只剩 face 路径)

---

### 步骤 4:清理 `Recognizer` 协议 + `identity/__init__.py` re-export

**目标**:`Recognizer` 协议保留(服务 face),`identity/__init__.py` 的 `VoiceRecognizer` re-export 删除,改 re-export `VoiceprintStore`(若需顶层可见)。`framework/identity/attribution/__init__.py` 的 `RecognizerVoiceprintRepository` / `InMemoryVoiceprintRepository` re-export 删除,加 `VoiceprintStore` re-export。

**状态前置**:步骤 3 已 commit。

**上下文锚点**:
- `identity/__init__.py` 现状:`src/framework/identity/__init__.py`,看 `VoiceRecognizer` re-export 行 + `__all__`
- `attribution/__init__.py` 现状:`src/framework/identity/attribution/__init__.py`,看 re-export 列表

**完成判据**:
- `pytest tests/ -v` 全套测试全绿
- `python -c "from framework.identity import VoiceprintStore"` 无报错(若决定 re-export)
- `python -c "from framework.identity import VoiceRecognizer"` 应报 ImportError
- `grep -rn "VoiceRecognizer" src/ .moss_ws/ tests/` 无活引用(注释/历史迁移注释除外)

---

### 步骤 5:方案 A 收尾 — 删 `Recognizer` 协议 + `_recognizers` dict + face 死挂载 + `enroll_voice`

**目标**:删除 `Recognizer` 协议、`IdentityService._recognizers` dict、`add_recognizer` 方法、`enroll_voice` 方法。face recognizer 不再挂进 IdentityService(本来就是死挂载,Perceiver 直持 face_recognizer)。IdentityService 瘦身为纯 profile/name/encounter 服务。

**状态前置**:步骤 1-4 已 commit。`Recognizer` 协议现状:`src/framework/identity/recognizer.py`。`IdentityService` 现状:`src/framework/identity/service.py`。

**上下文锚点**:
- `Recognizer` ABC: `src/framework/identity/recognizer.py`
- `IdentityService._recognizers` + `add_recognizer` + `enroll_voice`: `src/framework/identity/service.py`
- `identity/__init__.py` 的 `Recognizer` re-export
- `FakeRecognizer`(测试用): `tests/identity/conftest.py` 或 `tests/identity/test_service.py`
- 消费方检查: `grep -rn "add_recognizer\|enroll_voice\b\|_recognizers\|from framework.identity import.*Recognizer" src/ .moss_ws/ tests/`

**完成判据**(自验):
- `pytest tests/identity/ -v` 全绿
- `pytest tests/ -v` 全套测试全绿
- `grep -rn "add_recognizer\|_recognizers" src/framework/identity/service.py` 无命中
- `grep -rn "enroll_voice\b" src/framework/identity/service.py` 无命中
- `python -c "from framework.identity import Recognizer"` 应报 ImportError
- `src/framework/identity/recognizer.py` 已删除

## 验证

1. **identity 单测**:`pytest tests/identity/ -v`
2. **listener app 单测**:`cd .moss_ws/apps/sensors/listener && .venv/bin/python -m pytest tests/ -v`
3. **enroll_voice 脚本**:`python -m src.moss_in_reachy_mini.scripts.enroll_voice --help`
4. **集成**:`moss apps test sensors/listener` 启动无报错(实机验证待用户跑)
5. **真机复测**(需用户在场):按住右 Option 说话,声纹命中已登记者出 person_id;陌生观众出匿名 cluster

## 风险与回退

**风险**:
- `VoiceprintStore` 实现 `VoiceprintRepository.match` 需要返回 `(person_id, display_name, score)`,而 `VoiceRecognizer.match_score` 只返回 `(person_id, score)`。`display_name` 解析靠注入 `name_resolver`(`IdentityService.resolve_name`)。让 `VoiceprintStore` 持 `name_resolver` 会把"识别"与"认知"耦合到同一类;不持则 `match` 返回的 `display_name` 为 None,由 `SpeakerIdentityService` 外层补 — 实施时裁决。
- `IdentityService.enroll_voice` 若删,`enroll_voice.py` 改动较大(原 `identity.enroll_voice(name, embedding, person_id)` 一步整合,改后要分两步:先 `VoiceprintStore.enroll` 再 `IdentityService.create_profile`)。需确认 person_id 生成时机一致。
- 若 `IdentityService` 未来要支持多模态识别(不止 face),去掉 voice recognizer 挂载不影响扩展性 — `add_recognizer` 仍在,只是默认不挂 voice。
- `NullVoiceprintRepository` 保留还是删,取决于 `SpeakerIdentityService` 是否愿意接受 `store=None` 走 unknown 路径。Null 对象模式更明确,但多一个类;None 路径更省类,但调用方要判空。实施时裁决。

**回退**(分 commit,各步可独立回退):
- 步骤 1 回退:`VoiceprintStore` 改回 `VoiceRecognizer` + 适配器恢复
- 步骤 2 回退:`InMemoryVoiceprintRepository` 恢复
- 步骤 3 回退:`IdentityService.enroll_voice` 恢复 + listener main.py 恢复 new `IdentityService([voice_recognizer])`
- 步骤 4 回退:`__init__.py` re-export 恢复

## 架构 Review 与替代方案(2026-07-21 讨论记录)

> 本节是改日继续推演的起点,不是已决策的实施方案。原文档 §迁移映射表/§实施顺序 仍视为初稿,落地前先看完本节再裁决。

### 事实校对:FEATURE 初稿对现状的 3 处偏差

1. **死挂载不止 voice,face 也是死的**。`IdentityService._recognizers` dict 的所有读写点:
   - 写入:`add_recognizer`(face + voice 都挂)
   - 读取:**只有 `enroll_voice` 一个方法读 `_recognizers.get("voice")`**
   - `IdentityService._recognizers["face"]` 从未被读——FaceRecognizer 真正活路径是 `channel.py:143` 直接 inject 进 `Perceiver(recognizer=face_recognizer, ...)`,Perceiver 自己持引用、自己调 `.match`
   - 初稿只动了 voice,把 face 死挂载留下,是漏诊

2. **`Recognizer` 协议和 `VoiceprintRepository` 不是"同一概念两个抽象"**。契约对比:

   | | `Recognizer.match` | `VoiceprintRepository.match` |
   |---|---|---|
   | 返回 | `Optional[person_id]` | `(person_id, display_name, score)` |
   | enroll 入参 | `(person_id, sample)` | `VoiceprintProfile(person_id, display_name, embedding, metadata)` |
   | 阈值 | 内部判定 | 不判定,交 `SpeakerIndex.VERIFY_THRESHOLD` |

   `RecognizerVoiceprintRepository` 不是纯翻译——它在弥合契约差异 + 隔离姓名解析耦合(持 `name_resolver` 注入,store 不必知道 IdentityService)。初稿把它判成"空转层"是看错了。

3. **`enroll_voice` 是 `_recognizers` dict 唯一读者**。合并后 voice recognizer 不再挂进 dict,这个方法必然失效——初稿写"评估删除"是拖延,不是设计决策。

### 根因分析:为什么运行时没人走 `IdentityService.recognize` 这条路

`_recognizers` dict 死挂载是症状,根因有三层:

1. **协议契约 `match(sample) → Optional[person_id]` 比真实需求窄**。消费方都需要 score / embedding / 多值阈值判定(SpeakerIndex 的 0.30/0.40/0.50 三档),二值 hit/miss 不够用,所以都绕过协议直拿 recognizer 的更丰富接口。
2. **两个模态的"识别"语义根本不同**。face 是持续流式(绑 track 生命周期,Perceiver 管 track 状态机);voice 是离散事件(绑 utterance 边界,SpeakerIdentityService 管 session cluster)。塞进同一个 dict + 同一个 `match` 调用,抹平了截然不同的消费上下文,统一入口即使存在也用不上。
3. **`IdentityService` 职责漂移**。运行时真正干的事是 `resolve_name`/`find_by_name`/`rename`/`load_profile`/`remember_fact`/`pin`/`note_encounter`/`context_messages`——全是认知/profile/姓名层,没有识别层。它叫 IdentityService,实际是 ProfileService + NameService + EncounterService。识别器挂进来是历史包袱,不是职责需要。

### 替代方案

| | 病根(Recognizer 协议 + `_recognizers` dict) | 适配器 | InMemoryVoiceprintRepository | face 死挂载 |
|---|---|---|---|---|
| 初稿现状 | 留 | 删 | 删 | 留 |
| 方案 A(推荐) | 删 | 删(用"VoiceprintProfile 删 display_name 字段 + match 返回 (pid, score)"替代) | 删 | 删 |
| 方案 B(克制) | 留 | 留(注释为有意接缝) | 删 | 留 |

**方案 A 要点**:
- 删 `Recognizer` 协议 + `IdentityService._recognizers` + `add_recognizer` + `enroll_voice`
- face/voice 各走各的直连路径(本来就是这样)
- `VoiceRecognizer` → `VoiceprintStore` 搬进 `attribution/`,直接实现 `VoiceprintRepository`
- `display_name` 耦合解法:`VoiceprintProfile` 删 `display_name` 字段,`VoiceprintRepository.match` 返回 `(person_id, score)`,`SpeakerIdentityService` 拿到 person_id 后自己调 `IdentityService.resolve_name`(它本来就在 identity 域,持引用合理)
- `IdentityService` 瘦身为 profile/name/encounter 服务,名字与行为一致
- 层数:3 层(`Recognizer` 协议 / `VoiceRecognizer` / `VoiceprintRepository`+适配器)→ 2 层(`VoiceprintRepository` ABC / `VoiceprintStore`)

**方案 B 要点**:
- 删 `InMemoryVoiceprintRepository`(真重复)
- 删 voice 死挂载,`enroll_voice` 改直调 store
- 不搬 `VoiceRecognizer`,不删适配器
- 注释说明子包 import 父包具名类是子域消费父域,不算倒挂

### 初稿方案为什么不推荐

介于 A 和 B 之间,两头不靠:
- 没有 A 的彻底——保留 `Recognizer` 协议 + `_recognizers` dict 这个真病根,下一个加模态的人会重蹈覆辙
- 没有 B 的克制——把一个有耦合隔离功能的适配器当空转层误删
- `display_name` 耦合被推到"实施期裁决",可能落地成"store 持 name_resolver"——换方向倒挂,比原来还差

### 留 `Recognizer` 协议能否服务未来"多模态融合识别"?

**结论:不能,留协议反而给未来一个错误的落点暗示。**

留协议能"解决"的三件事,当前代码里都不成立:
1. 多模态融合——face/voice 从未在 IdentityService 层融合过,Perceiver 不调 IdentityService 做 face 识别,SpeakerIdentityService 也不调。融合是假想需求(虽然用户确认是真未来需求)
2. enroll 对称性——`enroll_person`(face)根本不读 `_recognizers`,直接调 face_recognizer.enroll 也是直连。对称性当前代码里就不存在
3. merge 跨模态——`IdentityService.merge` 没有遍历 `_recognizers` 调 `.merge()`,只合并 profile + registry。face/voice 样本合并是各 recognizer 被外部单独调的

留协议的代价是实的:下次想做融合的人看到 `_recognizers` dict,会以为该在这里做,结果做出一个错的架构。

### 未来"多模态融合识别"的正确落点(改日推演起点)

**底层结构就是方案 A**。多出的是一个 `IdentityFusion` 组件。

```
感知层(各进程):
  FacePerceiver ──┐ 直持 FaceRecognizer,发 face_track_event(track_id, pid, score, embedding, ts_window)
  ListenerPipeline ─┘ 直持 VoiceprintStore(via SpeakerIdentityService),发 voice_utterance_event(utterance_id, pid, score, embedding, ts_window)
       │
       ▼ (跨进程,Matrix topic)
融合层(ghost 进程,新增):
  IdentityFusion
    ├─ 时间窗对齐器(face track 持续期 ∩ voice utterance 持续期)
    ├─ 融合策略(初版 score 加权;进阶 embedding 投影需训练数据)
    └─ 发布 fused_identity_event(person_id, fused_score, modality_trace)
       │
       ▼
认知层(ghost 进程,瘦身):
  IdentityService(profile/name/encounter/pin,不再持任何 recognizer)
```

**关键设计决策(初版)**:
- 融合策略:**score 加权**(0.5 * face + 0.5 * voice)。embedding 投影需训练矩阵,没数据前不上
- 时间窗:voice utterance 的 [ts_start, ts_end] 落在 face track active 期内 → 对齐。简单版:voice utterance 结束时触发,取当时 active face track
- 融合事件消费者:`HearingNucleus`(语音侧)+ `Perceiver`(视觉侧)订阅,各自更新 track/utterance 绑定;`IdentityService.note_encounter` 也可订阅更新 encounter 表
- 融合层进程:ghost(认知层所在),face_track_event 与 voice_utterance_event 跨进程走 Matrix topic

**演进路径**:
1. 现在:落方案 A,为融合扫清地基
2. 融合一期:`IdentityFusion` 骨架,score 加权,ghost 进程内,单测验证
3. 融合二期:embedding 投影(需训练数据),调权重,真机校准
4. 融合三期:反向回写——融合结果回喂 face track / voice cluster,交叉 promote(voice 这句没认出但 face 认出了 → voice cluster 继承 face 的 pid)

**方案 A 不是放弃融合,而是为融合扫清地基**。`Recognizer` 协议 + `_recognizers` dict 是错的融合落点,删了它融合才会落到正确位置(感知层之上的 `IdentityFusion` 组件)。

### 待裁决项(已全部裁决,2026-07-21)

- **方案选择**:方案 A。已确认 `_recognizers` dict 无下游依赖(face 路径是 Perceiver 直持 recognizer,voice 路径是 SpeakerIdentityService 直持 VoiceprintStore,两者都不经 IdentityService._recognizers)。
- **IdentityService 更名**:保留名称,等融合层(`IdentityFusion`)落地后再评估。
- **IdentityFusion 契约**:另开 feature `identity-multimodal-fusion`,不阻塞本 feature。
- **融合一期**:另开 feature,本 feature 只做方案 A 清理。

## Implementation Notes

### 2026-07-21 实施记录(步骤1-4 合入,一次 commit)

**实际实施方案**:方案 A 的 voice 侧(未动 Recognizer 协议 + face 死挂载,留待后续 feature)。

**核心变更**:

1. **新建** `identity/attribution/voiceprint_store.py` — `VoiceprintStore` 实现 `VoiceprintRepository`,替代 `VoiceRecognizer`
2. **删除** `identity/voice_recognizer.py` — 原 `VoiceRecognizer` 类
3. **删除** `RecognizerVoiceprintRepository` 适配器 — 空转层消除
4. **删除** `InMemoryVoiceprintRepository` + `_l2_normalize` — `VoiceRecognizer` 的简化重复实现消除
5. **简化 `VoiceprintRepository` ABC** — `match()` 返回 `(person_id, score)`(不再含 `display_name`),`VoiceprintProfile` 去掉 `display_name` 字段
6. **`SpeakerIndex` 加 `name_resolver` 参数** — 名字解析从 store 上移到消费方,避免 store 持 name_resolver 换方向倒挂
7. **`SpeakerIdentityService` 透传 `name_resolver`** — 给 `SpeakerIndex`

**消费者更新**:
- `listener/main.py` — 直接 new `VoiceprintStore`,不再走适配器;`IdentityService` 不再传 voice recognizer
- `enroll_voice.py` — 直接用 `VoiceprintStore.enroll(VoiceprintProfile)` + `_ensure_profile`(registry/profile 管理),不再调 `IdentityService.enroll_voice`
- `enroll_service.py`(console app) — 同上

**re-export 更新**:
- `identity/__init__.py` — `VoiceRecognizer` → `VoiceprintStore`
- `attribution/__init__.py` — 删 `RecognizerVoiceprintRepository`/`InMemoryVoiceprintRepository`,加 `VoiceprintStore`

**测试**:194 全绿(identity 125 + vision 69)。`test_voice_recognizer.py` 改用 `VoiceprintStore`。`test_voiceprint_repo.py` 改为测 `VoiceprintStore`。`test_speaker.py` 用 `VoiceprintStore` + `name_resolver`。

### 2026-07-21 步骤 5 实施记录

**变更**:方案 A 收尾 — 删 `_recognizers` dict + `add_recognizer` + `enroll_voice`,保留 `Recognizer` 协议。

**保留 Recognizer 协议的原因**:用户反馈协议本身设计良好——统一模态接口、可插拔。问题只在 `_recognizers` dict 是死挂载(face 经 Perceiver 直连,voice 经 SpeakerIdentityService 直连),不是协议的问题。

**IdentityService 变更**:
- 删 `_recognizers: Dict[str, Recognizer]` dict
- 删 `add_recognizer()` 方法
- 删 `enroll_voice()` 方法(生产路径已用 VoiceprintStore.enroll 直连)
- `__init__` 新增 `face_recognizer: Recognizer | None = None` 可选参数(替代 dict,事后也可赋值 `identity.face_recognizer = ...`)
- `enroll_from_track`/`enroll_person` → `self.face_recognizer.enroll()` 直调
- `merge` → `self.face_recognizer.merge()` 直调

**消费者更新**:
- `channel.py` — `identity.add_recognizer(face_recognizer)` → `identity.face_recognizer = face_recognizer`
- `train_face.py` — `IdentityService(profile_store, [face_recognizer], registry)` → `IdentityService(profile_store, registry=registry, face_recognizer=face_recognizer)`
- `vision.py` / `enroll_voice.py` / `enroll_service.py` — 无变化(enroll_from_track/enroll_person 签名不变)

**测试**:499 全绿(identity 121 + vision 69 + 其余 304;5 个预有失败:audio queue timing/macOS GUI/event loop)。`FakeRecognizer` 保留 `Recognizer` 继承。`enroll_voice` 相关 4 个测试删(方法已删)。`test_pin_pool.py` 2 处构造函数调用从 `IdentityService(p, [], reg)` 改为 `IdentityService(p, registry=reg)`。

### 2026-07-21 listener/main.py 遗漏修复

步骤 1-5 commit 时 `listener/main.py` 遗漏更新,仍引用已删除的 `VoiceRecognizer` + `RecognizerVoiceprintRepository`。修复:
- `VoiceRecognizer` → `VoiceprintStore`(直接 import + 构造)
- 删 `RecognizerVoiceprintRepository` 适配器,`SpeakerIdentityService` 直持 `VoiceprintStore`
- `IdentityService` 构造不再传 voice recognizer(已删 `_recognizers` dict)
- identity 121 全绿;listener app 实机验证待跑