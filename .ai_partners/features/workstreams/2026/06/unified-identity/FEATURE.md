---
created: 2026-06-30
depends:
- visual-track-foundation
description: identity 模块：把"认识一个人"抽象成识别（recognition）与认知（cognition）两层，由 person_id 连接。
  一人一目录，聚合人脸、（将来）声纹等识别手段与认知 profiles。核心是让 Lynn 在对话中一句话记住一个人， 不打断对话、不走录入仪式。
milestone: null
priority: P1
status: in-progress
status_note: 'Phase3 真机验证后半段完成(2026-07-08)：nan_b323 录入→listener person: 归属(score 0.659)→pin→大脑，整机全链路通。发现认知层缝隙：pin
  送达但 ghost 不采信声纹身份，需 persona/语义接入。剩：pin 语义接入、认知纠错、ECAPA warmup、三人声纹补录'
title: Unified Identity
updated: '2026-07-08'
---

# Unified Identity

> Use `moss features set-status unified-identity <status> -m "note"` to update state.

## Motivation

核心用户故事只有一句：

> **有人跟 Lynn 说了自己是谁。Lynn 这次记住，下次还能认出来。**

拆成两步：

1. **这次记住**：对方出现 → 说"我是陈老师" → Lynn 当前对话里记住并用上。
2. **下次认出来**：用户说"记住他" → 录入人脸 → 下次出现视觉层直接认出，带着上次的认知继续聊。

### 为什么现在做

"认识一个人"这件事现在散在多个互不相干的地方：

- 人脸 embedding 在 `configs/face_recognizer/known_faces.json`，key 是姓名字符串。
- 人脸训练图片在 `runtime/vision/faces/<人名>/`。
- 录入有两条路径，但都很"重"（见下）。
- 对这个人的认知（职位、擅长、聊过什么、和谁是什么关系）**根本没有地方存**。
- 声纹识别还不存在。

这些东西本应围绕"一个人"组织，却被拆成姓名字符串散落各处。缺一个统一的 identity 抽象，就回答不了"关于这个人我知道什么"，也没法把人脸、声纹、认知绑到同一个主体。

## 模块抽象

identity 模块把"认识一个人"分成两层，由 `person_id` 连接：

```text
              ┌─────────────── 识别层 (Recognition) ───────────────┐
信号           │                                                    │
人脸图  ──────▶│  FaceRecognizer   ─┐                               │
声音    ──────▶│  VoiceRecognizer  ─┼──▶  person_id                 │
（将来）  ─────▶│  ...               ─┘                               │
              └────────────────────────────┬───────────────────────┘
                                            │
                                            ▼
              ┌─────────────── 认知层 (Cognition) ─────────────────┐
              │  Profile(person_id)                                │
              │    identity/{person_id}/profiles/memory.md         │
              │    name / aliases / relations / 自由文本认知        │
              └────────────────────────────────────────────────────┘
```

**两层的职责边界**：

| 层 | 回答的问题 | 内容 | 可插拔 |
|----|-----------|------|--------|
| 识别 Recognition | "画面/声音里这个是谁？" | 把生物信号映射到 `person_id` | 是（face / voice / …） |
| 认知 Cognition | "关于这个 person 我知道什么？" | name、关系、聊过什么、背景 | 与识别手段无关 |

**核心抽象不变量**：

- `person_id` 是唯一主键。一切识别手段都收敛到它，认知都挂在它下面。
- 识别手段是**可插拔的并列项**。人脸是第一个，声纹是第二个，它们共享同一个 `person_id` 命名空间——人脸认出 `chen_a3f8`、声纹也认出 `chen_a3f8`，指向同一个人。
- 认知层**不关心**对方是靠脸还是靠声音认出来的。识别手段增减，认知层不变。

### Recognizer 协议

识别手段统一成一个协议，新增模态只需实现它：

```text
Recognizer
  enroll(person_id, sample)      # 录入一个样本到某 person_id
  match(sample) -> person_id?    # 识别，命中返回 person_id，否则 None
```

- `FaceRecognizer`：现有 `src/framework/vision/recognizer.py`，key 从姓名迁移到 `person_id`。
- `VoiceRecognizer`：本期不做，预留协议位。

### 一人一目录

`person_id` 是**目录名**，把一个人的所有模态聚到一起：

```text
.moss_ws/runtime/identity/{person_id}/
  profiles/                  # 认知层（独立子目录，便于扩展更多 md）
    memory.md                #   YAML 头 + 正文认知
    # 将来可加 relations.md / history.md ...
  faces/                     # 识别层：人脸样本图
    001.jpg
    002.jpg
  embeddings/                # 识别层：人脸特征向量，按 backend 隔离
    insightface.json         #   该 backend 的平均 embedding + sample_count
    # yolo_mobileface.json   #   不同维度（512d/128d）分文件，不互相污染
  voice/                     # 识别层：声纹样本（预留，本期不做）
```

一人一目录是完整的：认知（profiles）、人脸图（faces）、人脸特征（embeddings）、声纹（voice）全部聚在这个人的文件夹下。删一个人 = 删一个目录。embedding 不再集中在全局 `known_faces.json`，而是落到各自目录——这才符合"一人一目录"的抽象。认知放 `profiles/` 子目录而非平铺，是为了将来扩展额外 md 时不和 `faces/`·`embeddings/`·`voice/` 混在一层。

## 三条录入路径的定位

录入人脸现在有两条路径，都很"重"。本 feature 新增第三条作为**默认**，并给前两条重新定位。

| 路径 | 现状 | 定位 |
|------|------|------|
| 离线 `train_face.py` | 批量读图片目录提取 embedding | **保留**：批量/离线导入工具 |
| 在线 `FaceEnrollmentState` | 切换对话状态 → 多步引导（正面/左/右）→ train → verify，打断对话 | **降级为"可选精录"**：用户想认真多角度录入时才走 |
| **对话中记住（新增）** | 不存在 | **默认路径**：一句话，不切状态，用现成 embedding |

### 为什么现有在线路径重

`FaceEnrollmentState` + `FaceEnrollmentService` 的问题：

1. 要**切换到独立对话状态**，正常聊天被打断，是一套"仪式"。
2. 多轮强引导（一步一句话、禁止并发命令、正面→左→右→train→verify）。
3. `capture_frame` 把帧存成 jpg → `train` 再 `cv2.imread` 回来 `extract_embedding`。**embedding 算了两遍，中间还落一次磁盘**——而视觉管线每帧本来就已经算好 embedding 了。

### 对话中记住怎么做到轻

关键事实：**embedding 是现成的**。`visual-track-foundation` 之后，每个存活 track 的 `Position.embedding` 一直在内存里（`Perceiver.get_tracks()` 可取），人脸模型在开机时已加载完毕。

所以"对话中记住"不是一次"录入流程"，而是给一个已有向量贴名字：

```text
正常对话中（不切状态）：
  用户："记住他"
  → Ghost: enroll_from_track(track_id, name)
       ├─ 取 track 当前帧现成的 embedding → FaceRecognizer.enroll()   # 纯内存，立即能认
       ├─（可选）后台几秒多采几帧不同角度，异步 enroll 增强鲁棒性
       └─ 异步：存 crop 到 faces/ + 写 profiles/memory.md
  → Ghost："好，记住啦"   # 对话没断一下
```

把"重新拍照、重新加载模型、重新提取特征、切换状态"全删了。重的部分（模型加载）开机时一次性付清。`FaceEnrollmentState` 的多角度精录保留为想认真录时的可选路径。

## Key Decisions

### 1. person_id 是中心键，可读 + 防撞

`person_id` = slug 化的 name + 短后缀，例如 `chen_laoshi_a3f8`。目录名扫一眼知道是谁，后缀防同名碰撞。所有 Recognizer 的 key 与 `person_id` 对齐，不再用裸姓名做主键。

### 2. 对话中记住是默认路径，用现成 embedding

不切对话状态，不走多步仪式。`enroll_from_track` 取当前 track 已算好的 embedding 直接 enroll，毫秒级，对话无感。多角度精录降级为可选。

### 3. memory.md = YAML 头 + 正文

```markdown
---
name: 陈老师
aliases: [陈伟]
role: 教授
organization: XX大学
relations:
  - person_id: wang_a3f8
    relation: 同事
face: true
voice: false
updated: 2026-06-30
---

# 陈老师

做机器人教育方向。上次聊过 R1 机器人的运动控制。
对 RDK X5 板子很熟。喜欢直接聊技术细节。
```

- **YAML 头**只放需要结构化查询的字段：`name` / `aliases` / `relations` / `face`·`voice` 标记 / 时间戳。
- **正文**是自由的自然语言认知，Ghost 直接读进 context，也直接往里 append。
- 人能读能编辑，Ghost 也能读能写。不引入数据库。

### 4. 识别层数据进各自 person 目录，不再全局集中

人脸图（`faces/`）和人脸特征（`embeddings/`）都落到 `identity/{person_id}/` 下，废弃全局 `configs/face_recognizer/known_faces.json` 的集中存储：

- **一人一目录的完整性**：删一个人就是删一个文件夹，认知和识别数据一起走。
- **embedding 形态**沿用现有 `FaceRecognizer` 模型——每人每 backend 一个**平均 embedding + sample_count**（`add()` 对同一人做增量平均，不存多条）。
- **backend 隔离**：`embeddings/{backend}.json`，不同维度（insightface 512d / yolo 128d）分文件，不互相污染（替代原来"每 backend 一个全局 json"的隔离方式）。
- **人脸图可跨 backend 迁移**：换识别模型时从 `faces/` 重算 embedding，重新生成对应 `embeddings/{backend}.json`，无需重新采集。
- `FaceRecognizer` 改为启动时扫描 `identity/*/embeddings/{backend}.json` 加载，`match` 命中后返回 `person_id`。

### 5. 认知通过 context_messages 注入，不靠主动查询

身份认知像视觉 context 一样每轮刷进 Ghost 上下文，而非让 Ghost 记得调查询命令。Ghost 自然读到"track_3 是陈老师（机器人教育）"。操作类命令（enroll / 记事实 / 纠错）保留为显式入口。

### 6. 没录入的人纯内存，不进 identity 目录

只有 enroll（录样本）才创建持久 `identity/{person_id}/` 目录。没录入的人：运行时内存里临时记 `{track_id: {name?, facts[]}}`，track 离开即清。不落盘、不建目录。

## Proposed Architecture

```text
Perceiver (visual-track-foundation)
  │ track_id + 现成 embedding + 人脸 crop + strong_identity_name
  ▼
IdentityService
  ├─ recognizers: [FaceRecognizer, (VoiceRecognizer)]   # 识别层，可插拔
  ├─ profile_store: identity/{person_id}/profiles/        # 认知层
  │
  ├─ enroll_from_track(track_id, name)   # 取现成 embedding → 识别层 enroll + 建认知
  ├─ remember_fact(person_id, fact)      # 往 memory.md 正文 append
  ├─ load_profile(person_id)             # 读认知
  └─ context_messages()                  # 注入当前在场人物认知
```

## Delivery Phases

### Phase 1：模块骨架 + 对话中记住 + 认知注入

- 建 `src/framework/identity/` 模块：Recognizer 协议、Profile 读写、IdentityService。
- `identity/{person_id}/profiles/memory.md` 读写（YAML 头 + 正文）。
- `FaceRecognizer` key 迁移到 `person_id`，纳入 Recognizer 协议。
- **`enroll_from_track`：对话中一句话记住**——取 track 现成 embedding 直接 enroll，异步存 crop + 写 memory.md，不切状态。
- 视觉认出 → 加载 memory.md → `context_messages()` 注入。
- `remember_fact` 往正文追加认知。
- 没录入的人 encounter 内存表（临时姓名/事实，纯内存）。
- 理顺/迁移现有 `runtime/vision/faces/` 与 `known_faces.json` 到 person_id 对齐。
- `FaceEnrollmentState` 重定位为可选精录（保留，不再是唯一在线入口）。

### Phase 2：关系与认知增强

- `relations` 的写入与顺藤摸瓜（"陈老师的同事王总"）。
- 认知纠错（编辑而非覆盖正文）。
- 从对话识别"记住他"意图（轻量）。
- 后台多帧增强 enroll（说"记住"后几秒采多角度异步累积）。

### Phase 3：声纹接入

> **交接自 `speaker-identity-fusion`(声纹能力已跑通,只差接进 identity)。**
> ECAPA backend、utterance 采集、session 聚类已在 listener 里实跑、真机麦克风验证过。
> 本 Phase = 把「持久识别」这半边接进 identity,和人脸**完全对称**。

**1. 照 `FaceRecognizer` 抄一个 `VoiceRecognizer`(实现 `identity/recognizer.py` 的 Recognizer 协议):**
- `modality = "voice"`,落 `identity/{pid}/embeddings/voice_ecapa.json`(192 维平均 embedding
  + sample_count,增量平均,启动按 registry 加载,`match` 返回 person_id)。
- 逻辑和 `FaceRecognizer` 一模一样,差别只有维度(192,人脸 insightface 是 512)和文件名。
  embedding 已 L2 归一化,余弦 = 点积。

**2. `IdentityService` 补 voice enroll 路径:**
- `enroll_person` / `enroll_from_track` 现在只喂 `_recognizers.get("face")`(service.py:156、184),
  补一条 voice 槽(拿到 voice embedding 时也 enroll)。

**3. 声纹特征哪来(speaker 侧已现成,别重造):**
- `from framework.speaker.ecapa_backend import EcapaEmbeddingBackend`
  (顶层 `framework.speaker` 故意不导出它,避免 import 拉起 torch)。
- `EcapaEmbeddingBackend(model_dir=<runtime/models/speaker>).embed(UtteranceAudio(pcm_f32, 16000))`
  → `Optional[NDArray[float32]]`:192 维、L2 归一化、已做静音裁剪;过短/噪声返回 `None`。
- listener(`.moss_ws/apps/sensors/listener/main.py`)在 SPEECH_FINAL 那刻已算好整句 embedding。

**4. 让 listener 出 `person:` —— 接缝已留好,不用改 speaker:**
- `SpeakerIdentityService(backend, repo=...)` 的 `repo` 就是注入点。identity 提供一个
  `VoiceprintRepository` 适配器(接口在 `framework/speaker/voiceprint_repo.py`:
  `match(embedding) -> (person_id?, display_name?, score)` / `enroll` / `remove` / `list_profiles`),
  内部转调 `VoiceRecognizer.match` + `IdentityService.resolve_name`。注入后 `attribute()`
  直接出 `person:<id>` + 名字;现在默认 `NullVoiceprintRepository` 所以只出 `cluster:`。

**5. 唯一的新活——跨进程绑定(fusion 命门):**
listener 是独立音频进程,有声纹但不知 person_id;vision 知 person_id 但没声纹。要让
"同一个人的脸和声音绑同一 id",需 vision 把"当前在场/在说话的 person_id"经 Matrix topic
发出,listener 订阅;某句话期间在场只有一个被人脸认出的人时,自动把这段声纹 enroll 到该
person_id(无需"请说名字"仪式,正好对上 Key Decision #2「一句话记住」)。consent/删除沿用
registry 软删(`set_enabled`)。

`identity/{pid}/voice/` 留作原始声纹样本目录(可选,换模型时从样本重算 embedding 用,
类比人脸的 `faces/`)。

## Acceptance Scenarios

1. 对话中陌生人说"我是陈老师，做机器人教育"，用户说"记住他"，Lynn 不切状态、一句话完成记忆，下次自动认出并提及机器人教育。
2. 已录入的人再次出现，Lynn 带着 memory.md 认知自然交流，不重新问"你是谁"。
3. 没录入的陌生人聊完离开，不留任何持久化痕迹。
4. 用户手动编辑某人 memory.md 正文，Lynn 下次读到更新后的认知。
5. 换人脸 backend 后，从 `faces/` 图片重算 embedding，无需重新采集。
6. 用户想认真录入时仍可走 `FaceEnrollmentState` 多角度精录。
7. （Phase 3）人脸与声纹分别认出同一人，都指向同一 `person_id` 与同一份认知。

## Implementation Notes

- 现有 `FaceRecognizer`（`src/framework/vision/recognizer.py`）以姓名为 key，`known_faces: Dict[str, KnownFace]`，embedding 集中存 `configs/face_recognizer/known_faces.json`，`add()` 对同一人做**增量平均**（`recognizer.py:62-64`，一人一个平均向量 + sample_count，非多条）。本 feature 把 key 迁到 `person_id`，存储从全局单文件改为扫描 `identity/*/embeddings/{backend}.json`。注意保留增量平均语义和 backend 维度隔离（现有靠文件名 `known_faces.json` / `known_faces_yolo_mobileface.json` 隔离，迁移后靠 `embeddings/` 下的 backend 文件名隔离）。
- 现有在线录入：`FaceEnrollmentState`（`src/moss_in_reachy_mini/state/face_enrollment.py`）+ `FaceEnrollmentService`（`src/moss_in_reachy_mini/face_enrollment/service.py`）。`capture_frame` 存 jpg、`train` 再 `cv2.imread` 重算 embedding——对话中记住路径绕开这套，直接用 `Perceiver.get_tracks()` 里 track 的现成 `Position.embedding`。
- `Perceiver` 当前缓存的是 `_last_pos_by_track`（含 embedding），但不缓存人脸 crop 图。异步存 crop 需即时从当前帧按 bbox 裁剪，或给 FaceTracker 加每 track 小型图 ring buffer。
- `visual-track-foundation` 保证画廊 TTL（默认 60s）内同人同 track_id；超时或重启换新 track_id，靠识别层（人脸认出）恢复认知，不靠 track 关联。
- `train_face.py` 保留为批量离线录入入口。

## 交付进度与变更（2026-06-30）

> 以上为原始设计叙事，保留作历史。本节记录**已交付内容**与**与原设计的偏差**，以实现为准。

### 已交付

- **identity 模块骨架**（`src/framework/identity/`）：`Recognizer` 协议、`ProfileStore`、
  `PersonRegistry`、`IdentityService`，单测齐全。
- **`FaceRecognizer` 迁到 person_id**（`src/framework/vision/recognizer.py`）：实现 `Recognizer`
  协议，按 `identity/{pid}/embeddings/{backend}.json` 存取，启动遍历 `persons.jsonl`(enabled) 加载，
  增量平均语义保留。
- **对话中记住（默认轻路径）**：`IdentityService.enroll_from_track` 取 track 现成 embedding 直接
  enroll，毫秒级、不切状态。`components/vision.py:remember` 是其唯一在线入口。
- **认知注入**：`context_messages` 把在场已识别人物的 name + 正文每轮刷进上下文；跨模态同音字消歧
  交给模型（注入「画面里现在是 X」锚点，不在代码层做拼音/aliases）。
- **数据迁移完成**：旧 `known_faces*.json` + `runtime/vision/faces/` 已迁入 `identity/{pid}/`，
  `persons.jsonl` 三人（王世奇 / 孙承昱 / 李滨）。迁移脚本已用完删除。

### 与原设计的偏差（以下以实现为准）

1. **认知文件 `memory.md` → `meta.md`**。`profiles/meta.md` = YAML 头 + 正文。
2. **name 真相源 = `meta.md`，不在 `persons.jsonl`**。`persons.jsonl` 每行只剩
   `{person_id, enabled}`。`IdentityService` 持一个 person_id→name 内存缓存（启动惰性构建、
   enroll/rename 增量刷新），让 Perceiver 每帧 `resolve_name` 不读盘。
3. **YAML 头去掉 `role` / `organization`**。`ProfileMeta` 只留 `name / aliases / relations /
   face / voice / updated`；职位、组织等写进正文自由文本。
4. **embeddings 文件名沿用 backend 文件名** `known_faces.json` / `known_faces_yolo_mobileface.json`
   （非设计草图里的 `insightface.json` / `yolo_mobileface.json`），与机器人实跑一致。
5. **重型在线录入链路已整段删除**（不是「降级为可选精录」）：`FaceEnrollmentState` +
   `FaceEnrollmentService` + `start_face_enrollment` 命令 + 引导式 capture/train/verify 全部移除。
   → **Key Decision 表「在线 FaceEnrollmentState」一行、验收场景 6 作废**。
   新的在线录入设计（「自然在过程中认识用户」）待定，本期只删不加；轻路径 `remember` 已覆盖基本需求。
6. **`train_face` 数据源改为 `identity/{pid}/faces/`**：默认按 `persons.jsonl` 遍历重建
   embedding（有图才清空重录，无图跳过保留既有，避免误删如王世奇这种只有 embedding 无图的人）；
   仍支持传显式目录录入新人。不再默认扫 `runtime/vision/faces/`。
7. **旧路径彻底删除**（非「废弃保留备份」）：`runtime/vision/`（含 `faces/`）、
   `configs/face_recognizer/` 已删；`Vision` 的死参数 `vision_storage` 一并移除。
   注意 `runtime/models/vision/`（ONNX 模型）是另一路径，未受影响。

### Phase 2 已交付（2026-06-30）

- **关系写入 + 一跳顺藤摸瓜**：`IdentityService.add_relation`（单向，两边须在 registry）落
  `meta.md` 的 `relations`；`context_messages` 沿在场人的出边走**一跳**，带出非在场关联人
  （`王总(陈老师的同事，当前不在画面):…`）。对话入口 `vision.py:relate`。
- **认知追加**：`vision.py:note` → `remember_fact` 往正文 append（注：仍是**追加**，
  「编辑/覆盖纠错」未做，见未完成）。
- **撞名合并（rename→merge）**：`rename` 改名时若新名已属另一**在线**的人，判定为同一人被录两次
  （换 backend 重录 / 同音错字），不产生重名，而是 `merge(loser→winner)`：认知并档（正文拼接、
  loser 名进 winner 别名、关系并集）+ 各模态识别样本并入（`Recognizer.merge`，人脸已实现）+
  入边改指 winner + loser 软删。person_id 是冻结句柄，winner 目录/id 不动。
- **别名注入**：`_format_profile` 把 `aliases` 一并注入（`陈老师(又称陈伟):…`），辅助同音消歧。
- **remember 多陌生人硬限制**：`vision.py:remember` 只在画面里**恰好一个陌生人**（`not
  is_strong_identity`）时录入，并锁定那个陌生人（不再选「最大的脸」）；出现两张以上陌生面孔直接拒绝。
  已识别的人不构成歧义。理由：错绑名字污染整个认知层，宁可拒绝也不猜。

### Phase 3 已交付（2026-06-30，离线录入 + 运行时只读）

- **`VoiceRecognizer`**（`src/framework/speaker/recognizer.py`）：镜像 `FaceRecognizer`，
  `modality="voice"`，落 `identity/{pid}/embeddings/voice_ecapa.json`（192 维增量平均、按 registry
  加载、`match` 返回 person_id）。新增 `match_score` 返回最近 pid + 原始余弦**不 gating**（阈值交
  `SpeakerIndex.VERIFY_THRESHOLD` 统一把关，避免双重门限）。
- **`enroll_voice`**（`service.py`）：与 `enroll_person` 对称，喂 voice recognizer、置 `meta.voice=True`，
  不动已有正文。
- **`RecognizerVoiceprintRepository`**（`speaker/voiceprint_repo.py`）：把 `VoiceRecognizer` 适配成
  `VoiceprintRepository`，`match` → `match_score` + 注入的 `resolve_name`，返回 `(pid, name, raw_score)`。
- **listener 注入只读 repo**（`.moss_ws/apps/sensors/listener/main.py`）：启动构建 VoiceRecognizer +
  适配器注入 `SpeakerIdentityService(repo=…)`，运行时**只 match 不写**，达标出 `person:<id>` + 名字。
- **离线录入脚本**（`src/moss_in_reachy_mini/scripts/enroll_voice.py`）：镜像 `train_face.py`，数据源
  `identity/{pid}/voice/*.wav`，`EcapaEmbeddingBackend` 抽特征 → `enroll_voice`。三态 CLI（人名重建 /
  目录录新人 / 缺省遍历重建）。

**与原设计的偏差（Phase 3）：**

- **砍掉跨进程实时绑定**（原「唯一的新活」/「一句话记住声纹」）。改为**离线录入 + 运行时只读**：
  声纹像人脸一样离线写盘，listener 永不写入。理由：用户明确收敛范围——「录入声纹的离线脚本，
  只需要运行中使用，不在运行中写入」。vision↔listener 的 Matrix topic 在场同步、运行时自动绑定
  全部不做。
- **`Recognizer.merge` 协议**为撞名合并（Phase 2 rename）新增；人脸重写、声纹随 `VoiceRecognizer`
  一并具备；不存样本的模态默认 no-op。

### 跟进修复（2026-06-30，track 级身份贯通 + context 收敛）

- **track 级 sticky 身份（修 person_id 泄漏）**：原先 `Perceiver` 每帧用 `recognizer.match` 重算身份，
  识别**抖动丢失**的帧里已认识的人会被降级——`person_id=None`、`is_strong_identity=False`、
  `display_label` 退回 tracker 槽里的**裸 person_id**（如「王世奇_482e」）。后果有二：画面把已识别者
  画成黄框陌生人；context 把他塞进「未识别陌生人」桶且不注入认知，跨帧自相矛盾。
  修法（`perceiver.py` 装配段）：身份取**轨迹级** sticky 值——tracker 在命中帧把 person_id 记进
  track 槽、丢失帧靠空间匹配保活该 track，槽不清。`pid = track_pid or 本帧 pid`，`display_label`
  只用 `resolve_name(pid)` 解析的真名（绝不回退裸 pid），`is_strong_identity = pid 解析出名字`。
  语义随之从「这一帧又认出了」变为「这条 track 已确立身份（sticky 到 track 结束/画廊过期）」——
  这正是 `visual-track-foundation` 的 track 级身份本意。未改 `FaceTracker` / `Position` 契约。
- **vision context 信息密度收敛**：原先一帧把同一个人拼 3 次（绿框行 + 全量 known-users 名单 +
  光名字 profile 注入），还混一条与当前画面无关的全量录入名单。改为**单条高密度描述**：已识别者的
  认知行（`name[:正文]`，含一跳带出的非在场关联人）直接当点名册，删掉 `__face_known_user__` 全量名单
  和 `__person_profile__` 的光名字独立注入。正文空只留「· 名字」一行，不假装有认知。
  贴图仍是**整帧标注图**（绿/黄框+名字画在框上），非按人裁的脸 crop——保留空间关系。
  `identity.context_messages` / `_format_profile` 契约未动。

### 认知注入重构为 pin 池 + 声纹接大脑（2026-07-01，已提交 `04cc75d`）

> 本节记录本轮改动（`src/framework/identity/{__init__,service,channel}.py`、
> `filler_audio_nucleus.py`、`moss_in_reachy_mini/channel.py`、manifests）。
> `tests/identity/` **103 passed**，已 commit `04cc75d`。

- **认知注入从「vision 每帧算在场名单」重构为「pin 池」（显式关注的人，注入唯一来源）**：
  - `IdentityService` 新增 pin 池（`deque`：FIFO + 幂等 + 满则挤最老，独立锁），
    `pin/unpin/pinned_person_ids/pinned_context`。`pinned_context` **不做一跳顺藤摸瓜**
    （与 `context_messages` 区分）——你 pin 谁就给谁，disabled 的人 `resolve_name→None` 自动跳过。
  - **`IdentityService` 单例化**：新增 `IdentityServiceProvider`（IoC 单例，body-agnostic 认知底座
    = registry + profile_store + pin 池，**不含任何识别器**）。`reachy_mini` bootstrap 改为
    `force_fetch` 共享单例、`add_recognizer` 注入人脸识别器、复用 `identity.registry`，
    不再各自新建——视觉 perceiver 与 identity channel 拿到同一实例，pin 池是二者交汇点。
  - **`IdentityChannel`（新文件）** 挂 `main`、与 `reachy_mini` 平级（body-agnostic）：
    `pin` command（收 name → `find_by_name` → `service.pin`，认不出静默忽略）+ `context_messages`
    （dump pin 池）。自带 `on_bootstrap` 从 IoC 拿单例填命令。
  - **顺带修掉 HEAD 的悬空调用**：`perceiver.py:605` 已提交 `self.identity.pin(pid)`，但 HEAD 的
    `service.py` 无 `pin` 方法——本批补上后才不再 `AttributeError`（视觉认出已录入者即触发）。
- **声纹 `person:` 接进大脑（Phase 3 下游链路打通）**：`filler_audio_nucleus` 拿 listener 声纹
  归因写入的 `msg.name` 拼 `<identity:pin name="X"/>` 放 logos 最前，shell 先执行 pin 再发声垫话、
  再进 LLM。链路：声纹认出 → `person:` → pin 进关注池 → 认知注入 LLM。两个写入方汇于同一池:
  视觉感知线程（perceiver 每帧对 strong identity `pin`）+ nucleus 按说话人名字 `pin`。
- **离线录入真机数据已在盘**：`identity/王世奇_482e/` 录 **7 段 wav**（6-30 22:27）→
  `embeddings/voice_ecapa.json`（**192 维、sample_count=7**，增量平均正确）。孙承昱 / 李滨仅人脸。

### identity console app —— 运行时录入 + 名册面板 GUI（2026-07-01，已提交 `b5f977d`）

新增 `console/identity`（`.moss_ws/apps/console/identity/`），把「离线录入 + 只读」补上一个
**运行时可视化操作面**：pywebview 桌面 app，本进程跑 aiohttp server + 订阅总线，窗口子进程
独占 Cocoa loop。default 模式 `bringup_apps` 挂 `console/identity`。

- **声纹录入后端**（`enroll_service.py`）：音频源改用总线累积的 `audio/pcm`（`audio_capture`
  发布，与 listener 同源），停止后重采样 16k → `EcapaEmbeddingBackend` 抽 embedding →
  `IdentityService.enroll_voice` 写库 + 存 wav。采集参数 / 写盘逻辑 / prompts 全部复用
  `scripts/enroll_voice.py`（`_ENROLL_PROMPTS` / `_RECORD_SR` / `_resample_audio`），
  保证 ECAPA 通路与离线脚本完全一致——GUI 录入与离线批量录入是同一条盘上格式。
  ECAPA 加载慢，后台线程 warmup，未就绪接口返回 not-ready。
- **identity 名册面板 + 音频波纹圆球**：读 `runtime/identity` 名册，audio/pcm 驱动波纹可视化；
  前端 iframe 直嵌 `8088` vision_debug_server，人脸/身份调试同屏。
- **定位**：这是「录入」侧的第三条路径在运行时的落地——不改「listener 运行时只读」的边界
  （录入仍走显式操作，listener 永不写入），只是把离线脚本的能力搬到一个可点的面板上。

### console/identity 迭代 —— 视觉在场名册 + 退出跟随（2026-07-01）

面板从「静态平铺全部已录入者」升级为「跟着画面实时区分在场」,并修掉退出不跟随 ghost 的问题。

- **视觉在场名册（present/absent + 陌生人计数）**:名册原先把 registry 全量平铺,「在场」名不副实。
  改造数据流:host `vision_debug_server` 抽纯函数 `present_snapshot(perceiver)` 聚合
  `get_latest().positions`——强身份按 person_id 去重进 `present`、其余人脸计 `strangers`,加
  `/present` 只读 JSON 端点;console 后端 `vision_status` 顺现有 8088 探测代理透传(避跨源);
  前端 `pollVision`(现成 2.5s 轮询,零额外请求)维护 present 集合,`applyPresence` 给卡片打
  `present`/`absent`、在场者置顶、刷 `N 在场 · M 已录` 统计与陌生人胶囊。**Gate**:视觉未起
  (8088 down)时清 class 回中性平铺态,不整列变灰。UI 沿青×品红霓虹玻璃:present 青色 LIVE 呼吸点
  +描边辉光常驻,absent 降透明+去饱和。约束(已探明):console 是独立进程,vision `Perception` /
  pin 池都只活在 host 内存、未上总线,拿不到实时在场——故走 8088 这条 host 内进程的现成通道,
  不新增 Matrix topic、不碰感知/大脑。单测 `tests/vision/test_present_snapshot.py`(5 例:空/未产帧、
  known+strangers、person_id 去重、name fallback 去重、空 positions)全过。
- **字幕 UI**:去掉 ASR 字幕气泡静止态那层难看的深色投影(`cap-fly` / `cap-fly-me` 落定态 box-shadow)。
- **修 app 无法跟随 ghost 退出**:两条失效路径——(1) Circus 停 app / ghost 退出发 SIGTERM,而
  `asyncio.run` 默认不接管 SIGTERM,进程被直接处置、跳过 `finally`(不关窗口)→ pywebview window 子
  进程变孤儿窗口留屏上;(2) app 被 SIGKILL / 崩溃时 `finally` 根本跑不到,window 独立进程不知父已死。
  修法:`main.py` 装 SIGTERM/SIGINT handler 触发 `stop_event` 走优雅收尾(保证 `proc.terminate()`
  执行)+ 关窗口 terminate 后等 3s 不退兜底 `kill()`;`window.py` 加父进程死亡看护线程(darwin 上父死后
  ppid 变 1),父没了即 `os._exit(0)` 自杀,覆盖 SIGKILL 情况。真机退 ghost 看窗口随之消失待实测。

### 声纹录入期间挡住 ASR —— HoldNucleus 注意力占位（2026-07-01,未提交）

console 录入时朗读提示句会被 listener ASR 当成用户指令,ghost 跟着响应。修法是引入一个
通用「注意力占位」核,让录入 app 在整场录入期间主动占住 ghost 的 attention,把同级/低级
感知输入(ASR 是 WARNING)挡在外面,结束时再解除。

- **`HoldNucleus`（新原语,`src/framework/mindflow/hold_nucleus.py`）**:继承 `BufferNucleus`,
  default mode 抢占式占用。incomplete 首包(complete=False)产出 incomplete impulse,抢占并
  占住 attention——`base_attention._loop` 卡在 `wait_any_completed_impulse`,**只占锁不产帧**,
  期间同级/低级输入在 challenge 里被压制;complete 尾包(同 id)purge 掉 buffer 里的 incomplete
  首包(抄 `AudioNucleus` SPEECH_FINAL 的做法),使聚合 impulse 变 complete 从而解除占用。
  `HoldSignalMeta` 优先级 ERROR(压得住 WARNING 的 ASR,CRITICAL/FATAL 安全事件仍穿透),
  `strength_decay_seconds=60` 兜底防卡死。在 `manifests/nuclei.py` 登记 `hold_nucleus_factory`
  (`_wire_mindflow` 无 mode 门控,模块级 Meta 即激活)。
- **关键机制约束(踩坑记录)**:**任何 complete impulse 都必然让 attention 产出正好一帧**
  (`_loop` line 700 yield → articulator 真跑一次),空 message 也拦不住——「不带 message 就不
  思考」的假设是错的,description 会成为那一帧的 moment 输入。故**「每段录音 stop 发 complete
  解锁」会让大脑每段空想一次**。
- **console 录入流(`enroll_service.py` / `server.py` / `web/app.js`)**:据此收敛为
  **整场弹层只持有一个 incomplete 占位锁,只在关闭时 complete 一次**——
  - `occupy()`:整场用一个稳定 `_hold_id`,每段 start 重发同 id 的 incomplete(建立 + 刷新
    强度衰减计时,让占用跨多段存活);只占锁不产帧。
  - 每段 **stop:什么都不发**,锁持续挡 ASR → 停止不再触发思考。
  - 弹层关闭 → `/api/enroll/done` → `notify_done()` 发同 id 的 complete:录过至少一段带
    「录入完成」message(唯一一帧思考),没录过发空 complete 仅解锁。
  - `EnrollService` 拿 `matrix.session` 发信号;`add_signal` 必须在事件循环上调(录入 `stop`
    走 `to_thread`,故信号一律从 aiohttp handler 发)。
- **listener ASR signal 加 3s stale(`.moss_ws/apps/sensors/listener/main.py`)**:
  SPEECH_STARTED / SPEECH_FINAL 都带 `stale_timeout=3s`(`LISTENER_SIGNAL_STALE_SECONDS`)。
  目的是占用解除后,被压制期间堆在 nucleus buffer 里的旧语音包不再挨个回放打扰大脑——
  超过 3s 未消费即丢弃。
- **待实测**:真机开 ghost + audio_capture 跑 `moss apps test console/identity`,确认录入提示句
  到不了大脑、且完成时只触发一次「录入完成」思考;没录成就关弹层的空 complete 空转一帧不产生
  异常反应。

### console/identity 视频面板 —— 弃 iframe 改 MJPEG 直连 + 氛围模糊蒙版（2026-07-01，未提交）

面板视觉区原先 iframe 直嵌 8088 vision_debug_server 首页,黑底且套不上毛玻璃质感。用户要「视频不要黑底、
用毛玻璃半透明 + 视频流虚化蒙版」。踩过两版弯路后收敛到「双层同源 MJPEG 流」方案。

- **黑底根因**:8088 首页 `<body>` 是 `background:#111`,黑来自 iframe **内部跨域内容**,改 iframe 元素
  `background` 盖不住;`backdrop-filter` 也穿不透跨域 iframe——所以第一版「iframe 透明 + veil backdrop
  模糊」完全无效。
- **正解:弃 iframe,直接吃裸流**。8088 的 `/stream` 是 `multipart/x-mixed-replace` MJPEG,可直接进
  `<img>`;`ThreadingHTTPServer` 支持多连接,故开两条流做双层:
  - **底层 `.bg`**(`img#visionFrameBg`):同一路 `/stream`,`object-fit:cover` + `transform:scale(1.18)`
    + `filter:blur(28px) saturate(1.3) brightness(0.82)`,放大强模糊铺满面板——**这才是可见的「虚化蒙版」**,
    顺带消灭 contain 的黑边/留白。
  - **前景 `.fg`**(`img#visionFrame`):清晰画面 `object-fit:contain` 居中,`radial mask` 边缘羽化
    (62% 实→92% 透),无缝溶进底层模糊,没有生硬矩形边。
  - **`.vision-veil`**:去掉失效的 backdrop-filter,退化为纯装饰的一圈径向压暗环做景深。
- **中间弯路(记录避坑)**:第二版改成单张 `object-fit:contain` 的 img,四周留白透玻璃面板——但 veil 的虚化环
  正好压在**边缘留白**(本就模糊)上,盖不到视频,用户反馈「还是黑底/没毛玻璃感」。定位到「虚化必须作用在画面
  本身而非留白」,才上双层氛围模糊。
- **改动**(`web/index.html` / `web/style.css` / `web/app.js`):HTML iframe→双 img;`VISION_URL`
  由 `http://127.0.0.1:8088/` 改到 `/stream`;`pollVision` 挂载/卸载时前景+底层两个 img 同步喂/摘流。
  纯静态前端,重载窗口即生效,无需重建。
- **代价**:两条 MJPEG 连接 + 两路解码(调试面板可忽略);底层重度模糊,两路轻微不同步看不出。跨域 `<img>`
  显示不需 CORS,已带 `referrerpolicy="no-referrer"`。真机刷新看效果,用户已确认「非常好」。

### 声纹整机验收通过 + 发现认知层缝隙（2026-07-08）

**Phase 3 真机验证后半段完成**（funasr 后端 + home mode 整机）：

- 新录入 `nan_b323`（离线脚本 `enroll_voice`，6 段，`HF_ENDPOINT=hf-mirror.com` 解决 ECAPA 模型
  国内下载卡死）；listener 实跑 `attribute()` 出 `person:nan_b323` + 名字（score 0.659 达阈值）。
- **机制链全通**：声纹归属 → `<speech name="nan">` → 垫话前 `<identity:pin name="nan"/>` 执行 →
  认知注入。每句 utterance 都稳定送达。

**但暴露认知层缝隙（机制 ✅ / 认知 ✗）**：`name` 从第一句起就在大脑上下文里，ghost 却连续三轮
当作不知道（"你是第一次和我说话吧？"/"名字和声音特征还没对上"），直到用户连续提示"我录了声纹、
存在本地"才开口叫名字——且中间**没有任何本地查询**，是提示后才采信了一直就在上下文里的信息。
根因：大脑的自我模型里没有"`<speech name>` / pin 来自声纹识别，是可信的说话人身份"这个概念，
宁可不采信。修法预计很轻：persona/MODE 或 IdentityChannel 说明里讲清语义。

**两个顺手修点（listener 侧）**：

- ECAPA 启动无 warmup：重启后首 1-2 句推理超 `_SPEAKER_ATTRIBUTION_TIMEOUT`（500ms）归属失败，
  应照 filler 的 Qwen `_warmup` 加启动预热。
- uv extras 跷跷板：`uv run --extra X` 会剪掉其他 extra 的包，torch 被剪后 listener ECAPA
  **静默降级** NullEmbeddingBackend（`id=unknown`，无报错）——当天早前整机测试就这样被掩盖过。

### 未完成（后续）

- Phase 2：认知**纠错**（编辑/覆盖正文，现仅追加）、「记住他」意图识别（轻量）、后台多帧增强 enroll。
- **pin/`<speech name>` 语义接入大脑世界观**（2026-07-08 验收发现，见上节）——让 ghost 采信声纹
  身份而非当作来路不明的标注。
- listener ECAPA 启动 warmup；uv extras 依赖治理（torch 静默丢失）。
- 王世奇/孙承昱/李滨声纹补录（当前声纹已验证者：王世奇离线半边、nan 全链路）。跨进程实时绑定明确不做。