---
created: 2026-07-17
depends: []
description: 给 genkits/image channel 注入生图 prompt 写作指导,塑造 Ghost 产出高质量 prompt。
milestone: null
priority: P2
status: completed
status_note: 真机验证通过,写作指导经 prompt_guide.md + build.instruction 生效
title: Genkits Image Meta Prompt
updated: '2026-07-17'
---

# Genkits Image Meta Prompt

> Use `moss features set-status genkits-image-meta-prompt <status> -m "note"` to update state.
> See [TOPOLOGY.md](TOPOLOGY.md) for directory layout and [README.md](README.md) for the full convention.

## Motivation

`generate(prompt)` 的 prompt 由 Ghost 根据对话自行产出。没有指导时,Ghost 容易踩两类坑:
按老 SD 习惯堆标签("高清, 8k, masterpiece")——而 Seedream/Qwen 吃连贯自然语言,标签反而降质;
以及在语音陪伴场景下对模糊需求连环追问,毁掉体验。需要一份预设的写作指导来兜住质量下限。

## Design Index

- Key design documents: `design/`
- Key discussion records: `discuss/`

## Key Decisions

### 1. 指导 Ghost 写 prompt,不做 app 侧模板拼接

否掉「app 里存固定串 + Ghost 产出拼一起发给生图模型」的方案。原因:Seedream 5.0 / Qwen-Image
吃连贯自然语言图注,固定串硬拼(尤其标签堆)常反向降质;真正的技术项(尺寸、去水印)是 API
参数(`size`/`watermark`),本就不进 prompt 文本。能固定拼接的内容几乎为零,价值全在「指导
Ghost 怎么写」上。

同时否掉「app 内部再调一次 LLM 扩写 prompt」:Ghost 手握完整对话上下文(用户真实意图、审美
反馈、历史生成),app 内扩写器拿不到,还多一跳延迟和成本。

### 2. 落点是 channel 的 `build.instruction`,不是 `context_messages` 也不是 command doc

- `build.instruction` → channel 的 system prompt 级组件,**只生成一次**、稳定 → 写作指导放这。
- `context_messages`(main.py:83-142)→ current conversation 级,每轮重算、读实时任务状态
  (pending/completed/failed)→ 是动态区域,不放稳定规范,现有逻辑不动。
- command `doc` → 偏「单命令参数怎么填」,而写作指导是跨命令的行为规范(分诊/忠实/微调),更高一层。

### 3. 指导覆盖四层

分诊(先判断该直接画/问一轮/给方案,而非无脑追问)、写作规范(连贯自然语言、主体→场景→风格→
构图→光影的顺序、50~120 字、中文文字入画)、正向规避(无 negative prompt,用正向描述挤掉不要
的元素)、多轮微调纪律(从上一条 prompt 最小编辑,未提及维度不漂移)。

**忠实优先**贯穿始终:用户给了明确描述只补全不改写,只给一个词时才放开发挥。

## Implementation Notes

- 指导正文独立存放于 `.moss_ws/apps/genkits/image/prompt_guide.md`,`main.py` 中
  `@chan.build.instruction` 装饰的 `prompt_guide()` 读文件返回——文案迭代不碰代码。
  instruction 只生成一次,改 md 后需重启 app 生效。
- `context_messages` 保持只报任务状态,不动。
- 指导正文是「行为规范」,不含具体端口/URL/密钥,对模型可见无泄漏顾虑。
- 与 home 嵌入(genkits-image-home-embed)解耦:那个管等待期 UI,这个管 prompt 质量,互不阻塞。