# 迁移与删除策略(议题 8 定稿, 2026-07-19)

> 本文记录结论**和看懂结论所需的背景**。读完不应该需要再问"为什么"。

## 0. 这个议题在说什么

五个落地阶段(FEATURE.md Implementation Notes:contracts+删码 → capture →
recognize → policy → adapter)只定了顺序,没定**每阶段的验收标准、删除的
精确时机、新旧切换方式**。没有这三样,实施时容易"删早了系统坏、删晚了
两套并存"。本议题补齐这三样。

## 1. 背景:待删/待迁清单(2026-07-19 实测)

| 对象 | 规模 | 性质 | 阻塞条件 |
|---|---|---|---|
| `src/framework/listener/` 整包 | 3448 行 | 删 | 被 mic_hub import,须先断链 |
| `src/moss_in_reachy_mini/audio/mic_hub.py` | 566 行 | 删 | recorder_worker 在用 → **PR#40 解除** |
| `.moss_ws/apps/sensors/listener/`(千行 main) | 现役 | 替换后删 | 新 recognize 等价性验证通过 + 真机冒烟 |
| mindflow 听觉核 filler/fast_command | 现役 | 替换后删 | HearingNucleus + arbitration_adapter 落地(阶段5) |
| mindflow greeting_nucleus | 173 行 | 已删(2026-07-21) | LifecycleNucleus 已落地,见 §5 |
| `src/framework/speaker/` | 现役 | 迁(非删) | 迁入 recognize/attribution(阶段3) |
| sync 版监听协议 | — | 删 | 无(async 版是唯一在用的) |

## 2. 结论①:死代码删除链,以 PR#40 合并为闸门

**PR#40**(`git.ghostinshells.com .../pulls/40`)把 recorder_worker 的伴音
输入从 MicHub 改订 Matrix Zenoh `audio/pcm` 流(同 PR 还含 AudioMixer
输出订阅、每 tick 排空 mic chunk 与延迟补偿)。这正是议题2 留的前置条件
"mic_hub 待 recorder_worker 改订流后删"。

**删除链(PR#40 合并后执行,一个 PR 内连锁完成)**:

1. PR#40 合并 → 重跑引用分析(grep 零引用为准,合并可能带来新调用点);
2. 删 `mic_hub.py`(失去最后一个消费者);
3. 删 `src/framework/listener/` 整包(失去最后一个 importer——mic_hub)。

预期结论已定:**framework/listener 必删**;删除动作等 PR#40 合并后按
当时的真实引用关系执行,不基于今天的快照硬删。

## 3. 结论②:每阶段验收标准

阶段结束 = 该行全部绿灯,否则不进下一阶段。

| 阶段 | 验收标准 |
|---|---|
| 1 contracts+删码 | 全测试绿;删除对象 grep 零引用;真机对话冒烟不退化 |
| 2 capture+VPIO | 现有麦克风路径行为不变;**VPIO 专项**:MacBook 内置麦+扬声器自由对话,TTS 回声不自触发;声纹劣化验证项出结论(劣化→评估原始流双流方案,议题5) |
| 3 recognize 重写 | 录音 fixture 事件序列与旧 listener 基线一致(volc 基准,比对口径见议题6:事件顺序/final 文本/作废原因,不比时间戳);真机冒烟通过后旧 listener app 才删 |
| 4 policy 抽离 | 改 yml 保存下一句生效(不重启任何进程);eval 一条命令出两维准确率×延迟报表;热词子串守卫测试迁入并通过 |
| 5 adapter 收拢 | **行为一字不变**:四个打断场景真机复测——插话让位、"停下"≤1s、句中应和、说完接管垫话 t0 |

## 4. 结论③:新旧切换不做 feature flag 双跑

直接替换。理由:双跑要维护两套配置分叉;而安全网已经更便宜——

- 阶段3 的录音等价性验证在切换**前**离线完成(议题6);
- 切换本身 = mode 配置里换 app,出问题 git revert 一步回退;
- 旧 listener app 目录在新管道真机跑稳一周内保留,之后删除。

## 5. 挂起项与不阻塞主线的尾巴

- **【阶段3 必做,用户点名不得遗漏】删除 `VoiceSetupConfig` / `voice_setup.yml`**
  (2026-07-19 阶段2 收口时裁决):阶段2 纯化后 audio_capture 已不读它,
  它事实上退化为 listener 私有配置(reachy_present / asr_backend / tts_gate
  三字段全部只影响 listener)。阶段3 listener 重写为 recognize 层时,三字段
  整体迁入 recognize 私有配置(如 `hearing/recognize.yml`),`reachy_present`
  顺带正名(语义 = "要不要跑 ambient 识别 pipeline",候选名 `ambient_channel`),
  然后 **`src/framework/audio/voice_setup.py` 与 `.moss_ws/configs/voice_setup.yml`
  一并删除**。阶段3 验收 grep `VoiceSetupConfig|voice_setup` 零引用。
- **greeting_nucleus**:议题9 已裁决(见 design/lifecycle-nucleus.md)——
  重设计为 LifecycleNucleus 走正常 impulse,原文件已退役(✅ 已落地 2026-07-21)。独立小改动,
  不阻塞五阶段。
- wheel 两个 PR(HearingSpeechTopic 字段、pack/unpack_v2 收编)**终态才提**,
  不阻塞任何阶段(防腐层/兼容层保证两边解耦,议题1/2)。
- `_SUPPRESS_LEAD` 等 T2-5 魔法秒数(对齐表 #5)随阶段3 recognize 重写
  一并收进 TurnPolicy 配置,不单独立项。
