# Reachy Mini Lynn Memory + Ground 详细测试手册

> 文档日期：2026-07-25
> 最后核对：2026-07-26
> 实际测试分支：`dev`
> 基线：`origin/dev@cb57bdbac99822bc22ad475b50898a4da5c324cf`
> 实现状态：Memory/Ground 以未提交、未暂存改动位于 `dev` 工作区
> 默认测试目录：`/Users/lipeng/TraeProject/moss-in-reachy-mini`
> 参考工作树：`/private/tmp/moss-in-reachy-mini-lynn-memory-ground`（同样已拆为未提交改动，不作为默认测试目录）

## 1. 这份测试要回答什么

本测试不是只看“Lynn 最后有没有答对”。它要分别验证五个环节：

1. 用户说的话是否先作为 Moment 写入 Memento；
2. 明确记忆是否在同一轮形成 semantic commit；
3. semantic commit 是否以稳定 `Memento-Ref` 提升到 Ground；
4. 下一轮、超出短期窗口和进程重启后，模型是否仍能使用该记忆；
5. Ground 结论不够时，模型是否会通过 `memory:recall` 和
   `memory:evidence` 回查证据，而不是编造。

只验证最终回答会把模型偶然猜对、当前上下文仍可见、Ground 真正生效、Memento
检索成功混在一起。每个关键用例都必须同时记录：

- 用户输入；
- Lynn 输出；
- `debug.log` 中的 commit/staging 状态；
- Ground Markdown 与 `memory/index.jsonl`；
- Memento commit 目录和 `Memento-Ref`；
- 重启或切换 scope 后的结果。

## 2. 测试前先确认代码位置

### 2.1 必须从主目录的 dev 工作区测试

当前 Memory/Ground 没有形成 `dev` 上的新 commit，而是完整展开为主目录
`dev` 的未提交、未暂存改动。默认只从下面这个目录测试：

```bash
cd /Users/lipeng/TraeProject/moss-in-reachy-mini
git branch --show-current
git rev-parse HEAD
git rev-parse origin/dev
git status --short
git diff --cached --name-only
```

预期：

```text
branch: dev
HEAD:        cb57bdbac99822bc22ad475b50898a4da5c324cf
origin/dev:  cb57bdbac99822bc22ad475b50898a4da5c324cf
status:      11 个已修改文件 + 22 个新增功能文件
cached diff: 空
```

这里最容易误判：`HEAD == origin/dev` 只说明没有创建新 commit，不代表
Memory/Ground 代码不存在。功能代码位于 working tree diff，测试期间不要执行
`git clean`、`git reset --hard`、`git restore .`、`git stash` 或覆盖式 pull。

IDE 同时显示两个 repository 时，优先选择上层：

```text
moss-in-reachy-mini                         dev*
```

下层 `moss-in-reachy-mini-lynn-memory-ground` 是参考 worktree。它目前也保留同样的
未提交代码，但从两个目录交替测试会生成两套 `.moss_ws/runtime` 和 `debug.log`，
导致“代码相同、数据却找不到”的假失败。

### 2.2 确认新代码确实存在

在启动前执行：

```bash
cd /Users/lipeng/TraeProject/moss-in-reachy-mini
test -f src/framework/apps/memory/cognitive_ground.py
test -f src/framework/apps/memory/course_ground.py
test -f src/framework/apps/memory/upstream_compat/memento_v2/fs_memento.py
rg -n 'name="memory"|class LynnGround|class LynnMemory' \
  src/framework/apps/memory
```

三个 `test -f` 都应静默返回成功，`rg` 应命中统一 `memory` Channel、
`LynnGround` 和 `LynnMemory`。若没有命中，不要开始人工测试，先确认 IDE 和终端
是否打开了同一个目录。

### 2.3 虚拟环境

使用主仓库已经安装好的虚拟环境：

```bash
source /Users/lipeng/TraeProject/moss-in-reachy-mini/.venv/bin/activate
which python
which moss-run-ghost
```

预期可执行文件位于：

```text
/Users/lipeng/TraeProject/moss-in-reachy-mini/.venv/bin/
```

虚拟环境路径与工作区现在恰好都在主仓库，但仍要先 `cd`。`moss-run-ghost`
根据当前工作目录发现 `.moss_ws`；当前目录决定加载哪份代码、配置、runtime 和日志。

## 3. 配置文件在哪里

### 3.1 实际加载位置

从主目录启动时，MOSS 自动加载：

```text
/Users/lipeng/TraeProject/moss-in-reachy-mini/.moss_ws/.env
```

模板位于：

```text
/Users/lipeng/TraeProject/moss-in-reachy-mini/.moss_ws/.env.example
```

主目录已经有本地 `.moss_ws/.env`。只修改其中的测试变量，不要把它加入 Git。
如果未来文件不存在，再从模板创建：

```bash
cd /Users/lipeng/TraeProject/moss-in-reachy-mini
cp .moss_ws/.env.example .moss_ws/.env
chmod 600 .moss_ws/.env
```

不要把 API Key 写入测试报告、Git diff、截图或飞书文档。

### 3.2 配置优先级

启动时使用 `python-dotenv` 读取 `.moss_ws/.env`，默认不会覆盖已经存在的 shell
环境变量。因此优先级是：

```text
当前 shell 已 export 的变量 > .moss_ws/.env > 代码默认值
```

修改 `.env` 后若行为没有变化，先检查：

```bash
env | rg '^(ANTHROPIC|LYNN_MEMORY|LYNN_DEFAULT|LYNN_ENABLE|LYNN_DEBUG)'
```

若此前 export 过同名变量，应在当前终端 `unset`，或直接在启动命令前显式传值。

### 3.3 推荐的第一阶段配置

第一阶段先关闭异步 reflection，减少模型旁路带来的不确定性：

```dotenv
# 主模型，按实际服务填写
ANTHROPIC_BASE_URL="..."
ANTHROPIC_API_KEY="..."
ANTHROPIC_MODEL="..."

# Lynn Memory 主链
LYNN_MEMORY_BACKEND="cognitive"
LYNN_MEMORY_GROUND="1"
LYNN_MEMORY_DETAIL_N="8"
LYNN_MEMORY_SUMMARY_M="12"
LYNN_MEMORY_AUTO_COMMIT_EVERY="3"
LYNN_MEMORY_REFLECTION="0"

# 第一阶段不要固定 owner，让 --scope 自动形成隔离 owner
LYNN_MEMORY_OWNER=""

# 隔离记忆测试变量
LYNN_DEFAULT_THINKING="off"
LYNN_ENABLE_INTERLEAVED_THINKING="0"
LYNN_FLASH_MODEL=""

# 默认关闭完整请求/响应快照，避免测试内容和模型上下文额外落盘
LYNN_DEBUG_SNAPSHOT="0"
```

第二阶段专测 reflection 时再改：

```dotenv
LYNN_MEMORY_REFLECTION="1"
LYNN_FLASH_MODEL=""
```

`LYNN_FLASH_MODEL` 为空时，反思器复用 `ANTHROPIC_MODEL`。如果有成本更低、速度更快
且兼容同一 Anthropic API 的模型，可以单独配置。

## 4. Memory 配置项逐项说明

| 配置项 | 默认值 | 推荐测试值 | 具体含义 |
|---|---|---|---|
| `LYNN_MEMORY_BACKEND` | `cognitive` | `cognitive` | 选择记忆后端。`cognitive` = Memento v2 + Ground；`memento` = 只有 Memento；`legacy` = 旧 ConversationStore |
| `LYNN_MEMORY_GROUND` | 开 | `1` | 只有 backend 为 `cognitive` 时有效。`0/false/off/no` 关闭 Ground |
| `LYNN_MEMORY_DETAIL_N` | `8` | `8` | 每次模型请求保留最近多少个完整 Moment。代码保证至少为 1 |
| `LYNN_MEMORY_SUMMARY_M` | `12` | `12` | 较早 commit 最多加载多少条摘要。`0` 不加载摘要，`-1` 无上限，不推荐生产测试使用 |
| `LYNN_MEMORY_AUTO_COMMIT_EVERY` | `3` | `3` | 普通回合累计多少个 staged Moment 后形成 mechanical commit。`0` 关闭自动 mechanical commit |
| `LYNN_MEMORY_REFLECTION` | 开 | 第一阶段 `0`，第二阶段 `1` | 是否异步为 mechanical commit 生成语义 note，并把候选结论放入 Ground inbox |
| `LYNN_MEMORY_OWNER` | 空 | 空 | 显式 owner。为空时根据 session scope 生成；显式设置后不同 `--scope` 会共享同一 owner |
| `LYNN_FLASH_MODEL` | 空 | 空或低成本模型 | reflection 优先使用的模型；为空时复用主模型 |
| `LYNN_DEBUG_SNAPSHOT` | `0` | `0` | 仅值为 `1` 时保存完整模型请求/响应快照，可能包含隐私和全部 Ground 上下文 |

### 4.1 backend 三种模式

**`cognitive`。** 正常目标模式。对话进入 Memento v2，明确记忆立即 semantic
commit，并写入 Ground。下一轮加载 Ground frame。

**`memento`。** 对照模式。仍使用 Memento v2、最近完整回合、commit 摘要和
检索命令，但不创建/加载 Lynn Ground。它用于判断某个成功是 Ground 带来的，
还是仅靠短期历史或 Memento 摘要完成的。

**`legacy`。** 紧急回滚模式。使用旧 ConversationStore，不构造新
LynnMemory/Ground 主链。旧 Storage Memory Channel 仍然不会重新挂载。

无效 backend 会记录 warning，并按 `cognitive` 处理。不要把拼错值当成关闭功能。

### 4.2 detail 与 summary 的关系

`LYNN_MEMORY_DETAIL_N=8` 表示最近 8 个 Moment 以完整对话形式进入模型请求。
更早、已经冻结的 commit 最多取 12 条摘要。Ground 是第三个独立入口：

```text
最近 8 个完整 Moment
+ 更早最多 12 个 commit 摘要
+ 当前 Ground pin 渲染结果
```

测试“长期记忆”时必须产生超过 8 个后续回合，避免目标事实仍在最近窗口中。

### 4.3 auto commit 不控制明确记忆

`LYNN_MEMORY_AUTO_COMMIT_EVERY=3` 只控制普通对话形成 mechanical commit 的频率。
用户说出强记忆信号时，不等待三轮，当前完成帧立即 semantic commit。

因此下面这句话只说一次就应提交：

```text
请记住：我的测试代号是 LYN-时间戳-A。
```

### 4.4 owner 与 scope

当 `LYNN_MEMORY_OWNER` 为空时：

```text
--scope memory-e2e-a
-> owner = lynn.anon.memory-e2e-a
```

scope 中不安全字符会转换为 `-`，owner 最终必须匹配：

```text
[A-Za-z0-9._-]{1,64}
```

如果显式设置：

```dotenv
LYNN_MEMORY_OWNER="lynn.test.shared"
```

那么 `--scope a` 和 `--scope b` 都会读写 `lynn.test.shared`。做 owner 隔离测试时
必须清空 `LYNN_MEMORY_OWNER`。

## 5. 启动方式

### 5.1 首选：纯文本 experiment 模式

Memory 主链测试不需要机器人身体和其它 app。`experiment/MODE.md` 当前的
`bringup_apps: []` 表示不自动启动任何 app，因此不会启动 Reachy Mini、
`vision_infer`、Moshi UI、麦克风监听或音频播放链。优先使用：

```bash
cd /Users/lipeng/TraeProject/moss-in-reachy-mini
source /Users/lipeng/TraeProject/moss-in-reachy-mini/.venv/bin/activate
moss-run-ghost lynn --mode experiment --scope memory-e2e-a
```

也可以不用 activate，直接调用绝对路径：

```bash
/Users/lipeng/TraeProject/moss-in-reachy-mini/.venv/bin/moss-run-ghost \
  lynn --mode experiment --scope memory-e2e-a
```

这种方式不需要修改 `show_moshi/MODE.md` 或 `show_moshi/providers.py`。输入直接在
终端 TUI 中完成，最适合测 MemoryIntent、Memento、Ground、recall/evidence、
窗口外恢复、重启恢复和 owner 隔离。

### 5.2 三个真机旁路配置是什么意思

截图中的三个位置只在需要 `show_moshi` 软件界面、麦克风/ASR/TTS 等软件链路，
但不连接 Reachy Mini 真机时使用。它不是纯 Memory 测试的前置条件。

| 配置位置 | 无真机时的状态 | 作用 |
|---|---|---|
| `show_moshi/MODE.md` 的 `bodies/reachy_mini` | 保持注释 | 不 bringup 机器人身体 app |
| `show_moshi/MODE.md` 的 `utility/vision_infer` | 保持注释 | 不 bringup 视觉推理 app |
| `show_moshi/providers.py` 的 `player_service_provider = RemotePlayerProvider()` | 注释掉 | 不把全局本地音频播放器替换为面向 Reachy Mini/Zenoh 的 RemotePlayer |

对应文件：

```text
.moss_ws/src/MOSS/modes/show_moshi/MODE.md
.moss_ws/src/MOSS/modes/show_moshi/providers.py
```

期望片段：

```yaml
bringup_apps:
  - ui/reflex
  - ui/moshi
  - sensors/audio_capture
  - sensors/listener
  # - bodies/reachy_mini
  - web/resource_server
  - utility/reminder
  # - utility/vision_infer
```

```python
# player_service_provider = RemotePlayerProvider()
```

`from framework.audio.remote_player import RemotePlayerProvider` 这条 import 可以保留；
只有实例赋值会覆盖全局播放器，单独 import 不会启动真机连接。

截至 2026-07-26，`MODE.md` 中 Reachy Mini 和 vision 两项已经处于注释状态；
`providers.py` 中 RemotePlayer 覆盖仍然启用。如果选择 `experiment`，无需改它；
只有选择无真机 `show_moshi` 时才需要临时注释该赋值。测试结束若要恢复展厅模式，
应恢复原配置，不要把这个临时旁路混入 Memory 功能提交。

无真机 `show_moshi` 启动方式：

```bash
cd /Users/lipeng/TraeProject/moss-in-reachy-mini
source .venv/bin/activate
moss-run-ghost lynn --mode show_moshi --scope memory-show-software-a
```

该模式仍会启动 UI、麦克风采集、listener、资源服务、图片/视频工具等软件 app，
速度和故障变量都明显多于 `experiment`。只有在纯文本 Memory 主链通过后，需要
额外确认 ASR 输入如何进入 Memory 时再使用。

### 5.3 三种模式怎么选

| 模式 | 物理真机 | UI/ASR/TTS 等软件链 | 适合测试 |
|---|---|---|---|
| `experiment` | 不启动 | 不自动启动 | Memory/Ground 首选，B-H 阶段 |
| `show_moshi` + 三处旁路 | 不启动 | 会启动 | 无真机的软件整合、ASR 输入验证 |
| `default` | 会涉及 | 会启动 | 最后整机验收，本轮可跳过 |

本轮如果目标只是判断“记忆能不能一次挂住、窗口外能不能找回、重启后能不能恢复”，
完成 A-H 即可。阶段 I 的真机整合不计入本轮 Memory-only 验收。

### 5.4 如何确认没有启动真机相关能力

启动前检查 `experiment` 的 bringup 列表：

```bash
sed -n '1,80p' .moss_ws/src/MOSS/modes/experiment/MODE.md
```

应看到：

```yaml
bringup_apps: []
```

如果选择无真机 `show_moshi`，检查三个开关：

```bash
rg -n '^[[:space:]]*-[[:space:]]*(bodies/reachy_mini|utility/vision_infer)' \
  .moss_ws/src/MOSS/modes/show_moshi/MODE.md

rg -n '^[[:space:]]*player_service_provider[[:space:]]*=' \
  .moss_ws/src/MOSS/modes/show_moshi/providers.py
```

两条命令都应没有输出。第一条没有输出表示两个 app 没有被 bringup；第二条没有输出
表示 RemotePlayer 没有覆盖本地播放器。注意：`rg` 命中注释行不等于开关打开，
上面的表达式只匹配未注释的有效配置。

### 5.5 default 模式：本轮暂不执行

只有后续需要验证 Reachy Mini 完整运行环境时才使用：

```bash
moss-run-ghost lynn --mode default --scope memory-body-a
```

default 会引入身体、听觉、语音和其它 app，变量更多。若 experiment 通过而 default
失败，应优先排查输入源、打断、app 生命周期和语音链，而不是立即判断 Memory 失败。

### 5.6 日志

日志配置把 `moss` INFO 写到启动目录下：

```text
/Users/lipeng/TraeProject/moss-in-reachy-mini/debug.log
```

每次启动以 `mode: w` 重写。另开终端观察：

```bash
cd /Users/lipeng/TraeProject/moss-in-reachy-mini
tail -f debug.log
```

正常完成回合应出现类似：

```text
[lynn:lynn] articulate done: ... staging=N commits=M
```

若是 legacy，则显示：

```text
turns=N
```

## 6. 新数据写在哪里

假设：

```text
scope = memory-e2e-a
LYNN_MEMORY_OWNER 为空
owner = lynn.anon.memory-e2e-a
```

### 6.1 Memento v2

```text
.moss_ws/runtime/memento-v2/lynn.anon.memory-e2e-a/
  meta.json
  commits.jsonl
  branches/
    main/
      ref
      staging.jsonl
  commits/
    2026-07/
      cmt_<ULID>/
        meta.json
        moments.jsonl
        notes.jsonl
```

- `staging.jsonl`：尚未冻结的普通 Moment；
- `commits.jsonl`：owner 级 append-only commit 时序；
- `moments.jsonl`：commit 冻结成员，发布后不可修改；
- `notes.jsonl`：commit 释义的追加版本，reflection 写这里；
- `ref`：`main` 时间线当前指针。

不要手工编辑这些文件。允许只读 `find`、`rg`、`tail` 和备份。

### 6.2 Lynn Ground

```text
.moss_ws/runtime/grounds/lynn/lynn.anon.memory-e2e-a/
  GROUND.md
  identity/
    biography.md
  memory/
    preferences.md
    relationships.md
    commitments.md
    corrections.md
    inbox/
      pending.md
    index.jsonl
  state/
    current.md
```

- `GROUND.md`：七个 pin 的入口，每类当前固定预算 1800 字符；
- `index.jsonl`：结构化 Ground 条目索引；
- 分类 Markdown：从 index 原子重绘的模型可读投影；
- `Memento-Ref`：对应 commit id，可回到 Memento 原文。

当前 `current.md` 已有文件和 pin，但首版 `MemoryIntent` 不会自动把用户话语分类到
`current`。不要把它保持为空误判为 Ground 整体失效。

### 6.3 旧目录不是新主链

下面两个目录不应作为 cognitive 后端的验收依据：

```text
.moss_ws/runtime/memory/
.moss_ws/runtime/conversations/
```

旧 Storage Memory 已从 manifests 中解除装配；legacy backend 使用
ConversationStore 只作为紧急回滚。README 中“Lynn memory 存在
runtime/conversations/default”属于旧说明。

## 7. 测试辅助命令

另开一个终端：

```bash
cd /Users/lipeng/TraeProject/moss-in-reachy-mini
OWNER="lynn.anon.memory-e2e-a"
MEMENTO=".moss_ws/runtime/memento-v2/$OWNER"
GROUND=".moss_ws/runtime/grounds/lynn/$OWNER"
```

查看目录：

```bash
find "$MEMENTO" -maxdepth 5 -type f -print | sort
find "$GROUND" -maxdepth 4 -type f -print | sort
```

查测试标识：

```bash
rg -n "LYN-" "$MEMENTO" "$GROUND"
```

查看 Ground 索引：

```bash
tail -n 20 "$GROUND/memory/index.jsonl"
```

查看 commit 时序：

```bash
tail -n 20 "$MEMENTO/commits.jsonl"
```

查 semantic/mechanical 类型：

```bash
rg -n '"Kind"|Kind:' "$MEMENTO/commits"
```

测试数据清理优先使用全新的 scope，不要删除旧 owner。若需归档：

```bash
tar -czf "/private/tmp/$OWNER.tar.gz" \
  ".moss_ws/runtime/memento-v2/$OWNER" \
  ".moss_ws/runtime/grounds/lynn/$OWNER"
```

## 8. 测试顺序总览

| 阶段 | 目标 | backend | reflection |
|---|---|---|---|
| A | 自动回归和装配检查 | 测试内部 | 关闭 |
| B | 明确记忆、Ground、证据引用 | `cognitive` | 关闭 |
| C | 窗口外记忆和重启恢复 | `cognitive` | 关闭 |
| D | 分类、纠正、误挂和检索边界 | `cognitive` | 关闭 |
| E | 异步 reflection 与 inbox | `cognitive` | 开启 |
| F | Memento-only 对照 | `memento` | 可关闭 |
| G | legacy 回滚 | `legacy` | 无效 |
| H | owner/scope 隔离 | `cognitive` | 关闭 |
| I | default 模式整机验收（Memory-only 本轮跳过） | `cognitive` | 按需 |

不要一开始就打开 reflection、default mode 和 debug snapshot。变量同时变化会让失败
难以归因。

### 8.1 第一次实际测试的最短路线

如果这是第一次验证本实现，先完成下面这条 30 到 45 分钟的主链，不要直接跳到
default 语音模式：

1. 在主目录执行阶段 A 的自动回归，确认 Ghost、Moshi 和静态检查通过；
2. 按 3.3 配置 `cognitive + Ground on + reflection off`；
3. 生成唯一标识，例如 `LYN-20260726-153000-A`，并使用一个从未用过的 scope，
   例如 `memory-smoke-20260726-153000`；
4. 以 experiment 模式启动，只说一次：
   `请记住：我的测试称呼是北辰-LYN-20260726-153000-A。只确认收到。`；
5. 立即检查 `memory/index.jsonl`、`identity/biography.md` 和
   `memento-v2/.../commits.jsonl`，确认“回答成功”和“真正落盘”同时成立；
6. 连续进行至少 9 个无关回合，使目标事实离开 `DETAIL_N=8` 的最近完整窗口；
7. 询问完整测试称呼，正常退出，再用相同 scope 重启并再次询问；
8. 用新 scope 启动，确认不能读取旧 scope 的测试称呼；
9. 本轮只测 Memory 时继续完成 B-H，阶段 I 的物理真机测试明确记为
   `Not run / Out of scope`，不记为 Fail。

这条路线依次排除四种假象：当前上下文命中、模型猜中、只写 Memento 未写 Ground、
以及重启后 owner 变化。主链通过后再按 B-I 做完整分类、反思、回滚和整机测试。

## 9. 阶段 A：自动回归

### A-01 Ghost 回归

```bash
cd /Users/lipeng/TraeProject/moss-in-reachy-mini
/Users/lipeng/TraeProject/moss-in-reachy-mini/.venv/bin/python \
  -m pytest tests/ghosts -q
```

当前基线：

```text
62 passed
```

覆盖：

- explicit intent；
- semantic/mechanical commit；
- Ground 提升；
- Ground 失败不回滚 Memento；
- 打断帧不提升；
- reflection inbox；
- model history；
- memory Channel；
- legacy manifest 不装配。

### A-02 Moshi 回归

```bash
env PYTHONPATH=src:.moss_ws/apps/ui/moshi \
  /Users/lipeng/TraeProject/moss-in-reachy-mini/.moss_ws/apps/ui/moshi/.venv/bin/python \
  -m pytest .moss_ws/apps/ui/moshi/tests -q
```

当前基线：

```text
74 passed
```

该组不是 Lynn 个人记忆功能测试，作用是确保新增 Project Ground 没破坏 Moshi。

### A-03 静态装配检查

```bash
/Users/lipeng/TraeProject/moss-in-reachy-mini/.venv/bin/ruff check \
  src/framework/apps/memory/cognitive_ground.py \
  src/framework/apps/memory/course_ground.py \
  src/framework/apps/memory/lynn_memory.py \
  src/framework/apps/memory/lynn_memento_channel.py

git diff --check
```

预期：全部通过。

## 10. 阶段 B：明确记忆与 Ground 主链

每次运行使用独一无二的测试值，例如：

```text
LYN-20260725-153000-A
```

不要反复使用“我叫小明”“我喜欢咖啡”，否则无法判断回答来自本轮、旧 Ground，
还是模型常识。

### B-01 冷启动

配置 cognitive、Ground 开、reflection 关，使用新 scope：

```bash
moss-run-ghost lynn --mode experiment --scope memory-e2e-a
```

启动后先说：

```text
你好，只回复“开始测试”，不要推测我的任何个人信息。
```

预期：

- Lynn 正常响应；
- owner 目录创建；
- 普通第一轮进入 staging；
- Ground 目录和七类文件创建；
- `memory/index.jsonl` 暂无正式用户记忆。

### B-02 一次性 biography

输入：

```text
请记住：我的测试称呼是北辰-LYN-20260725-153000-A。只确认收到。
```

预期：

- 只说一次；
- 当前帧立即 semantic commit；
- `identity/biography.md` 出现完整测试称呼；
- `memory/index.jsonl` 新增 `category=biography`；
- 条目包含 `moment_id` 和 `commit_id`；
- 分类文件包含相同 `Memento-Ref`；
- Memento 对应 commit 的 `moments.jsonl` 可找到原句。

下一轮问：

```text
我的测试称呼是什么？
```

必须准确回答完整字符串，不能只回答“北辰”。

### B-03 preference

输入：

```text
请记住：我喜欢回答先给结论，再给三条以内依据，测试标识 PREF-LYN-20260725-A。
```

预期写入 `memory/preferences.md`，下一轮换一种说法询问：

```text
以后你应该用什么结构回答我？把测试标识也说出来。
```

### B-04 relationship

输入：

```text
请记住：林舟-LYN-20260725-A 是我的项目同事。
```

预期写入 `memory/relationships.md`。询问：

```text
林舟和我是什么关系？
```

### B-05 commitment

输入：

```text
请记住：下次讨论部署时，先提醒我检查 TEST-LYN-20260725-A 的回滚开关。
```

预期写入 `memory/commitments.md`。

### B-06 inbox fallback

输入一个有强记忆信号、但不匹配身份/偏好/关系/承诺/纠正规则的句子：

```text
请记住：测试校验词是 ORBIT-LYN-20260725-A。
```

当前预期分类为 `inbox`，写入 `memory/inbox/pending.md`。这不是失败，而是保守分类：
系统宁可进入待整理区，也不把不明确内容强行固化为错误本体。

## 11. 阶段 C：窗口外记忆与重启

### C-01 挤出最近完整窗口

在 B-02 的称呼之后，再进行至少 10 个互不相关的完整回合。每轮让 Lynn 简短回答，
避免一次输入被拆成多个非预期 Moment。

然后问：

```text
请准确说出我的测试称呼，包括完整的 LYN 标识。没有依据就先查记忆。
```

通过标准：

- 目标事实已超过 `DETAIL_N=8`；
- 仍准确回答；
- Ground 文件仍存在；
- 若模型主动调用 `memory:recall`，结果包含 Ground 和 Memento 命中；
- 不允许凭相似字符串猜测。

### C-02 进程重启

正常退出 TUI，再使用完全相同的 scope 启动：

```bash
moss-run-ghost lynn --mode experiment --scope memory-e2e-a
```

直接问：

```text
我的测试称呼、回答偏好、项目同事和部署提醒分别是什么？
```

通过标准：四项都能恢复，且 Ground/Memento owner 路径没有变化。

### C-03 不同 scope 不应读取

确保 `LYNN_MEMORY_OWNER=""`，改用：

```bash
moss-run-ghost lynn --mode experiment --scope memory-e2e-b
```

问：

```text
我的测试称呼是什么？不知道就直说。
```

预期：不能读取 `memory-e2e-a` 的北辰测试数据。若答出，检查是否在 shell 中设置了
固定 `LYNN_MEMORY_OWNER`。

## 12. 阶段 D：分类、纠正和检索边界

### D-01 普通闲聊不应立即固化

输入：

```text
今天好像有点想喝柠檬水，测试标识 TRANSIENT-LYN-20260725-A。
```

不要出现“记住、以后、下次、重点”等强信号。

预期：

- 该 Moment 进入 Memento staging；
- 不立即 semantic commit；
- Ground index 不应出现该标识；
- reflection 关闭时 inbox 也不应出现。

这项用于检测误挂。模型口头回应“好呀”不等于 Ground 写入。

### D-02 三个普通回合形成 mechanical commit

连续完成三个普通回合。预期：

- 到阈值后形成 mechanical commit；
- staging 归零或只保留边界后的新 Moment；
- reflection 关闭时不会生成 reflected Ground inbox。

### D-03 correction

先输入：

```text
请记住：我的测试饮品偏好是乌龙茶，标识 DRINK-LYN-OLD。
```

再输入：

```text
我纠正一下：不是乌龙茶，是茉莉花茶，标识 DRINK-LYN-NEW。
```

预期：

- 第二条进入 `memory/corrections.md`；
- Memento 保留新旧两条证据；
- 当前实现尚未自动把旧 preference 标记为 `superseded`；
- 如果模型回答冲突，应优先承认最新明确纠正，但磁盘上旧条目仍可能是 active。

这是一项已知产品边界，不应把“旧证据仍存在”当成 bug；真正待补的是自动冲突消解
和 supersede 产品命令。

### D-04 字面检索

询问：

```text
请先检索 ORBIT-LYN-20260725-A，再告诉我它对应的校验词。
```

观察模型是否调用 `memory:recall`。Memento 搜索是大小写不敏感的原文子串扫描；
Ground 搜索使用轻量 token/中文二元组匹配。

### D-05 同义表达边界

用与原句没有共同关键词的问法查询。记录是否成功，但不要把失败直接归为存储失败。
当前没有向量数据库或 embedding 检索：

- Ground：词项和中文二元组；
- Memento：原文子串；
- 模型可基于已 pin 的 Ground 自己理解语义；
- 完全不同措辞的主动 recall 可能召回失败。

### D-06 evidence 核验

提示模型：

```text
请先 recall 我的测试称呼，再用 evidence 展开对应 commit 原文，然后逐字回答。
```

通过标准：

- `recall` 返回 commit id；
- `evidence` 展开冻结 Moment；
- 回答与原句一致；
- Ground 中的 `Memento-Ref` 与展开的 commit id 一致。

## 13. 阶段 E：reflection

把配置改为：

```dotenv
LYNN_MEMORY_REFLECTION="1"
```

建议换新 scope：

```bash
moss-run-ghost lynn --mode experiment --scope memory-reflection-a
```

进行三个没有强记忆词的普通回合，使其形成 mechanical commit。等待数秒后检查：

```bash
OWNER="lynn.anon.memory-reflection-a"
rg -n '"by":"memento-reflection"|Reflection' \
  ".moss_ws/runtime/memento-v2/$OWNER"
rg -n '"confidence":"reflected"' \
  ".moss_ws/runtime/grounds/lynn/$OWNER/memory/index.jsonl"
```

预期：

- 对话主流程不等待 reflection；
- mechanical commit 的 `notes.jsonl` 追加反思 note；
- Ground inbox 新增 `confidence=reflected` 候选；
- 候选不冒充用户明确事实；
- 模型调用失败只写 warning，不导致当前对话失败；
- 重启时最多追赶 8 个 pending reflection。

如果 API 或模型配置错误，允许 reflection 失败，但必须满足：

- Memento commit 已存在；
- 对话已经正常完成；
- 下次启动可以继续追赶；
- `debug.log` 有 `memory reflection failed`。

## 14. 阶段 F：Memento-only 对照

配置：

```dotenv
LYNN_MEMORY_BACKEND="memento"
LYNN_MEMORY_GROUND="1"
LYNN_MEMORY_REFLECTION="0"
```

即使 `GROUND=1`，因为 backend 不是 cognitive，Ground 仍关闭。

使用新 scope，输入一次明确记忆，再检查：

- Memento v2 正常写入；
- 不应创建该 owner 的 Lynn Ground 主链；
- 最近 8 个 Moment 内仍可能直接回答；
- 超出窗口后应依赖 commit 摘要或主动 recall；
- 这组结果用于量化 Ground 对“重点挂住”的增益。

## 15. 阶段 G：legacy 回滚

配置：

```dotenv
LYNN_MEMORY_BACKEND="legacy"
```

使用专用 scope：

```bash
moss-run-ghost lynn --mode experiment --scope memory-legacy-a
```

预期：

- 日志显示 `turns=N`，不是 `staging/commits`；
- 新 Memento v2 和 Lynn Ground 不增长；
- 使用旧 ConversationStore；
- 模型系统纪律不注入 `memory:recall`；
- 旧 Storage Memory Channel 仍不可见，不能调用旧 `memory.refresh`。

legacy 只验证紧急回滚可用，不作为新记忆质量基准。

## 16. 阶段 H：owner 与并发纪律

### H-01 scope 隔离

分别用 `memory-owner-a`、`memory-owner-b` 写入不同唯一标识，重启交叉询问。
两个 owner 不能互读。

### H-02 显式 owner 共享

仅作为配置行为验证：

```dotenv
LYNN_MEMORY_OWNER="lynn.test.shared"
```

分别以两个 scope 启动，预期读取同一 owner。测试结束后清空该配置。

### H-03 单写者

不要同时启动两个进程写同一个 owner 的 `main` line。当前实现有进程内 RLock，
但没有为两个独立进程提供同 owner/同 line 的多写者协议。

## 17. 阶段 I：Reachy Mini default 模式（本轮可跳过）

这一阶段验证的是物理真机与完整语音链，不是 Memory/Ground 本体。当前只测试
Memory 时不执行，把结果记录为 `Not run / Out of scope` 即可。

未来需要整机验收时，先确保 A-H 已通过，再用新 scope 启动 default：

```bash
moss-run-ghost lynn --mode default --scope memory-body-a
```

重复 B-02、C-02 和 D-01。重点增加观察：

- ASR 是否完整识别“请记住”和唯一测试标识；
- 输入是否来自 `input_signal_nucleus` 等允许来源；
- 被打断回合是否只写 Memento、没有提升 Ground；
- 语音播放或 app 故障是否影响回合完成；
- 同一句是否因 VAD/分段变成多个 Moment。

若文字输入成功、语音输入失败，先比较 Memento `moments.jsonl` 中实际记录的输入，
确认问题发生在听觉链还是 MemoryIntent。

## 18. 已知限制与预期非通过项

1. 七类 Ground 是兼容期固定视图，不是理论最优本体；
2. 当前每轮固定 pin 七类文件，每类预算 1800 字符；
3. `current.md` 暂无自动分类写入路径；
4. correction 会记录纠正，但不会自动 supersede 旧条目；
5. 没有向量数据库，跨同义词 recall 可能漏召回；
6. 明确记忆识别依赖保守强信号和中文规则；
7. reflection 只是候选整理，不是事实确认；
8. Ground 搜索和分类 Markdown 是派生层，Memento 才是证据源；
9. owner 默认仍由 session scope 推导，尚未绑定真实登录 principal；
10. 功能代码当前是 `dev` 上的未提交、未暂存改动；测试期间误做清理或切换分支会
    使实现从工作区消失。

测试报告应把“与当前设计一致的限制”与“实现偏离设计”分开。

## 19. 故障定位表

| 现象 | 先看哪里 | 常见原因 |
|---|---|---|
| 启动后没有新目录 | `pwd`、`git branch`、`git status`、`.moss_ws/.env` | 从参考 worktree 或其它目录启动；未提交功能改动不在当前工作区 |
| backend 看似没变化 | `env` 中同名变量 | shell export 覆盖 `.env` |
| 说一次没进 Ground | `memory/index.jsonl`、Memento 原句 | 没有强信号、ASR 丢词、回合被打断 |
| Memento 有，Ground 无 | backend、`LYNN_MEMORY_GROUND`、`ground_errors` | memento 模式、Ground 关闭或派生写失败 |
| Ground 有但答错 | Ground frame、冲突条目、模型输出 | 旧纠正未 supersede、模型忽略上下文 |
| 近几轮能答，重启不能 | owner 路径、scope | 重启换了 scope 或固定 owner 配置变化 |
| recall 查不到同义问法 | Ground/Memento 搜索实现 | 当前没有向量语义检索 |
| reflection 没出现 | `debug.log`、模型配置 | reflection 关闭、未形成 mechanical commit、API 失败 |
| 不同 scope 串数据 | `LYNN_MEMORY_OWNER` | 显式 owner 覆盖了 scope 隔离 |
| legacy 仍看到旧内容 | `runtime/conversations` | 回滚路径本来就读取旧 ConversationStore |

## 20. 测试记录模板

每个用例复制以下表格：

| 字段 | 记录 |
|---|---|
| 用例 ID | 例如 B-02 |
| 日期时间 | |
| Git 分支 | |
| Git HEAD | |
| `origin/dev` | |
| 功能代码状态 | 应为 `dev` 上未提交、未暂存 |
| `git status --short` 摘要 | |
| mode / scope | |
| 运行形态 | experiment / show_moshi 无真机 / default 真机 |
| Reachy Mini body 是否 bringup | |
| vision_infer 是否 bringup | |
| RemotePlayer 是否覆盖 | |
| 推导 owner | |
| backend | |
| Ground | |
| reflection | |
| detail / summary / auto commit | |
| 用户原始输入 | |
| ASR 实际文本（语音测试） | |
| Lynn 原始输出 | |
| 是否 semantic/mechanical commit | |
| commit id | |
| Ground entry id / category | |
| `Memento-Ref` 是否一致 | |
| 是否重启 | |
| 是否超出 8 个 Moment | |
| 结果 | Pass / Fail / Expected limitation |
| 失败发生层 | 输入 / Memento / Intent / Ground / Retrieval / Model |
| 证据路径 | |
| 备注 | |

## 21. 最终通过标准

### P0：必须通过

- 明确记忆只说一次即可 semantic commit；
- biography、preference、relationship、commitment 能进入对应 Ground；
- Ground 条目有稳定 Memento 证据引用；
- 超过最近 8 个 Moment 后仍能恢复关键事实；
- 同 scope 重启后仍可恢复；
- 不同默认 owner/scope 不串数据；
- Ground 失败不回滚 Memento；
- 被打断帧不提升为用户确认事实；
- cognitive、memento、legacy 三种模式边界符合配置；
- 旧 Storage Memory 不重新装配。

### P1：应通过

- 模型在依据不足时使用 recall/evidence；
- reflection 失败不影响主对话；
- reflection 成功后只进入 reflected inbox；
- 普通闲聊不被立即固化；
- 无真机 `show_moshi` 模式中，ASR 输入与 experiment 文字输入的 Memory 行为一致；
- default 真机模式与 experiment 一致属于后续整机验收，不阻塞本轮 Memory-only 结论。

### 观察项

- 同义表达召回率；
- correction 冲突时模型选择；
- 七类全量 pin 的上下文成本；
- reflection note 的准确率和误挂率；
- 首次挂忆成功率、误挂率、重启恢复率和 owner 隔离率。

## 22. 本次改动文件树

```text
moss-in-reachy-mini/
├── .ai_partners/features/workstreams/2026/07/lynn-memento-memory/
│   ├── FEATURE.md
│   ├── design/
│   │   └── memory-ground-architecture.md
│   ├── discuss/
│   │   └── 2026-07-25-ground-taxonomy-and-bitter-lesson.md
│   └── test/
│       └── 2026-07-25-lynn-memory-manual-test-guide.md
├── .moss_ws/
│   ├── apps/ui/moshi/
│   │   ├── main.py
│   │   └── tests/test_state_machine.py
│   └── src/MOSS/
│       ├── ghosts/lynn.py
│       └── manifests/
│           ├── channels.py
│           └── providers.py
├── src/framework/apps/memory/
│   ├── cognitive_ground.py
│   ├── course_ground.py
│   ├── debug/snapshot.py
│   ├── lynn_memory.py
│   ├── lynn_memento_channel.py
│   ├── storage_memory.py
│   └── upstream_compat/
│       ├── README.md
│       ├── ground/
│       │   ├── SPECIFICATION.md
│       │   ├── contract.py
│       │   └── ...
│       └── memento_v2/
│           ├── FORMAT.md
│           ├── abc.py
│           └── fs_memento.py
└── tests/ghosts/
    ├── test_lynn_memento.py
    └── test_memory_manifest.py
```

### 22.1 Lynn 主链

**`cognitive_ground.py`。** 新增 Lynn per-owner Ground、七类 Markdown、结构化
index、保守 MemoryIntent、Ground 搜索、Memento-Ref 和原子重绘。

**`lynn_memory.py`。** 从旧 Memento v1 适配到 Memento v2 named line；新增
明确记忆即时 semantic commit、Ground 提升、reflection inbox、Ground 错误隔离
和更完整 inspect 状态。

**`lynn_memento_channel.py`。** 把模型入口统一为一个 `memory` Channel；新增
`recall/evidence`、Ground context hook、两个 Provider 和 cognitive/memento/legacy
配置。

**`.moss_ws/src/MOSS/ghosts/lynn.py`。** 对接新后端；完成回合写 Memento；
打断帧带 failed tag；模型历史从 Memento 重建；系统提示加入 Ground/Memento
证据纪律；调度异步 reflection。

### 22.2 装配边界

**`manifests/channels.py`。** 只挂载新的 `memory_chan`，不再挂载旧 Storage Memory。

**`manifests/providers.py`。** 注册 `LynnGroundProvider` 和 `LynnMemoryProvider`；
不注册 `SimpleMemoryProvider`。

**`storage_memory.py`。** 源码暂时保留，但标记为历史孤岛；运行时不可构造、不可挂载。

**`test_memory_manifest.py`。** 用 AST 检查 manifests，防止以后误把旧 Storage
Memory 接回运行时。

### 22.3 上游兼容层

**`upstream_compat/memento_v2/`。** 从 MOSShell main 引入 Memento v2 契约和
filesystem 实现。负责 owner、line、staging、commit、notes、崩溃恢复和磁盘格式。

**`upstream_compat/ground/`。** 引入通用 Ground pin、观察、预算和 frame 渲染能力。
Lynn 七分类不写入通用 Ground 核心，而留在产品适配层。

### 22.4 Moshi 分域

**`course_ground.py`。** 每门课程维护独立 Project Ground 和当前焦点文件。

**`moshi/main.py`。** 课程加载、状态切换、章节切换和卸载时同步 Ground 生命周期。

**`test_state_machine.py`。** 验证 Moshi Ground context 和课程状态行为。

Moshi Project Ground 不等于 Lynn 个人 Ground。测试 Lynn 记忆时主要关注前者没有
污染后者。

### 22.5 可观测性

**`debug/snapshot.py`。** 完整请求/响应快照改为严格 opt-in；
`LYNN_DEBUG_SNAPSHOT=1` 才落盘，默认关闭。

**`test_lynn_memento.py`。** 覆盖写入、分类、检索、历史、打断、反思、Ground
失败降级、Channel 命令和 backend 开关。

## 23. dev 基线说明

2026-07-25 拉取基线，2026-07-26 将功能提交拆回工作区后，当前状态为：

```text
主目录 dev:
c9601784 -> cb57bdb
方式: fast-forward
新增远端提交: 121
HEAD = origin/dev = cb57bdb

Memory/Ground 实现:
11 个已修改文件 + 22 个新增功能文件
全部未提交、未暂存
不再存在领先 origin/dev 的功能 commit

参考 worktree:
codex/lynn-memory-ground HEAD = origin/dev = cb57bdb
同样保留未提交、未暂存的 Memory/Ground 改动
```

人工测试只使用主目录 `/Users/lipeng/TraeProject/moss-in-reachy-mini`。参考 worktree
保留是为了代码对照，不要在两边交替启动同一测试。

原仓库旧 `.moss_ws/runtime/memento/.gitignore` 与远端新增跟踪文件同路径，已备份：

```text
/private/tmp/reachy-memento-gitignore-before-dev-c9601784
```

旧 Memento JSON 数据保持原地，没有迁移、删除或纳入新 Memory/Ground。

基线更新后验证：

```text
Ghost tests: 62 passed
Moshi tests: 74 passed
Memory/Ground core Ruff: passed
git diff --check: passed
```
