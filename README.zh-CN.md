<p align="center">
  <img src="assets/architecture/moss-reachy-butterfly.zh-CN.png" alt="MOSS Ghost 与 Reachy Mini 的感知–动作闭环" width="100%">
</p>

<h1 align="center">Reachy Mini Node</h1>

<p align="center">
  让 MOSS Ghost 通过 Reachy Mini 感知现实、表达意图、执行动作。
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12 or newer"></a>
  <a href="https://github.com/GhostInShells/MOSShell/releases/tag/v0.1.0-beta3"><img src="https://img.shields.io/badge/MOSS-v0.1.0--beta3-4f6f8f" alt="MOSS v0.1.0-beta3"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-356a49" alt="Project code: MIT"></a>
  <a href="docs/HARDWARE_TESTING.md"><img src="https://img.shields.io/badge/Status-Experimental-b77d32" alt="Experimental"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> · <a href="#三个主通道">主通道</a> · <a href="docs/ARCHITECTURE.zh-CN.md">架构详解</a> · <a href="#动作如何执行">动作机制</a> · <a href="#文档导航">文档导航</a>
</p>

---

通过一个节点，把 MOSS Ghost 接入 Reachy Mini。机器人侧负责电机、扬声器、摄像头和麦克风；
Host 侧负责推理、语音识别和轮次判断。可以使用内置 Ghost，也可以接入自己的 Host。

[架构详解与调用时序](docs/ARCHITECTURE.zh-CN.md)

> [!NOTE]
> 当前为实验阶段。离线测试验证软件契约，真实设备的结果与未测试能力单独记录。
> 首次连接请使用[真机验收清单](docs/HARDWARE_TESTING.md)。

## 快速开始

根据设备选择入口。下面的命令均在仓库根目录执行。

### 没有机器人

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Python 3.12：

```bash
uv sync --locked --python 3.12
uv run --locked --no-sync pytest -q tests/test_matrix_smoke.py
```

离线 Echo 测试验证真实本地 mesh 传输、发现、status、宏和合成 PCM，不模拟电机和摄像头。

### 连接真实 Reachy Mini

先启动 Reachy Mini daemon。仓库固定 SDK **1.14.0**，版本对齐和系统媒体依赖见
[INSTALL.md](INSTALL.md)。

```bash
uv sync --locked --python 3.12 --extra hardware
uv run --locked --no-sync moss nodes install .
```

在启动环境配置 `DEEPSEEK_API_KEY`，并按安装文档安装 DSH `0.2.0-rc.2`。
TTS/ASR 使用 `SEED_API_KEY`；只测动作时设 `REACHY_NODE_DISABLE_TTS=1`。

```bash
uv run --locked --no-sync moss-ghost \
  --mode default --network local --voice none run deepseek
```

该命令自动启动身体，同一机器人只运行一个节点。验证麦克风传输与 ASR 后，再改为 `--voice listen`。
远程 daemon 使用 `REACHY_NODE_HOST`。Host 的密钥需在启动环境导出；根目录 `.env` 配置节点进程，
不会配置父进程 Host。

<details>
<summary><strong>接入自己的 Ghost 或跨机器部署</strong></summary>

两端网络配置和 scope 需匹配，命令路径使用当前 Host 实际列出的 mesh 别名。
外部拉起、音频采集 Provider 和共享媒体索引见[集成指南](docs/INTEGRATION.md)。

</details>

## 三个主通道

| 👁 Vision · 视觉 | 🤖 Body · 身体 | 🔊 Sound · 声音 |
| :--- | :--- | :--- |
| `vision` | `body` | `sound` |
| 摄像头画面、在场信息、外观参考 | 头部、天线、舞蹈、表情与空闲追踪 | 音频播放、暂停恢复、音量 |
| `look` · `show_appearance` | `dance` · `emoji` · `start_tracking_face` | `play_sound` · `stop_sound` · `set_volume` |

三个通道是同一个 mesh 根节点下的兄弟通道；录像等属于辅助能力。
语音输出保留在根节点的 `say`/`mute`；板载麦克风以 PCM 流送往 Host，监听、ASR 和轮次判断在 Host 处理。

## 动作如何执行

**空闲追踪 → 暂停追踪 → 头部回正 → 执行身体动作 → 恢复追踪。**

- 唤醒后自动选择可见人脸。`start_tracking_face` 可以传可见目标名称；不传则自动选择。
- `head_tracking: auto` 优先使用可连接的外部检测服务，否则使用SDK 内置的本地 YuNet 匿名人脸检测。
  首次使用可能需要下载 SDK 固定版本模型。按身份认人和手势识别需要外部服务；显式 `external` 模式保留该依赖。
- 电机动作共用互斥控制，取消动作时也会释放控制权。视觉读取与声音播放有独立通道，不触发头部回正。
- `stop_tracking_face` 切回呼吸；`head_reset` 默认保留空闲策略。`emotion` 作为 `emoji` 的兼容别名保留。
- `waken` 与 `asleep` 表示电机生命周期。命令执行不再增加供模型切换的 `running` 状态；
  也不因空闲超时自动转入休眠。

通道路径迁移与控制权边界见[通道及动作设计](docs/CHANNELS.md)。

## 文档导航

| 开始使用 | 开发与协作 | 开源发布 |
| :--- | :--- | :--- |
| [安装与排障](INSTALL.md) | [贡献指南](CONTRIBUTING.md) | [GitHub / Hugging Face](docs/RELEASING.md) |
| [集成指南](docs/INTEGRATION.md) | [节点契约](NODE.md) | [开源审计与推广建议](docs/OPEN_SOURCE_AUDIT.zh-CN.md) |
| [真机验收](docs/HARDWARE_TESTING.md) | [安全与隐私](SECURITY.md) | [第三方来源](THIRD_PARTY_NOTICES.md) |

## 开发与验证

```bash
# 完整离线测试：需要 hardware Python 依赖，不需要连接机器人
uv run --locked --no-sync pytest -q
python3 scripts/check_publication.py
python3 scripts/check_assets.py

# 只读检查真实 daemon
uv run --locked --no-sync python scripts/hardware_smoke.py
```

<details>
<summary><strong>执行真实设备验收</strong></summary>

先退出已有 Ghost/节点。该命令会让机器人运动，并播放一声低音量短音。
测试使用离线模型，不保存摄像头或麦克风内容：

```bash
uv run --locked --no-sync python scripts/hardware_smoke.py --motion
```

云模型、TTS 和 ASR 需单独验收。表情动作以 JSON 提供，可选表情音效不随仓库分发；
TTS 和用户自备音频播放独立工作，详见[安装说明](INSTALL.md)。

</details>

新增开发者注释和诊断日志使用英文；中文语音语料和已有复杂模型提示保留，以覆盖多语言行为。

## 许可证

项目自有贡献采用 [MIT](LICENSE)。第三方代码和资源保留原始条款，待核实来源见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本项目为独立集成，不代表相关厂商背书。
