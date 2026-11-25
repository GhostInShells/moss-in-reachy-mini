# Integration guide

The MOSS body node for Reachy Mini. The repository root is the node itself; `.moss/` also carries a Ghost workspace that can bring the body up. The hardware code comes from `aivi/lynn-project` at `main` `1317b1f2`; the framework is the official MOSShell release `ghoshell-moss==0.1.0b3`, paired with the `dsh 0.2.0-rc.2` declared by upstream. Python dependencies and their hashes are pinned by `uv.lock`.

## Install

```bash
uv sync --locked --python 3.12 --extra hardware
uv run --locked --no-sync moss nodes install .
```

On real hardware, start the Reachy Mini daemon first; see [INSTALL.md](../INSTALL.md) for dependencies, TTS, and vision configuration. Without hardware, you can omit `--extra hardware` during install and prefix the start command with `REACHY_NODE_SIMULATION=1`. The body only exposes `status`; verifying the Matrix needs neither hardware nor cloud services.

## Run with your own `.moss`

```bash
uv run --locked --no-sync moss-ghost --voice none run deepseek
```

`deepseek` requires the DeepSeek harness `0.2.0-rc.2`: confirm with `dsh --version`. The official DeepSeek models read `DEEPSEEK_API_KEY` from the launch environment, or you can save credentials in DSH; no repeated entry is needed once configured. `AGENT_SYSTEM_*` is not automatically mapped to DSH model configuration, and `ANTHROPIC_*` is mainly for model entry points that do not use DSH. For a custom proxy, configure the matching provider, endpoint, and model in DSH. See [INSTALL.md](../INSTALL.md) for details.

The `default` mode's `bringup_nodes: [.]` starts the body, so there is no need to run the node separately. `--voice none` uses text interaction; speech on real hardware still goes through the body's `say`. To listen through the robot's onboard microphone, configure `SEED_API_KEY` for the official ASR and change the startup option to `--voice listen`; the default mode already wires the official HostListener's capture source to the PCM stream published by the body. Installation and real-hardware acceptance steps are in [INSTALL.md](../INSTALL.md).

## Connect to an external Ghost

1. Start the external Ghost first. Create a network profile with the same name under `.moss/networks/` on both sides by copying `local.json` or `lan.json` and editing it. Across machines, the host's `listen` must use its private IP, and the body-side `worker.connect` must point to that IP and port — do not use `127.0.0.1`. The `scope` in the network profile must match on both sides.
2. In the body repository, run `uv run --locked --no-sync moss --network <profile> --scope <data-domain> nodes run .`. The external Ghost's `--scope` must use the same data domain; both CLIs take global options before the subcommand.
3. On the Ghost side, inspect the actual cell addresses with `<matrix.mesh:events/>`, run `<matrix.mesh:accept target="node/bodies_reachy_mini/actual-UID"/>`, then use the `matrix.mesh.<alias>:status` actually listed in the channel tree. An external standalone process usually gets a normalized full address as its alias, unlike the short aliases used by `bringup`.

Use `moss nodes show .` for the repository-root node; `nodes list` does not guarantee listing the repository root itself. `NodePresence` is a body status kept for compatibility: it does not guarantee that remote commands are synchronized, and it cannot replace resolving the actual mesh alias on the host side. A successful `status` call is the source of truth.

An external Ghost should not automatically bring up the same body at the same time. On the same machine, you can instead reference this repository path directly in the external host's `bringup_nodes` and let the host manage the body — choose either that approach or the standalone-process approach above.

### Compatibility boundaries

- Node names, the `body` subtree, `audio/pcm/reachy_mini` v2, the `thinking` topic, and the `node_presence` parameter follow Lynn.
- If an external Ghost uses the official HostListener, it must register `reachy_node.audio.stream_capture.ReachyStreamCaptureProvider()` as the `AudioCaptureSource`; the network and scope of both Sessions must match. Connecting only to the body does not automatically cover the external host's local microphone.
- The music visual page uses built-in themes and does not depend on Lynn's theme declarers. TTS uses the framework's built-in provider and does not inherit Lynn keymgr's custom engines.
- Video indexing, choreography, and recording artifacts use the local filesystem by default. Across machines, you can configure a peer-reachable MJPEG URL and share the index directory; choreography and recording files need to be shared or transferred separately.
- New choreography uses the framework's session macros, and body paths follow the current mesh tree. Legacy `.ctml` files can only be replayed directly on a Lynn host that can read the file and provides `run_ctml`.

## Self-test

The dual-entry self-test uses a real Echo Ghost, real Zenoh, and offline test models; it does not verify DeepSeek or hardware.

```bash
uv run --locked --no-sync pytest -q tests/test_matrix_smoke.py
# With the hardware extra installed, run the full suite:
uv run --locked --no-sync pytest -q
```


---

# 中文集成指南

Reachy Mini 的 MOSS 躯体节点。仓库根目录就是 node；`.moss/` 另带一个可以拉起本体的 Ghost 工作区。硬件代码来自 `aivi/lynn-project` 的 `main` `1317b1f2`；框架使用官方 MOSShell 发布的 `ghoshell-moss==0.1.0b3`，与官方声明的 `dsh 0.2.0-rc.2` 配套，Python 依赖及哈希由 `uv.lock` 固定。

## 安装

```bash
uv sync --locked --python 3.12 --extra hardware
uv run --locked --no-sync moss nodes install .
```

真机需要先启动 Reachy Mini daemon；依赖、TTS 和视觉配置见 [INSTALL.md](../INSTALL.md)。没有硬件时，安装可以省略 `--extra hardware`，启动命令前加 `REACHY_NODE_SIMULATION=1`。身体只暴露 `status`；验证 Matrix 不需要硬件或云服务。

## 用自己的 `.moss` 启动

```bash
uv run --locked --no-sync moss-ghost --voice none run deepseek
```

`deepseek` 需要 DeepSeek harness `0.2.0-rc.2`：用 `dsh --version` 确认。DeepSeek 官方模型从启动环境读取 `DEEPSEEK_API_KEY`，也可在 DSH 中保存凭证；配置正确后不需重复填写。`AGENT_SYSTEM_*` 不会自动映射到 DSH 的模型配置，`ANTHROPIC_*` 主要供不使用 DSH 的模型入口使用。自定义代理需在 DSH 配置对应 provider、端点和模型。详细配置见 [INSTALL.md](../INSTALL.md)。

`default` mode 的 `bringup_nodes: [.]` 会启动身体，不需要单独再运行 node。`--voice none` 用文字交互；真机说话仍走身体的 `say`。要听机器人板载麦，配置官方 ASR 的 `SEED_API_KEY`，将启动选项改为 `--voice listen`；默认 mode 已把官方 HostListener 的采集源接到身体发布的 PCM 流。安装和真机验收步骤见 [INSTALL.md](../INSTALL.md)。

## 接到外部 Ghost

1. 先启动外部 Ghost。在两边的 `.moss/networks/` 建同名网络档，复制 `local.json` 或 `lan.json` 再改。跨机时 host 的 `listen` 用其私网 IP，身体侧 `worker.connect` 也指向该 IP 和端口，不要用 `127.0.0.1`。网络档里的 `scope` 两端一致。
2. 在身体仓启动 `uv run --locked --no-sync moss --network <档名> --scope <数据域> nodes run .`。外部 Ghost 的 `--scope` 也用同一数据域；两个 CLI 的全局选项都放在子命令前。
3. 在 Ghost 侧用 `<matrix.mesh:events/>` 查看实际 cell 地址，执行 `<matrix.mesh:accept target="node/bodies_reachy_mini/实际UID"/>`，再用通道树实际列出的 `matrix.mesh.<别名>:status`。外部独立进程的别名通常是归一化完整地址，和 `bringup` 的短别名不同。

仓根 node 用 `moss nodes show .` 查看，`nodes list` 不保证列出仓根本身。`NodePresence` 是兼容用的本体状态，不保证远程命令已同步，也不能替代 host 侧解析实际 mesh 别名。以 `status` 调用成功为准。

外部 Ghost 不应同时自动拉起同一具身体。同机也可让外部 host 在 `bringup_nodes` 直接引用本仓路径，由 host 管理本体，和上述独立进程方式二选一。

### 兼容边界

- 节点名、`body` 子树、`audio/pcm/reachy_mini` v2、`thinking` topic、`node_presence` 参数沿用 Lynn。
- 外部 Ghost 若使用官方 HostListener，需要注册 `reachy_node.audio.stream_capture.ReachyStreamCaptureProvider()` 为 `AudioCaptureSource`；两端 Session 的网络和 scope 一致。只连接身体不会自动覆盖外部 Host 的本机麦克风。
- 音乐律动屏使用内置主题，不依赖 Lynn 的主题声明者。TTS 使用框架内置 provider，不继承 Lynn keymgr 的自定义引擎。
- 视频索引和编舞、录像产物默认走本地文件系统。跨机可配置对端可访问的 MJPEG URL 并共用索引目录；编舞及录像文件需要另行共享或传输。
- 新编舞使用框架的会话宏，身体路径以当前 mesh 树为准。旧 `.ctml` 文件仅能在可读取该文件且提供 `run_ctml` 的 Lynn host 直接回放。

## 自测

双入口自测使用实际 Echo Ghost、真实 Zenoh 和离线测试模型，不验证 DeepSeek 或硬件。

```bash
uv run --locked --no-sync pytest -q tests/test_matrix_smoke.py
# 已安装 hardware extra 后，运行全部测试：
uv run --locked --no-sync pytest -q
```
