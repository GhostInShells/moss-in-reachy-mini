# Moss in Reachy Mini

AI-powered Reachy Mini robot body controller built on the [MOSShell](https://github.com/GhostInShells/MOSShell) framework.

## Features

- **Head & Body Control** — 6-DOF head movement, antenna control, body yaw, with idle modes (hold / breathing / face tracking)
- **Face Recognition** — Real-time face detection, recognition, and enrollment via InsightFace
- **Sound & Music** — Local audio playback and Bilibili music streaming with caching
- **Video Recording** — Background recording with synchronized camera + mic + robot output audio
- **Vision Pipeline** — Camera frame processing with face position annotations
- **Multi-State Runtime** — Waken / Boring / Asleep / Enrolling state machine managed by MOSS
- **Live Streaming** — Douyin live platform integration (optional)

## Requirements

- Python >= 3.10
- [Reachy Mini](https://github.com/pollen-robotics/reachy-mini) hardware or simulator
- [uv](https://github.com/astral-sh/uv) package manager

## Quick Start

```bash
# Setup virtual environment
uv venv
source .venv/bin/activate
uv sync --all-extras

# Configure credentials (recommended: environment variables)
export ANTHROPIC_MODEL=<your-model>
export ANTHROPIC_BASE_URL=<your-api-base-url>
export ANTHROPIC_API_KEY=<your-api-key>
export VOLCENGINE_STREAM_TTS_APP=<your-tts-app>
export VOLCENGINE_STREAM_TTS_ACCESS_TOKEN=<your-tts-token>

# Launch with local memory
moss-run-ghost lynn

# Launch without local memory
moss-run-ghost echo
```

Alternatively, copy `.moss_ws/.env.example` to `.moss_ws/.env` and fill in the parameters.

## Usage

```
moss-run-ghost [ghost_name] --mode [default|experiment] --scope [default|any..]
```

| Argument | Description |
| --- | --- |
| `ghost_name` | `lynn` — with local memory (stored in `.moss_ws/runtime/conversations/default/`); `echo` — without local memory |
| `--mode default` | Start ghost with the Reachy Mini body app |
| `--mode experiment` | Start ghost without any apps |

## Development

All non-trivial development MUST be managed under the MOSS features workflow. The workflow is driven entirely through natural language with Claude Code (CC) — you don't run CLI commands yourself.

### The One-Sentence Rule

Start any development session with a single sentence to give CC full context:

```
加载 <feature-name> feature 的开发上下文
```

CC will read the feature file and understand the motivation, past decisions, and current state. From that point, describe your task and CC works within the existing context.

### One Feature, Multiple Tasks

A feature can contain multiple tasks. CC handles the relationship between features and tasks — just tell it which feature the work belongs to:

```
基于 <feature-name> feature，帮我做 <任务描述>
```

### One Task Per Session

Keep each CC session focused on a single task. This keeps context manageable and feedback loops short. When a task is done, start a new session for the next one.

### Parallel Sessions

Open multiple CC windows to work on independent tasks concurrently. Each window loads the same feature context and operates independently.

### Before Committing

Always let CC update the feature file before committing code:

```
更新 <feature-name> feature，然后提交代码
```

CC records decisions, rejected alternatives, and migration notes, then commits code together with the updated feature file.

### Push Is Manual

CC will NOT push code. Push manually when ready.

## Start Voice App

Test the voice input channel:

```bash
moss apps test input/voice
```
