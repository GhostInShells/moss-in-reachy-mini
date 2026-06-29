#!/usr/bin/env bash
# 一键启动 —— RDK X5 等开发板。
# 先在后台拉起 reachy-mini-daemon(无头),等 :8000 就绪后启动 MOSS ghost。
# daemon 不带 --no-media:那样它会上报 no_media=True,逼 SDK 选 NO_MEDIA,把 media.audio
# 干没了,AudioMixer 起不来。改为启动前手动 touch /tmp/reachymini_camera_socket,让 SDK 的
# auto 媒体探测选 LOCAL —— 其音频后端(GStreamerAudio)直开 ALSA、不碰 webrtc rust 插件,
# 正是 AudioMixer 需要的 media.audio(详见下方 touch 处注释)。相机/视觉走 MOSS 自身链路。
# 视觉模型默认关闭(MOSS_VISION_MODELS_ENABLED=0),仅验证音频对话 + 机器人控制链路。
#
#   deploy/rdkx5/start.sh                # ghost=lynn(带记忆), mode=default
#   GHOST=echo deploy/rdkx5/start.sh     # 无记忆
#   MOSS_VISION_MODELS_ENABLED=1 deploy/rdkx5/start.sh   # 临时开启视觉模型(板上需已装 vision_bpu + 系统自带 hobot_dnn)
#
# 可调环境变量:
#   GHOST=lynn          要启动的 ghost 名(lynn 带本地记忆 / echo 无记忆)
#   MODE=default        MOSS 运行模式(default 带 reachy mini 身体)
#   DAEMON_ARGS=...     追加给 reachy-mini-daemon 的参数(默认 --headless)
#   DAEMON_PORT=8000    daemon 端口

# 防止被 source 运行:下面的 set -e / daemon 启动失败会把登录 shell 一起退出(SSH 掉线)。
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
  echo "[start] 请直接运行 ./deploy/rdkx5/start.sh,不要用 source" >&2
  return 1 2>/dev/null || exit 1
fi

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GHOST="${GHOST:-lynn}"
MODE="${MODE:-default}"
DAEMON_PORT="${DAEMON_PORT:-8000}"
DAEMON_ARGS="${DAEMON_ARGS:---headless}"
export MOSS_VISION_MODELS_ENABLED="${MOSS_VISION_MODELS_ENABLED:-0}"

DAEMON_BIN=".venv/bin/reachy-mini-daemon"
GHOST_BIN=".venv/bin/moss-run-ghost"
DAEMON_LOG="$ROOT/deploy/rdkx5/daemon.log"

log() { printf '\033[1;32m[start]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[start]\033[0m %s\n' "$*" >&2; }

if [[ ! -x "$DAEMON_BIN" || ! -x "$GHOST_BIN" ]]; then
  err "未找到 .venv,请先运行 deploy/rdkx5/deploy.sh"
  exit 1
fi

DAEMON_PID=""
cleanup() {
  if [[ -n "$DAEMON_PID" ]] && kill -0 "$DAEMON_PID" 2>/dev/null; then
    log "停止 daemon (pid $DAEMON_PID) ..."
    kill "$DAEMON_PID" 2>/dev/null || true
    wait "$DAEMON_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# -- 端口已被占用?认为 daemon 已在运行,复用之 --
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$DAEMON_PORT") 2>/dev/null; }

if port_open; then
  log "检测到 :$DAEMON_PORT 已就绪,复用已运行的 daemon。"
else
  log "启动 reachy-mini-daemon ($DAEMON_ARGS),日志 -> $DAEMON_LOG"
  # shellcheck disable=SC2086
  "$DAEMON_BIN" $DAEMON_ARGS >"$DAEMON_LOG" 2>&1 &
  DAEMON_PID=$!

  log "等待 :$DAEMON_PORT 就绪(最多 60s)..."
  for _ in $(seq 1 60); do
    if ! kill -0 "$DAEMON_PID" 2>/dev/null; then
      err "daemon 提前退出,详见 $DAEMON_LOG"
      exit 1
    fi
    if port_open; then break; fi
    sleep 1
  done
  if ! port_open; then
    err "daemon 60s 内未就绪,详见 $DAEMON_LOG"
    exit 1
  fi
  log "daemon 就绪 (pid $DAEMON_PID)。"
fi

# -- 触发 SDK 选 LOCAL 媒体后端 --
# ReachyMini() 默认 media_backend="default",auto 探测时若 is_local_camera_available()
# (即 /tmp/reachymini_camera_socket 存在)为真则选 LOCAL,否则误判成 WEBRTC。
# 板上没装 GStreamer webrtc rust 插件,WEBRTC 会 Connection refused;而 LOCAL 的音频后端
# (GStreamerAudio)直开 ALSA、不碰 webrtc,正是 AudioMixer 需要的 media.audio。
# 这个 socket 本是相机 IPC 端点,但板上 daemon media server 在 webrtcsink 那步就崩、
# 永远造不出它,SDK 侧 unixfdsrc 也因缺插件 fail-fast 被 catch —— 没人真把它当相机用,
# 故手动建空文件只影响 auto 的媒体选择分支,安全。
: > /tmp/reachymini_camera_socket

# -- 启动 ghost(前台,Ctrl-C 退出时由 trap 收尾 daemon)--
log "启动 ghost: $GHOST_BIN $GHOST --mode $MODE  (MOSS_VISION_MODELS_ENABLED=$MOSS_VISION_MODELS_ENABLED)"
"$GHOST_BIN" "$GHOST" --mode "$MODE"
