#!/usr/bin/env bash
# 一键部署 —— RDK X5 等开发板(不安装视觉模型 insightface/onnxruntime/mediapipe)。
#
#   deploy/rdkx5/deploy.sh           # 安装依赖 + 准备 .env
#   deploy/rdkx5/deploy.sh --pull    # 先 git pull --ff-only 再安装
#
# 完成后用 deploy/rdkx5/start.sh 启动。

# 防止被 source 运行:下面的 set -e 在 sourced 脚本里会把登录 shell 一起退出(SSH 掉线)。
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
  echo "[deploy] 请直接运行 ./deploy/rdkx5/deploy.sh,不要用 source" >&2
  return 1 2>/dev/null || exit 1
fi

set -euo pipefail

# 仓库根目录 = 本脚本所在目录的上两级(deploy/rdkx5/ -> repo root)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

log() { printf '\033[1;32m[deploy]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[deploy]\033[0m %s\n' "$*" >&2; }

# -- apt 走国内 ubuntu-ports 镜像(默认 tuna)。
#    用临时 sources 文件 + -o Dir::Etc::SourceList 覆盖,只对本次命令生效,
#    不改动系统 /etc/apt。可用 APT_MIRROR=... 覆盖默认镜像。
APT_MIRROR="${APT_MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports}"
_apt() {
  local codename tmp
  codename="$(. /etc/os-release 2>/dev/null && echo "${VERSION_CODENAME:-jammy}")"
  tmp="$(mktemp)"
  cat > "$tmp" <<EOF
deb $APT_MIRROR $codename main restricted universe multiverse
deb $APT_MIRROR $codename-updates main restricted universe multiverse
deb $APT_MIRROR $codename-security main restricted universe multiverse
EOF
  sudo apt-get -o Dir::Etc::SourceList="$tmp" -o Dir::Etc::SourceParts=/dev/null "$@"
  rm -f "$tmp"
}

# -- 可选:拉取最新代码 --
if [[ "${1:-}" == "--pull" ]]; then
  log "git pull --ff-only ..."
  git pull --ff-only
fi

# -- 检查 uv --
if ! command -v uv >/dev/null 2>&1; then
  err "未找到 uv。请先安装:curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

# -- 系统依赖:GStreamer + introspection(reachy-mini daemon 的 media server 需要;
#    pygobject 编译也需要 libgirepository1.0-dev / libcairo2-dev)。
#    包列表来自官方 SDK 文档 GStreamer Installation 的 Step 1。
#    注意:WebRTC 实时音视频流插件(Step 2/3,Rust 编译 gst-plugins-rs)未包含,
#    只做本地验证可暂不需要;Ubuntu 22.04 若需 WebRTC 还要 PPA 升级 GStreamer>=1.22。
ensure_system_deps() {
  command -v apt-get >/dev/null 2>&1 || return 0
  if pkg-config --exists gstreamer-app-1.0 2>/dev/null \
     && pkg-config --exists gobject-introspection-1.0 2>/dev/null; then
    log "GStreamer 系统依赖已就绪。"
    return 0
  fi
  log "安装 GStreamer 与 introspection 依赖(官方 SDK Step 1,需 sudo;apt 走 $APT_MIRROR)..."
  _apt update
  _apt install -y \
    libgstreamer-plugins-bad1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libgstreamer1.0-dev \
    libglib2.0-dev \
    libssl-dev \
    libgirepository1.0-dev \
    libcairo2-dev \
    libportaudio2 \
    libnice10 \
    gstreamer1.0-plugins-good \
    gstreamer1.0-alsa \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-nice \
    python3-gi \
    python3-gi-cairo
}
ensure_system_deps

# -- 安装依赖(仅 reachy_mini extra,不含视觉模型重依赖)--
log "uv sync --extra reachy_mini ..."
uv sync --extra reachy_mini

# -- 准备 .env --
ENV_FILE=".moss_ws/.env"
ENV_EXAMPLE=".moss_ws/.env.example"
if [[ ! -f "$ENV_FILE" && -f "$ENV_EXAMPLE" ]]; then
  cp "$ENV_EXAMPLE" "$ENV_FILE"
  log "已从 .env.example 生成 $ENV_FILE —— 请填写 API key 后再启动。"
else
  log "$ENV_FILE 已存在,跳过。"
fi

log "部署完成。"
echo
echo "下一步:"
echo "  1) 编辑 $ENV_FILE,填入 ANTHROPIC_* 与 VOLCENGINE_* 凭证"
echo "  2) 运行 deploy/rdkx5/start.sh 启动(视觉模型默认关闭)"
