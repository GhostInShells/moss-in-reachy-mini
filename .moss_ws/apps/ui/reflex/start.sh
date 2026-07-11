#!/bin/bash
# 借鉴 minecraft_bot 的 finally 清理模式：SIGTERM/SIGINT 时显式杀掉整个 reflex
# 进程树（包括 multiprocessing 子进程），确保不留孤儿进程。

kill_descendants() {
    local ppid=$1 sig=${2:-TERM}
    for cpid in $(pgrep -P "$ppid" 2>/dev/null); do
        kill_descendants "$cpid" "$sig"
    done
    kill -"$sig" "$ppid" 2>/dev/null || true
}

cleanup() {
    echo "[reflex] Shutting down all child processes..."
    if [ -n "$REFLEX_PID" ]; then
        kill_descendants "$REFLEX_PID" "TERM"
        sleep 2
        kill_descendants "$REFLEX_PID" "KILL"
    fi
    exit 0
}
trap cleanup TERM INT

# 清洗从 Max（外层 venv）继承的污染环境：外层 venv 的 gstreamer .pth 会在解释器
# 启动时把指向外层的 GST_*/GI_*/动态库路径写进 os.environ，Max 拉起 app 时全量
# 透传。reflex 有独立 venv 且不用 GStreamer，这些残留只会造成串环境。
clean_env() {
    local script_dir project_venv
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    project_venv="$(cd "$script_dir/../../../.." && pwd)/.venv"

    # 先锁定 uv 的绝对路径，防止 PATH 过滤后找不到 uv
    UV_BIN="$(command -v uv)"

    unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT PYTHONPATH
    unset GST_PLUGIN_PATH_1_0 GST_PLUGIN_SYSTEM_PATH_1_0 GST_REGISTRY_1_0 \
          GST_PLUGIN_SCANNER_1_0 GST_PYTHONPATH_1_0 PYGI_DLL_DIRS
    unset GI_TYPELIB_PATH DYLD_LIBRARY_PATH LD_LIBRARY_PATH

    # PATH / XDG_* 中剔除指向外层 venv 的段
    local var value part kept
    local -a parts
    for var in PATH XDG_DATA_DIRS XDG_CONFIG_DIRS; do
        value="${!var}"
        [ -z "$value" ] && continue
        kept=""
        IFS=':' read -ra parts <<< "$value"
        for part in "${parts[@]}"; do
            case "$part" in
                "$project_venv"|"$project_venv"/*) ;;
                *) kept="${kept:+$kept:}$part" ;;
            esac
        done
        export "$var"="$kept"
    done
}
clean_env

"$UV_BIN" run reflex run &
REFLEX_PID=$!
wait $REFLEX_PID
