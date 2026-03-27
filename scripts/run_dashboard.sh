#!/bin/bash
# ============================================================
#  Dashboard 本地静态服务包装器
#
#  由 macOS LaunchAgent 调用, 提供 paper_trading dashboard 静态页面.
#  默认监听 127.0.0.1:8889, 供本机浏览器或 Cloudflare Tunnel 反代.
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
PAPER_ROOT="$PROJECT_DIR/research_lab/paper_trading"
PYTHON="/usr/bin/python3"
PORT="${1:-8889}"
HOST="${2:-127.0.0.1}"

if [ ! -d "$PAPER_ROOT/dashboard" ]; then
    echo "[dashboard] paper_trading dashboard 目录不存在: $PAPER_ROOT/dashboard" >&2
    exit 1
fi

if [ ! -f "$PAPER_ROOT/dashboard/dashboard.html" ]; then
    echo "[dashboard] dashboard.html 不存在: $PAPER_ROOT/dashboard/dashboard.html" >&2
    exit 1
fi

cd "$PAPER_ROOT"
exec "$PYTHON" -m http.server "$PORT" --bind "$HOST" --directory "$PAPER_ROOT"
