#!/bin/bash
# ============================================================
#  量化模拟盘 — 每日定时任务 Shell 包装器
#  
#  由 macOS LaunchAgent 调用, 负责:
#    1. 激活 Python 虚拟环境
#    2. 检查交易日
#    3. 调用 daily_scheduler.py
#    4. 错误时发送通知 (macOS 原生通知)
#
#  使用: ./scripts/run_daily.sh <step> [strategy]
#    step = all-close | execute | status | close | dry-run
#    strategy = monthly | biweekly | both
# ============================================================

set -euo pipefail

# ---- 路径配置 ----
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_DIR/.venv"
PYTHON="$VENV_DIR/bin/python"
SCHEDULER="$SCRIPT_DIR/daily_scheduler.py"
LOG_DIR="$PROJECT_DIR/logs"

# ---- 参数 ----
STEP="${1:-status}"
STRATEGY="${2:-both}"

# ---- 创建日志目录 ----
mkdir -p "$LOG_DIR"

# ---- 日期信息 ----
TODAY=$(date +%Y-%m-%d)
NOW=$(date +%H:%M:%S)
LOG_FILE="$LOG_DIR/${TODAY}_${STEP}_${STRATEGY}_shell.log"

# ---- 日志函数 ----
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

# ---- macOS 通知 ----
notify() {
    local title="$1"
    local message="$2"
    osascript -e "display notification \"$message\" with title \"$title\" sound name \"Glass\"" 2>/dev/null || true
}

# ---- 检查依赖 ----
if [ ! -f "$PYTHON" ]; then
    log "ERROR: Python 虚拟环境不存在: $VENV_DIR"
    notify "量化系统 ❌" "虚拟环境不存在, 请检查 $VENV_DIR"
    exit 1
fi

if [ ! -f "$SCHEDULER" ]; then
    log "ERROR: 调度器脚本不存在: $SCHEDULER"
    notify "量化系统 ❌" "调度器不存在: $SCHEDULER"
    exit 1
fi

# ---- 主执行 ----
log "=========================================="
log "开始执行: $STEP"
log "策略模式: $STRATEGY"
log "项目目录: $PROJECT_DIR"
log "Python:   $PYTHON"
log "=========================================="

# 激活虚拟环境
export PATH="$VENV_DIR/bin:$PATH"
export VIRTUAL_ENV="$VENV_DIR"

# 执行
if "$PYTHON" "$SCHEDULER" --step "$STEP" --strategy "$STRATEGY" 2>&1 | tee -a "$LOG_FILE"; then
    log "✅ 执行成功: $STEP"
    
    # 成功通知 (只对关键步骤通知)
    if [ "$STEP" = "all-close" ]; then
        notify "量化系统 ✅" "收盘处理完成 ($TODAY, $STRATEGY)"
    elif [ "$STEP" = "execute" ]; then
        notify "量化系统 ✅" "开盘执行完成 ($TODAY, $STRATEGY)"
    fi
else
    EXIT_CODE=$?
    log "❌ 执行失败: $STEP (exit code: $EXIT_CODE)"
    notify "量化系统 ❌" "$STEP/$STRATEGY 执行失败 (exit: $EXIT_CODE) 请查看日志"
    exit $EXIT_CODE
fi

log "完成: $STEP"
