#!/bin/bash
# ============================================================
#  安装/卸载 macOS LaunchAgent 定时任务
#
#  用法:
#    ./scripts/install_scheduler.sh install    # 安装
#    ./scripts/install_scheduler.sh uninstall  # 卸载
#    ./scripts/install_scheduler.sh status     # 查看状态
#    ./scripts/install_scheduler.sh test       # 立即触发测试
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RUN_DAILY="$SCRIPT_DIR/run_daily.sh"
RUN_DASHBOARD="$SCRIPT_DIR/run_dashboard.sh"
LA_DIR="$HOME/Library/LaunchAgents"
LOG_DIR="$PROJECT_DIR/logs"
GUI_DOMAIN="gui/$(id -u)"

CLOSE_PLIST="$LA_DIR/com.vnpy.quant.close.plist"
EXECUTE_PLIST="$LA_DIR/com.vnpy.quant.execute.plist"
DASHBOARD_PLIST="$LA_DIR/com.vnpy.quant.dashboard.plist"

ACTION="${1:-status}"

# ---- 生成 plist ----
generate_close_plist() {
    cat > "$CLOSE_PLIST" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.vnpy.quant.close</string>

    <key>ProgramArguments</key>
    <array>
        <string>${RUN_DAILY}</string>
        <string>all-close</string>
        <string>both</string>
    </array>

    <!-- 每天 17:00 触发 (收盘后) -->
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>17</integer>
        <key>Minute</key>
        <integer>0</integer>
    </dict>

    <key>StandardOutPath</key>
    <string>${LOG_DIR}/launchd_close_stdout.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/launchd_close_stderr.log</string>

    <key>WorkingDirectory</key>
    <string>${PROJECT_DIR}</string>

    <!-- 环境变量 -->
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
        <key>HOME</key>
        <string>${HOME}</string>
        <key>LANG</key>
        <string>en_US.UTF-8</string>
    </dict>

    <key>KeepAlive</key>
    <false/>
</dict>
</plist>
EOF
    echo "  ✅ 已生成: $CLOSE_PLIST"
}

generate_execute_plist() {
    cat > "$EXECUTE_PLIST" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.vnpy.quant.execute</string>

    <key>ProgramArguments</key>
    <array>
        <string>${RUN_DAILY}</string>
        <string>execute</string>
        <string>both</string>
    </array>

    <!-- 每天 09:20 触发 (开盘后 20 分钟) -->
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>9</integer>
        <key>Minute</key>
        <integer>20</integer>
    </dict>

    <key>StandardOutPath</key>
    <string>${LOG_DIR}/launchd_execute_stdout.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/launchd_execute_stderr.log</string>

    <key>WorkingDirectory</key>
    <string>${PROJECT_DIR}</string>

    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
        <key>HOME</key>
        <string>${HOME}</string>
        <key>LANG</key>
        <string>en_US.UTF-8</string>
    </dict>

    <key>KeepAlive</key>
    <false/>
</dict>
</plist>
EOF
    echo "  ✅ 已生成: $EXECUTE_PLIST"
}

generate_dashboard_plist() {
    cat > "$DASHBOARD_PLIST" << EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.vnpy.quant.dashboard</string>

    <key>ProgramArguments</key>
    <array>
        <string>${RUN_DASHBOARD}</string>
        <string>8889</string>
        <string>127.0.0.1</string>
    </array>

    <key>RunAtLoad</key>
    <true/>

    <key>KeepAlive</key>
    <true/>

    <key>StandardOutPath</key>
    <string>${LOG_DIR}/launchd_dashboard_stdout.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/launchd_dashboard_stderr.log</string>

    <key>WorkingDirectory</key>
    <string>${PROJECT_DIR}</string>

    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
        <key>HOME</key>
        <string>${HOME}</string>
        <key>LANG</key>
        <string>en_US.UTF-8</string>
    </dict>
</dict>
</plist>
EOF
    echo "  ✅ 已生成: $DASHBOARD_PLIST"
}

# ---- 安装 ----
do_install() {
    echo ""
    echo "================================================"
    echo "  安装量化定时任务 (macOS LaunchAgent)"
    echo "================================================"
    echo ""

    # 确保依赖
    chmod +x "$RUN_DAILY" "$RUN_DASHBOARD"
    mkdir -p "$LA_DIR" "$LOG_DIR"

    # 卸载旧的 (如果存在)
    launchctl bootout "$GUI_DOMAIN/com.vnpy.quant.close" 2>/dev/null || true
    launchctl bootout "$GUI_DOMAIN/com.vnpy.quant.execute" 2>/dev/null || true
    launchctl bootout "$GUI_DOMAIN/com.vnpy.quant.dashboard" 2>/dev/null || true

    # 生成 plist
    generate_close_plist
    generate_execute_plist
    generate_dashboard_plist

    # 加载 (使用现代 API)
    launchctl bootstrap "$GUI_DOMAIN" "$CLOSE_PLIST"
    echo "  ✅ 已加载: com.vnpy.quant.close (每天 17:00)"

    launchctl bootstrap "$GUI_DOMAIN" "$EXECUTE_PLIST"
    echo "  ✅ 已加载: com.vnpy.quant.execute (每天 09:20)"

    launchctl bootstrap "$GUI_DOMAIN" "$DASHBOARD_PLIST"
    echo "  ✅ 已加载: com.vnpy.quant.dashboard (常驻 127.0.0.1:8889)"

    echo ""
    echo "  📋 定时任务已安装完成!"
    echo ""
    echo "  ⏰ 收盘 all-close:  17:00 (monthly + biweekly)"
    echo "  ⏰ 开盘 execute:    09:20 (monthly + biweekly)"
    echo "  🌐 Dashboard:       常驻 http://127.0.0.1:8889/dashboard/dashboard.html"
    echo "                     Cloudflare Tunnel 可继续反代 127.0.0.1:8889"
    echo ""
    echo "  📁 日志目录: $LOG_DIR"
    echo "  🔧 手动触发: ./scripts/run_daily.sh all-close both"
    echo "  🔍 查看状态: ./scripts/install_scheduler.sh status"
    echo ""
}

# ---- 卸载 ----
do_uninstall() {
    echo ""
    echo "  卸载量化定时任务..."
    echo ""

    if [ -f "$CLOSE_PLIST" ]; then
        launchctl bootout "$GUI_DOMAIN/com.vnpy.quant.close" 2>/dev/null || true
        rm -f "$CLOSE_PLIST"
        echo "  ✅ 已卸载: com.vnpy.quant.close"
    else
        echo "  ⏭️  com.vnpy.quant.close 未安装"
    fi

    if [ -f "$EXECUTE_PLIST" ]; then
        launchctl bootout "$GUI_DOMAIN/com.vnpy.quant.execute" 2>/dev/null || true
        rm -f "$EXECUTE_PLIST"
        echo "  ✅ 已卸载: com.vnpy.quant.execute"
    else
        echo "  ⏭️  com.vnpy.quant.execute 未安装"
    fi

    if [ -f "$DASHBOARD_PLIST" ]; then
        launchctl bootout "$GUI_DOMAIN/com.vnpy.quant.dashboard" 2>/dev/null || true
        rm -f "$DASHBOARD_PLIST"
        echo "  ✅ 已卸载: com.vnpy.quant.dashboard"
    else
        echo "  ⏭️  com.vnpy.quant.dashboard 未安装"
    fi

    echo ""
    echo "  定时任务已全部卸载."
    echo ""
}

# ---- 状态 ----
do_status() {
    echo ""
    echo "  量化定时任务状态:"
    echo "  ─────────────────────────"

    for label in "com.vnpy.quant.close" "com.vnpy.quant.execute" "com.vnpy.quant.dashboard"; do
        if launchctl print "$GUI_DOMAIN/$label" >/dev/null 2>&1; then
            echo "  ✅ $label  — 已加载"
        else
            echo "  ❌ $label  — 未加载"
        fi
    done

    echo ""

    # 检查日志
    echo "  最近日志文件:"
    if ls "$LOG_DIR"/*.log 1>/dev/null 2>&1; then
        ls -lt "$LOG_DIR"/*.log | head -5 | awk '{print "    " $0}'
    else
        echo "    (无日志)"
    fi
    echo ""
}

# ---- 测试 ----
do_test() {
    echo ""
    echo "  手动触发测试 (status 步骤)..."
    echo ""
    bash "$RUN_DAILY" status both
}

# ---- 主逻辑 ----
case "$ACTION" in
    install)
        do_install
        ;;
    uninstall)
        do_uninstall
        ;;
    status)
        do_status
        ;;
    test)
        do_test
        ;;
    *)
        echo "用法: $0 {install|uninstall|status|test}"
        exit 1
        ;;
esac
