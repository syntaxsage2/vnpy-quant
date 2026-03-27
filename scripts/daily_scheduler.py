"""
量化模拟盘 — 每日定时任务调度器
================================
将三个独立步骤编排到一个统一的入口中:

  Step 1  [17:00]  tushare_daily_updater   — 收盘后拉取当日行情数据
  Step 2  [17:15]  paper_trade_runner      — close 阶段 (mark-to-market → reconcile → prepare)
  Step 3  [09:20]  paper_trade_runner      — execute 阶段 (按昨天 close prepare 的计划执行)

使用方式:
  python scripts/daily_scheduler.py --step update      # Step 1
  python scripts/daily_scheduler.py --step close       # Step 2
  python scripts/daily_scheduler.py --step execute     # Step 3
  python scripts/daily_scheduler.py --step all-close   # 收盘后一键: Step 1 + Step 2
  python scripts/daily_scheduler.py --step status      # 查看当前状态
  python scripts/daily_scheduler.py --step dry-run     # 空跑, 不执行只打印计划

配合 macOS LaunchAgent 实现全自动:
  ~/Library/LaunchAgents/com.vnpy.quant.close.plist    → 17:00 触发 all-close
  ~/Library/LaunchAgents/com.vnpy.quant.execute.plist  → 09:20 触发 execute
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Any

# ==================== 路径 ====================
ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.paper_trade_config import DEFAULT_STRATEGY, resolve_strategy_config, strategy_choices

# ==================== 配置 ====================
STOCK_PATH = ROOT_DIR / "data" / "stock_daily.parquet"
TUSHARE_TOKEN = "009c49c7abe2f2bd16c823d4d8407f7e7fcbbc1883bf50eaae90ae5f"
DATA_DIR = ROOT_DIR / "data"
INITIAL_CAPITAL = 1_000_000
TOP_N = 30
CASH_RATIO = 0.98
MIN_VOLUME = 100
BUY_COMMISSION_RATE = 0.0015
SELL_COMMISSION_RATE = 0.0015

# ==================== A 股交易日历 (Tushare) ====================
_trade_cal_cache: set[date] | None = None


def _load_trade_calendar(year: int | None = None) -> set[date]:
    """
    从 Tushare trade_cal 接口获取交易日历, 缓存到本地 CSV.
    返回指定年份所有交易日的 set[date].
    """
    global _trade_cal_cache
    if _trade_cal_cache is not None:
        return _trade_cal_cache

    year = year or date.today().year
    cache_path = DATA_DIR / f"trade_cal_{year}.csv"

    # 优先读本地缓存
    if cache_path.exists():
        try:
            import csv
            trading_days = set()
            with open(cache_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row["is_open"] == "1":
                        d_str = row["cal_date"]
                        trading_days.add(date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8])))
            _trade_cal_cache = trading_days
            return trading_days
        except Exception:
            pass  # 缓存损坏, 重新拉取

    # 从 Tushare 拉取
    try:
        import tushare as ts
        pro = ts.pro_api(TUSHARE_TOKEN)
        df = pro.trade_cal(
            exchange="SSE",
            start_date=f"{year}0101",
            end_date=f"{year}1231",
        )
        # 保存缓存
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        print(f"  [TRADE_CAL] 已缓存 {year} 年交易日历 → {cache_path}")

        trading_days = set()
        for _, row in df.iterrows():
            if row["is_open"] == 1:
                d_str = str(row["cal_date"])
                trading_days.add(date(int(d_str[:4]), int(d_str[4:6]), int(d_str[6:8])))
        _trade_cal_cache = trading_days
        return trading_days
    except Exception as e:
        print(f"  [TRADE_CAL] ⚠️  Tushare 拉取失败: {e}, 回退到周末判断")
        return set()  # 空集, 让 is_trading_day 回退到周末判断


def is_trading_day(d: date | None = None) -> bool:
    """判断指定日期是否为交易日 (基于 Tushare SSE 交易日历)"""
    d = d or date.today()
    cal = _load_trade_calendar(d.year)
    if cal:
        return d in cal
    # 回退: 无日历数据时仅判断周末
    return d.weekday() < 5


def get_today_trade_date() -> str:
    """返回今天的交易日期字符串 YYYY-MM-DD"""
    return date.today().isoformat()


def get_today_tushare_date() -> str:
    """返回今天的日期字符串 YYYYMMDD (Tushare 格式)"""
    return date.today().strftime("%Y%m%d")


def _strategy_keys(strategy: str) -> list[str]:
    """Expand strategy selector into concrete strategy keys."""
    return list(strategy_choices()) if strategy == "both" else [strategy]


def _strategy_runtime(strategy: str) -> dict[str, Any]:
    """Resolve runtime paths and metadata for one strategy."""
    config = resolve_strategy_config(strategy)
    paper_root = Path(config["paper_root"])
    return {
        "strategy": strategy,
        "label": str(config["label"]),
        "signal_name": str(config["signal_name"]),
        "paper_root": paper_root,
        "state_path": paper_root / "state" / "latest_state.json",
        "rebalance_csv": Path(config["rebalance_csv"]),
    }


# ==================== 日志 ====================
class DualLogger:
    """同时输出到 stdout 和日志文件"""

    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        self.log_file = open(log_path, "a", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


def setup_logging(step_name: str) -> Path:
    """设置日志, 返回日志文件路径"""
    today = date.today().isoformat()
    log_path = LOG_DIR / f"{today}_{step_name}.log"
    sys.stdout = DualLogger(log_path)
    sys.stderr = DualLogger(log_path)
    return log_path


# ==================== Step 1: 数据更新 ====================
def step_update(trade_date: str | None = None) -> dict[str, Any]:
    """
    调用 tushare_daily_updater 更新当日行情数据.
    默认拉取今天的数据.
    """
    from scripts.tushare_daily_updater import main as updater_main

    td = trade_date or get_today_tushare_date()
    print(f"\n{'='*60}")
    print(f"  [SCHEDULER] Step 1: 数据更新  date={td}")
    print(f"  [SCHEDULER] 时间: {datetime.now().isoformat(timespec='seconds')}")
    print(f"{'='*60}\n")

    # 修改 sys.argv 来传递参数
    original_argv = sys.argv
    sys.argv = ["tushare_daily_updater", "--date", td]
    try:
        updater_main()
        result = {"step": "update", "status": "success", "trade_date": td}
    except Exception as e:
        result = {"step": "update", "status": "error", "error": str(e),
                  "traceback": traceback.format_exc()}
        print(f"\n  [ERROR] 数据更新失败: {e}")
    finally:
        sys.argv = original_argv

    return result


# ==================== Step 2: 收盘处理 ====================
def step_close(trade_date: str | None = None, strategy: str = DEFAULT_STRATEGY) -> dict[str, Any]:
    """
    调用 paper_trade_runner --phase close 执行:
      - mark-to-market (用收盘价更新持仓市值)
      - reconcile (对账)
      - prepare (如有新的再平衡信号, 准备明日执行计划)
    """
    from scripts.paper_trade_runner import run_paper_trade_runner
    from scripts.paper_trade_execute import STOCK_PATH

    td = trade_date or get_today_trade_date()
    print(f"\n{'='*60}")
    print(f"  [SCHEDULER] Step 2: 收盘处理  date={td}")
    print(f"  [SCHEDULER] 时间: {datetime.now().isoformat(timespec='seconds')}")
    print(f"{'='*60}\n")

    results: dict[str, Any] = {}
    for strategy_key in _strategy_keys(strategy):
        runtime = _strategy_runtime(strategy_key)
        print(f"\n  [SCHEDULER] 策略: {runtime['label']}  signal={runtime['signal_name']}")
        try:
            result = run_paper_trade_runner(
                paper_root=runtime["paper_root"],
                state_path=runtime["state_path"],
                signal_name=runtime["signal_name"],
                stock_path=STOCK_PATH,
                rebalance_csv=runtime["rebalance_csv"],
                phase="close",
                now_value="",
                trade_date=td,
                disable_prepare=False,
                initial_capital=INITIAL_CAPITAL,
                top_n=TOP_N,
                cash_ratio=CASH_RATIO,
                min_volume=MIN_VOLUME,
                buy_commission_rate=BUY_COMMISSION_RATE,
                sell_commission_rate=SELL_COMMISSION_RATE,
            )
            print(f"\n[runner:{strategy_key}] phase: {result['phase']}  trade_date: {result['trade_date']}")
            for action in result["actions"]:
                status_emoji = "✅" if action["status"] == "executed" else "⏭️"
                print(
                    f"  {status_emoji} {action['action']}: {action['status']}"
                    + (f" ({action['reason']})" if action.get("reason") else "")
                )
            results[strategy_key] = {"status": "success", "runner_result": result}
        except Exception as e:
            results[strategy_key] = {
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            print(f"\n  [ERROR] 收盘处理失败 [{strategy_key}]: {e}")
            traceback.print_exc()

    overall = "success" if all(item["status"] == "success" for item in results.values()) else "partial"
    return {"step": "close", "status": overall, "results": results}


# ==================== Step 3: 开盘执行 ====================
def step_execute(trade_date: str | None = None, strategy: str = DEFAULT_STRATEGY) -> dict[str, Any]:
    """
    调用 paper_trade_runner --phase execute 执行:
      - 如果有 pending_plan 且 execution_date == 今天, 则执行交易
    """
    from scripts.paper_trade_runner import run_paper_trade_runner
    from scripts.paper_trade_execute import STOCK_PATH

    td = trade_date or get_today_trade_date()
    print(f"\n{'='*60}")
    print(f"  [SCHEDULER] Step 3: 开盘执行  date={td}")
    print(f"  [SCHEDULER] 时间: {datetime.now().isoformat(timespec='seconds')}")
    print(f"{'='*60}\n")

    results: dict[str, Any] = {}
    for strategy_key in _strategy_keys(strategy):
        runtime = _strategy_runtime(strategy_key)
        print(f"\n  [SCHEDULER] 策略: {runtime['label']}  signal={runtime['signal_name']}")
        try:
            result = run_paper_trade_runner(
                paper_root=runtime["paper_root"],
                state_path=runtime["state_path"],
                signal_name=runtime["signal_name"],
                stock_path=STOCK_PATH,
                rebalance_csv=runtime["rebalance_csv"],
                phase="execute",
                now_value="",
                trade_date=td,
                disable_prepare=False,
                initial_capital=INITIAL_CAPITAL,
                top_n=TOP_N,
                cash_ratio=CASH_RATIO,
                min_volume=MIN_VOLUME,
                buy_commission_rate=BUY_COMMISSION_RATE,
                sell_commission_rate=SELL_COMMISSION_RATE,
            )
            print(f"\n[runner:{strategy_key}] phase: {result['phase']}  trade_date: {result['trade_date']}")
            for action in result["actions"]:
                status_emoji = "✅" if action["status"] == "executed" else "⏭️"
                print(
                    f"  {status_emoji} {action['action']}: {action['status']}"
                    + (f" ({action.get('reason', '')})" if action.get("reason") else "")
                )
            results[strategy_key] = {"status": "success", "runner_result": result}
        except Exception as e:
            results[strategy_key] = {
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            print(f"\n  [ERROR] 开盘执行失败 [{strategy_key}]: {e}")
            traceback.print_exc()

    overall = "success" if all(item["status"] == "success" for item in results.values()) else "partial"
    return {"step": "execute", "status": overall, "results": results}


# ==================== all-close: Step 1 + Step 2 ====================
def step_all_close(trade_date: str | None = None, strategy: str = "both") -> dict[str, Any]:
    """收盘后一键执行: 先更新数据, 再跑收盘处理"""
    td_tushare = (trade_date or get_today_tushare_date())
    td_iso = (
        f"{td_tushare[:4]}-{td_tushare[4:6]}-{td_tushare[6:8]}"
        if len(td_tushare) == 8 and "-" not in td_tushare
        else td_tushare
    )
    # 如果传入的是 ISO 格式, 也需要转成 YYYYMMDD 给 updater
    td_tushare_fmt = td_iso.replace("-", "") if "-" in td_tushare else td_tushare

    results = {}

    # Step 1: 数据更新
    r1 = step_update(td_tushare_fmt)
    results["update"] = r1

    if r1["status"] == "error":
        print(f"\n  ⚠️  数据更新失败, 但仍尝试收盘处理...\n")

    # 稍等一下让文件写入完成
    time.sleep(2)

    # Step 2: 收盘处理
    r2 = step_close(td_iso, strategy)
    results["close"] = r2

    # Step 3: 刷新 Dashboard 数据
    try:
        from scripts.generate_dashboard_bundle import generate_strategy_dashboard
        print(f"\n  [SCHEDULER] 刷新 Dashboard 数据...")
        for strategy_key in _strategy_keys(strategy):
            generate_strategy_dashboard(strategy_key, ROOT_DIR / "research_lab" / "paper_trading" / "dashboard")
        results["dashboard"] = {"status": "success", "strategies": _strategy_keys(strategy)}
    except Exception as e:
        print(f"\n  [WARN] Dashboard 数据刷新失败 (非关键): {e}")
        results["dashboard"] = {"status": "error", "error": str(e)}

    # 汇总
    overall = "success" if all(r.get("status") == "success" for r in results.values()) else "partial"
    results["overall"] = overall

    print(f"\n{'='*60}")
    print(f"  [SCHEDULER] all-close 完成!")
    print(f"  数据更新: {r1['status']}")
    print(f"  收盘处理: {r2['status']}")
    print(f"  Dashboard: {results['dashboard']['status']}")
    print(f"  总体状态: {overall}")
    print(f"{'='*60}\n")

    return results


# ==================== status: 查看当前状态 ====================
def step_status(strategy: str = "both") -> dict[str, Any]:
    """打印当前系统状态"""
    print(f"\n{'='*60}")
    print(f"  [SCHEDULER] 系统状态检查")
    print(f"  时间: {datetime.now().isoformat(timespec='seconds')}")
    print(f"  今天是否交易日: {'是' if is_trading_day() else '否'}")
    print(f"{'='*60}\n")

    for strategy_key in _strategy_keys(strategy):
        runtime = _strategy_runtime(strategy_key)
        print(f"\n  📊 策略[{strategy_key}]: {runtime['signal_name']}")
        if runtime["state_path"].exists():
            with open(runtime["state_path"], "r", encoding="utf-8") as f:
                state = json.load(f)

            account = state.get("account", {})
            pending = state.get("pending_plan", {}) or {}
            positions = state.get("positions", [])

            print(f"  📅 状态日期: {state.get('as_of_date', '?')}")
            print(f"  💰 总资产: ¥{account.get('total_equity', 0):,.2f}")
            print(f"  💵 现金: ¥{account.get('cash', 0):,.2f}")
            print(f"  📈 持仓市值: ¥{account.get('holding_value', 0):,.2f}")
            print(f"  📉 NAV: {account.get('nav', 0):.4f}")
            print(f"  🏦 持仓数: {len(positions)} 只")

            if pending:
                print(f"\n  📋 Pending Plan:")
                print(f"     状态: {pending.get('status', '?')}")
                print(f"     执行日: {pending.get('execution_date', '?')}")
                print(f"     买入: {pending.get('planned_buy_count', 0)}")
                print(f"     卖出: {pending.get('planned_sell_count', 0)}")
                print(f"     持有: {pending.get('planned_hold_count', 0)}")
        else:
            print(f"  ⚠️  状态文件不存在: {runtime['state_path']}")

    # 2. 检查数据时效
    import polars as pl
    if STOCK_PATH.exists():
        df = pl.scan_parquet(STOCK_PATH).select("trade_date").collect()
        max_date = df["trade_date"].max()
        print(f"\n  📦 stock_daily.parquet 最新日期: {max_date}")
    else:
        print("\n  ⚠️  stock_daily.parquet 不存在!")

    # 3. 检查日志
    today = date.today().isoformat()
    today_logs = list(LOG_DIR.glob(f"{today}_*.log"))
    if today_logs:
        print(f"\n  📝 今日日志:")
        for log in sorted(today_logs):
            size = log.stat().st_size
            print(f"     {log.name} ({size:,} bytes)")
    else:
        print(f"\n  📝 今日无日志")

    # 4. 检查 LaunchAgent
    la_dir = Path.home() / "Library" / "LaunchAgents"
    plist_files = list(la_dir.glob("com.vnpy.quant.*.plist"))
    if plist_files:
        print(f"\n  ⏰ LaunchAgent:")
        for p in sorted(plist_files):
            print(f"     {p.name}")
    else:
        print(f"\n  ⏰ 未安装 LaunchAgent (需要运行 install_scheduler.sh)")

    print()
    return {"step": "status", "status": "success"}


# ==================== dry-run ====================
def step_dry_run(trade_date: str | None = None, strategy: str = "both") -> dict[str, Any]:
    """空跑模式: 只打印计划, 不执行"""
    td = trade_date or get_today_trade_date()
    print(f"\n{'='*60}")
    print(f"  [SCHEDULER] DRY RUN — 今日交易日: {td}")
    print(f"  今天是否交易日: {'是 ✅' if is_trading_day() else '否 ❌'}")
    print(f"  时间: {datetime.now().isoformat(timespec='seconds')}")
    print(f"{'='*60}\n")

    if not is_trading_day():
        print("  ℹ️  非交易日, 定时任务不会执行任何操作.\n")
        return {"step": "dry-run", "status": "skip", "reason": "non_trading_day"}

    now_hour = datetime.now().hour
    if now_hour < 12:
        print("  📋 当前为上午, 预计执行:")
        for strategy_key in _strategy_keys(strategy):
            print(f"     [09:20] Step 3: execute ({strategy_key})")
            print(f"             paper_trade_runner --strategy {strategy_key} --phase execute --trade-date {td}")
    else:
        print("  📋 当前为下午, 预计执行:")
        td_ts = td.replace("-", "")
        print(f"     [17:00] Step 1: update (数据更新)")
        print(f"             tushare_daily_updater --date {td_ts}")
        for strategy_key in _strategy_keys(strategy):
            print(f"     [17:15] Step 2: close ({strategy_key})")
            print(f"             paper_trade_runner --strategy {strategy_key} --phase close --trade-date {td}")

    print()
    return {"step": "dry-run", "status": "success"}


# ==================== CLI ====================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="量化模拟盘 — 每日定时任务调度器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/daily_scheduler.py --step status       # 查看状态
  python scripts/daily_scheduler.py --step dry-run      # 空跑
  python scripts/daily_scheduler.py --step update       # 仅更新数据
  python scripts/daily_scheduler.py --step close        # 仅收盘处理
  python scripts/daily_scheduler.py --step execute      # 仅开盘执行
  python scripts/daily_scheduler.py --step all-close    # 一键收盘 (数据+处理)
        """,
    )
    parser.add_argument(
        "--step",
        choices=("update", "close", "execute", "all-close", "status", "dry-run"),
        required=True,
        help="要执行的步骤",
    )
    parser.add_argument(
        "--strategy",
        choices=strategy_choices(include_both=True),
        default="both",
        help="目标策略: monthly / biweekly / both.",
    )
    parser.add_argument(
        "--trade-date",
        type=str,
        default="",
        help="交易日期 (YYYY-MM-DD 或 YYYYMMDD). 默认为今天.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制执行, 即使非交易日也运行.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="不写日志文件, 只输出到终端.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    step = args.step
    strategy = args.strategy
    trade_date = args.trade_date or None

    # 非状态/空跑步骤, 检查交易日
    if step not in ("status", "dry-run"):
        if not args.force and not is_trading_day():
            print(f"[SCHEDULER] 今天 ({date.today()}) 不是交易日, 跳过.")
            print(f"[SCHEDULER] 使用 --force 强制执行.")
            sys.exit(0)

    # 设置日志
    if not args.no_log and step not in ("status", "dry-run"):
        log_path = setup_logging(step)
        print(f"[SCHEDULER] 日志: {log_path}")

    # 记录结果
    result_suffix = strategy if step != "update" else "market"
    result_path = LOG_DIR / f"{date.today().isoformat()}_{step}_{result_suffix}_result.json"

    start_time = time.time()
    print(f"[SCHEDULER] 开始: {step}  时间: {datetime.now().isoformat(timespec='seconds')}")

    # 分发执行
    if step == "update":
        result = step_update(trade_date)
    elif step == "close":
        result = step_close(trade_date, strategy)
    elif step == "execute":
        result = step_execute(trade_date, strategy)
    elif step == "all-close":
        result = step_all_close(trade_date, strategy)
    elif step == "status":
        result = step_status(strategy)
    elif step == "dry-run":
        result = step_dry_run(trade_date, strategy)
    else:
        print(f"[SCHEDULER] 未知步骤: {step}")
        sys.exit(1)

    elapsed = time.time() - start_time
    result["elapsed_seconds"] = round(elapsed, 1)
    result["timestamp"] = datetime.now().isoformat(timespec="seconds")

    # 保存结果 (非 status/dry-run)
    if step not in ("status", "dry-run"):
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n[SCHEDULER] 结果已保存: {result_path}")

    print(f"[SCHEDULER] 完成: {step}  耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
