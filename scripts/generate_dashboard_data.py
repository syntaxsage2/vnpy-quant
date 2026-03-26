"""
模拟盘 Dashboard 数据生成器
============================
读取 account JSONs + CSI1000 parquet + positions CSV + 行业数据,
汇总为一个 dashboard_data.json 供前端展示.

用法:
  python scripts/generate_dashboard_data.py
  python scripts/generate_dashboard_data.py --output /path/to/output.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

# ==================== 路径 ====================
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PAPER_ROOT = ROOT_DIR / "research_lab" / "paper_trading"

ACCOUNT_DIR = PAPER_ROOT / "account"
POSITIONS_DIR = PAPER_ROOT / "positions"
STATE_PATH = PAPER_ROOT / "state" / "latest_state.json"
STOCK_PATH = DATA_DIR / "stock_daily.parquet"
CSI1000_PATH = DATA_DIR / "index_daily" / "000852.SH.parquet"
CI_L1_PATH = DATA_DIR / "ci_l1_daily.parquet"

DEFAULT_OUTPUT = PAPER_ROOT / "dashboard_data.json"

SIGNAL_NAME = "v5_top30_monthly_v4a"
INITIAL_CAPITAL = 1_000_000.0


# ==================== 1. NAV 序列 ====================
def build_nav_series() -> list[dict[str, Any]]:
    """从 account/ 下所有 JSON 文件构建 NAV 时间序列."""
    series = []
    for f in sorted(ACCOUNT_DIR.glob("*_account.json")):
        date_str = f.stem.replace("_account", "")
        try:
            with open(f, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            series.append({
                "date": date_str,
                "nav": round(data.get("nav", 0.0), 6),
                "total_equity": round(data.get("total_equity", 0.0), 2),
                "cash": round(data.get("cash", 0.0), 2),
                "holding_value": round(data.get("holding_value", 0.0), 2),
                "daily_pnl": round(data.get("daily_pnl", 0.0), 2),
                "position_count": data.get("position_count", 0),
            })
        except Exception as e:
            print(f"  [WARN] 跳过 {f.name}: {e}")
    print(f"  [nav] {len(series)} 天数据")
    return series


# ==================== 2. 基准序列 ====================
def build_benchmark_series(nav_dates: list[str]) -> list[dict[str, Any]]:
    """从 CSI1000 parquet 构建同期归一化基准序列."""
    if not CSI1000_PATH.exists():
        print("  [WARN] CSI1000 数据不存在, 跳过基准")
        return []

    idx = pl.read_parquet(CSI1000_PATH, columns=["trade_date", "close"])
    idx = idx.with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
    idx = idx.sort("date")

    # 找到模拟盘起始日期之前最近的交易日作为基准起点
    if not nav_dates:
        return []
    first_date = nav_dates[0]  # YYYY-MM-DD

    # 获取首日前一天的 close 作为基准归一化起点
    first_dt = datetime.strptime(first_date, "%Y-%m-%d").date()
    before_start = idx.filter(pl.col("date") < first_dt)
    if before_start.is_empty():
        base_close = idx.filter(pl.col("date") == first_dt)["close"][0]
    else:
        base_close = before_start["close"][-1]

    # 过滤同期数据
    date_set = set(nav_dates)
    series = []
    for row in idx.iter_rows(named=True):
        d = row["date"].isoformat()
        if d in date_set:
            series.append({
                "date": d,
                "close": round(row["close"], 4),
                "nav": round(row["close"] / base_close, 6),
            })

    print(f"  [benchmark] {len(series)} 天, base_close={base_close:.2f}")
    return series


# ==================== 3. 持仓明细 ====================
def build_positions() -> list[dict[str, Any]]:
    """从最新 positions CSV 构建持仓列表, 含今日涨跌幅."""
    # 找最新文件
    files = sorted(POSITIONS_DIR.glob("*_positions.csv"))
    if not files:
        print("  [WARN] 无 positions 文件")
        return []

    latest = files[-1]
    date_str = latest.stem.replace("_positions", "")
    df = pl.read_csv(latest)

    # 读取今日涨跌幅
    daily_chg_map: dict[str, float] = {}
    if STOCK_PATH.exists():
        try:
            stock = pl.read_parquet(STOCK_PATH, columns=["ts_code", "trade_date", "pct_chg"])
            stock = stock.with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
            target_date = datetime.strptime(date_str, "%Y-%m-%d").date()
            today = stock.filter(pl.col("date") == target_date)
            for row in today.iter_rows(named=True):
                daily_chg_map[row["ts_code"]] = row["pct_chg"] or 0.0
            print(f"  [positions] 匹配到 {len(daily_chg_map)} 只今日涨跌幅")
        except Exception as e:
            print(f"  [WARN] 读取今日涨跌幅失败: {e}")

    positions = []
    for row in df.iter_rows(named=True):
        avg_price = row.get("avg_price", 0.0) or 0.0
        last_price = row.get("last_price", 0.0) or 0.0
        pnl_pct = ((last_price / avg_price - 1) * 100) if avg_price > 0 else 0.0
        ts_code = row.get("ts_code", "")

        positions.append({
            "ts_code": ts_code,
            "volume": row.get("volume", 0),
            "avg_price": round(avg_price, 4),
            "last_price": round(last_price, 4),
            "market_value": round(row.get("market_value", 0.0), 2),
            "weight": round((row.get("weight", 0.0) or 0.0) * 100, 2),
            "pnl_pct": round(pnl_pct, 2),
            "daily_pct_chg": round(daily_chg_map.get(ts_code, 0.0), 2),
        })

    # 按盈亏排序
    positions.sort(key=lambda x: x["pnl_pct"], reverse=True)
    print(f"  [positions] {len(positions)} 只, as_of={date_str}")
    return positions


# ==================== 4. 行业分布 ====================
def build_industry_distribution(positions: list[dict]) -> list[dict[str, Any]]:
    """匹配行业信息, 构建行业分布."""
    if not CI_L1_PATH.exists():
        # 退化: 按代码前缀简单分类
        print("  [industry] ci_l1 不可用, 跳过行业分布")
        return []

    # 从中信行业数据获取最近的行业映射
    ci = pl.read_parquet(CI_L1_PATH)
    ci = ci.filter(pl.col("con_codes").is_not_null())
    ci = ci.sort("trade_date", descending=True)

    # 建立 ts_code -> l1_name 映射 (取最新日期)
    latest_date = ci["trade_date"].max()
    latest_ci = ci.filter(pl.col("trade_date") == latest_date)

    code_to_industry: dict[str, str] = {}
    for row in latest_ci.iter_rows(named=True):
        industry = row.get("l1_name", "未知")
        con_codes = row.get("con_codes")
        if con_codes and isinstance(con_codes, list):
            for code in con_codes:
                code_to_industry[code] = industry

    # 匹配行业
    industry_stats: dict[str, dict] = {}
    for pos in positions:
        ts_code = pos["ts_code"]
        industry = code_to_industry.get(ts_code, "其他")
        pos["industry"] = industry  # 同步更新 position

        if industry not in industry_stats:
            industry_stats[industry] = {"count": 0, "market_value": 0.0}
        industry_stats[industry]["count"] += 1
        industry_stats[industry]["market_value"] += pos["market_value"]

    total_mv = sum(s["market_value"] for s in industry_stats.values())
    result = []
    for ind, stats in sorted(industry_stats.items(), key=lambda x: -x[1]["market_value"]):
        result.append({
            "industry": ind,
            "count": stats["count"],
            "market_value": round(stats["market_value"], 2),
            "weight": round(stats["market_value"] / total_mv * 100, 2) if total_mv > 0 else 0,
        })

    print(f"  [industry] {len(result)} 个行业")
    return result


# ==================== 5. 汇总指标 ====================
def build_summary(nav_series: list[dict], benchmark_series: list[dict]) -> dict[str, Any]:
    """计算汇总指标."""
    if not nav_series:
        return {}

    latest = nav_series[-1]
    first = nav_series[0]

    nav = latest["nav"]
    strategy_return = nav - 1.0

    benchmark_return = 0.0
    if benchmark_series:
        benchmark_return = benchmark_series[-1]["nav"] - 1.0

    excess_return = strategy_return - benchmark_return

    # 策略今日涨跌幅
    strategy_daily_return = 0.0
    if len(nav_series) >= 2:
        prev_nav = nav_series[-2]["nav"]
        if prev_nav > 0:
            strategy_daily_return = (nav / prev_nav - 1) * 100

    # 基准今日涨跌幅
    benchmark_daily_return = 0.0
    if len(benchmark_series) >= 2:
        cur_close = benchmark_series[-1]["close"]
        prev_close = benchmark_series[-2]["close"]
        if prev_close > 0:
            benchmark_daily_return = (cur_close / prev_close - 1) * 100

    # 最大回撤
    peak = 0.0
    max_dd = 0.0
    for item in nav_series:
        n = item["nav"]
        if n > peak:
            peak = n
        dd = (peak - n) / peak if peak > 0 else 0
        if dd > max_dd:
            max_dd = dd

    return {
        "nav": round(nav, 6),
        "total_equity": latest["total_equity"],
        "cash": latest["cash"],
        "daily_pnl": latest["daily_pnl"],
        "position_count": latest.get("position_count", 0),
        "strategy_return": round(strategy_return * 100, 2),
        "benchmark_return": round(benchmark_return * 100, 2),
        "excess_return": round(excess_return * 100, 2),
        "strategy_daily_return": round(strategy_daily_return, 2),
        "benchmark_daily_return": round(benchmark_daily_return, 2),
        "max_drawdown": round(max_dd * 100, 2),
        "start_date": first["date"],
        "end_date": latest["date"],
        "trading_days": len(nav_series),
    }


# ==================== Main ====================
def generate_dashboard_data(output_path: Path | None = None) -> dict[str, Any]:
    """生成 dashboard 数据并写入 JSON."""
    print("=" * 50)
    print("  Dashboard 数据生成器")
    print("=" * 50)

    output = output_path or DEFAULT_OUTPUT

    # 1. NAV 序列
    nav_series = build_nav_series()
    nav_dates = [item["date"] for item in nav_series]

    # 2. 基准序列
    benchmark_series = build_benchmark_series(nav_dates)

    # 3. 持仓
    positions = build_positions()

    # 4. 行业
    industry_distribution = build_industry_distribution(positions)

    # 5. 汇总
    summary = build_summary(nav_series, benchmark_series)

    # 组装
    dashboard_data = {
        "meta": {
            "strategy": SIGNAL_NAME,
            "initial_capital": INITIAL_CAPITAL,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "summary": summary,
        "nav_series": nav_series,
        "benchmark_series": benchmark_series,
        "positions": positions,
        "industry_distribution": industry_distribution,
    }

    # 写入
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(dashboard_data, f, ensure_ascii=False, indent=2)

    print(f"\n  ✅ 已生成: {output}")
    print(f"  NAV: {summary.get('nav', '?')}  策略收益: {summary.get('strategy_return', '?')}%")
    print(f"  基准收益: {summary.get('benchmark_return', '?')}%  超额: {summary.get('excess_return', '?')}%")

    return dashboard_data


def main():
    parser = argparse.ArgumentParser(description="生成 Dashboard 数据 JSON")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    generate_dashboard_data(args.output)


if __name__ == "__main__":
    main()
