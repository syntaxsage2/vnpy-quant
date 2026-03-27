"""
Generate monthly/biweekly dashboard JSON files from paper-trading histories.

Outputs:
  research_lab/paper_trading/dashboard/dashboard_data_monthly.json
  research_lab/paper_trading/dashboard/dashboard_data_biweekly.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.paper_trade_config import get_strategy_config


DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "research_lab" / "paper_trading" / "dashboard"

STOCK_PATH = DATA_DIR / "stock_daily.parquet"
CSI1000_PATH = DATA_DIR / "index_daily" / "000852.SH.parquet"
CI_L1_PATH = DATA_DIR / "ci_l1_daily.parquet"

DEFAULT_STRATEGIES: dict[str, dict[str, Any]] = {
    "monthly": {
        **get_strategy_config("monthly"),
        "output_path": OUTPUT_DIR / "dashboard_data_monthly.json",
        "label": "月度调仓",
    },
    "biweekly": {
        **get_strategy_config("biweekly"),
        "output_path": OUTPUT_DIR / "dashboard_data_biweekly.json",
        "label": "双周调仓",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate dashboard JSON bundle for monthly/biweekly strategies.")
    parser.add_argument(
        "--strategy",
        choices=("monthly", "biweekly", "both"),
        default="both",
        help="Which strategy dashboard data to generate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for dashboard_data_*.json outputs.",
    )
    return parser.parse_args()


def build_nav_series(account_dir: Path) -> list[dict[str, Any]]:
    series: list[dict[str, Any]] = []
    for account_path in sorted(account_dir.glob("*_account.json")):
        date_str = account_path.stem.replace("_account", "")
        with open(account_path, encoding="utf-8") as f:
            account = json.load(f)
        series.append(
            {
                "date": date_str,
                "nav": round(float(account.get("nav", 0.0) or 0.0), 6),
                "total_equity": round(float(account.get("total_equity", 0.0) or 0.0), 2),
                "cash": round(float(account.get("cash", 0.0) or 0.0), 2),
                "holding_value": round(float(account.get("holding_value", 0.0) or 0.0), 2),
                "daily_pnl": round(float(account.get("daily_pnl", 0.0) or 0.0), 2),
                "position_count": int(account.get("position_count", 0) or 0),
            }
        )
    return series


def build_benchmark_series(nav_dates: list[str]) -> list[dict[str, Any]]:
    if not nav_dates or not CSI1000_PATH.exists():
        return []

    idx = (
        pl.read_parquet(CSI1000_PATH, columns=["trade_date", "close"])
        .with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
        .sort("date")
    )

    first_dt = datetime.strptime(nav_dates[0], "%Y-%m-%d").date()
    before_start = idx.filter(pl.col("date") < first_dt)
    if before_start.is_empty():
        base_close = float(idx.filter(pl.col("date") == first_dt)["close"][0])
    else:
        base_close = float(before_start["close"][-1])

    date_set = set(nav_dates)
    series: list[dict[str, Any]] = []
    for row in idx.iter_rows(named=True):
        day = row["date"].isoformat()
        if day in date_set:
            close = float(row["close"])
            series.append(
                {
                    "date": day,
                    "close": round(close, 4),
                    "nav": round(close / base_close, 6),
                }
            )
    return series


def load_latest_industry_map() -> dict[str, str]:
    if not CI_L1_PATH.exists():
        return {}

    ci = (
        pl.read_parquet(CI_L1_PATH, columns=["trade_date", "l1_name", "con_codes"])
        .filter(pl.col("con_codes").is_not_null())
        .sort("trade_date", descending=True)
    )
    if ci.is_empty():
        return {}

    latest_date = ci["trade_date"].max()
    latest_ci = ci.filter(pl.col("trade_date") == latest_date)

    mapping: dict[str, str] = {}
    for row in latest_ci.iter_rows(named=True):
        industry = str(row.get("l1_name") or "其他")
        con_codes = row.get("con_codes")
        if isinstance(con_codes, list):
            for code in con_codes:
                mapping[str(code)] = industry
    return mapping


def build_positions(positions_dir: Path) -> list[dict[str, Any]]:
    files = sorted(positions_dir.glob("*_positions.csv"))
    if not files:
        return []

    latest_path = files[-1]
    latest_date = latest_path.stem.replace("_positions", "")
    positions_df = pl.read_csv(latest_path)
    if positions_df.is_empty():
        return []

    ts_codes = [str(code) for code in positions_df["ts_code"].to_list()]
    daily_chg_map: dict[str, float] = {}
    if STOCK_PATH.exists() and ts_codes:
        trade_date = datetime.strptime(latest_date, "%Y-%m-%d").date()
        stock_df = (
            pl.scan_parquet(STOCK_PATH)
            .filter(pl.col("ts_code").is_in(ts_codes))
            .filter(pl.col("trade_date").cast(pl.Date) == trade_date)
            .select(["ts_code", "pct_chg"])
            .collect()
        )
        for row in stock_df.iter_rows(named=True):
            daily_chg_map[str(row["ts_code"])] = float(row.get("pct_chg") or 0.0)

    industry_map = load_latest_industry_map()

    positions: list[dict[str, Any]] = []
    for row in positions_df.iter_rows(named=True):
        avg_price = float(row.get("avg_price") or 0.0)
        last_price = float(row.get("last_price") or 0.0)
        pnl_pct = ((last_price / avg_price - 1.0) * 100.0) if avg_price > 0 else 0.0
        ts_code = str(row.get("ts_code") or "")
        positions.append(
            {
                "ts_code": ts_code,
                "volume": int(float(row.get("volume") or 0.0)),
                "avg_price": round(avg_price, 4),
                "last_price": round(last_price, 4),
                "market_value": round(float(row.get("market_value") or 0.0), 2),
                "weight": round(float(row.get("weight") or 0.0) * 100.0, 2),
                "pnl_pct": round(pnl_pct, 2),
                "daily_pct_chg": round(daily_chg_map.get(ts_code, 0.0), 2),
                "industry": industry_map.get(ts_code, "其他"),
            }
        )

    positions.sort(key=lambda item: item["pnl_pct"], reverse=True)
    return positions


def build_industry_distribution(positions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    industry_stats: dict[str, dict[str, float]] = {}
    for pos in positions:
        industry = str(pos.get("industry") or "其他")
        stats = industry_stats.setdefault(industry, {"count": 0.0, "market_value": 0.0})
        stats["count"] += 1
        stats["market_value"] += float(pos["market_value"])

    total_mv = sum(pos["market_value"] for pos in positions)
    return [
        {
            "industry": industry,
            "count": int(stats["count"]),
            "market_value": round(stats["market_value"], 2),
            "weight": round(stats["market_value"] / total_mv * 100.0, 2) if total_mv > 0 else 0.0,
        }
        for industry, stats in sorted(industry_stats.items(), key=lambda item: -item[1]["market_value"])
    ]


def build_summary(
    nav_series: list[dict[str, Any]],
    benchmark_series: list[dict[str, Any]],
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    if not nav_series:
        return {}

    latest = nav_series[-1]
    first = nav_series[0]
    nav = float(latest["nav"])
    strategy_return = nav - 1.0

    benchmark_return = 0.0
    if benchmark_series:
        benchmark_return = float(benchmark_series[-1]["nav"]) - 1.0

    excess_return = strategy_return - benchmark_return

    strategy_daily_return = 0.0
    if len(nav_series) >= 2:
        prev_nav = float(nav_series[-2]["nav"])
        if prev_nav > 0:
            strategy_daily_return = (nav / prev_nav - 1.0) * 100.0

    benchmark_daily_return = 0.0
    if len(benchmark_series) >= 2:
        cur_close = float(benchmark_series[-1]["close"])
        prev_close = float(benchmark_series[-2]["close"])
        if prev_close > 0:
            benchmark_daily_return = (cur_close / prev_close - 1.0) * 100.0

    peak = 0.0
    max_dd = 0.0
    for item in nav_series:
        cur_nav = float(item["nav"])
        if cur_nav > peak:
            peak = cur_nav
        drawdown = (peak - cur_nav) / peak if peak > 0 else 0.0
        if drawdown > max_dd:
            max_dd = drawdown

    return {
        "nav": round(nav, 6),
        "total_equity": round(float(latest["total_equity"]), 2),
        "cash": round(float(latest["cash"]), 2),
        "daily_pnl": round(float(latest["daily_pnl"]), 2),
        "position_count": len(positions),
        "strategy_return": round(strategy_return * 100.0, 2),
        "benchmark_return": round(benchmark_return * 100.0, 2),
        "excess_return": round(excess_return * 100.0, 2),
        "strategy_daily_return": round(strategy_daily_return, 2),
        "benchmark_daily_return": round(benchmark_daily_return, 2),
        "max_drawdown": round(max_dd * 100.0, 2),
        "start_date": first["date"],
        "end_date": latest["date"],
        "trading_days": len(nav_series),
    }


def generate_strategy_dashboard(strategy_key: str, output_dir: Path) -> dict[str, Any]:
    config = DEFAULT_STRATEGIES[strategy_key]
    signal_name = str(config["signal_name"])
    paper_root = Path(config["paper_root"])
    output_path = output_dir / f"dashboard_data_{strategy_key}.json"

    account_dir = paper_root / "account"
    positions_dir = paper_root / "positions"

    nav_series = build_nav_series(account_dir)
    if not nav_series:
        raise FileNotFoundError(f"No paper-trading account history found for {strategy_key}: {account_dir}")

    positions = build_positions(positions_dir)
    industry_distribution = build_industry_distribution(positions)
    benchmark_series = build_benchmark_series([item["date"] for item in nav_series])
    summary = build_summary(nav_series, benchmark_series, positions)

    payload = {
        "meta": {
            "strategy": signal_name,
            "label": str(config["label"]),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_dir": str(paper_root.relative_to(ROOT_DIR)),
        },
        "summary": summary,
        "nav_series": nav_series,
        "benchmark_series": benchmark_series,
        "positions": positions,
        "industry_distribution": industry_distribution,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[save] {strategy_key}: {output_path}")
    return payload


def main() -> None:
    args = parse_args()
    strategy_keys = ["monthly", "biweekly"] if args.strategy == "both" else [args.strategy]

    print("=" * 60)
    print("  Generate Dashboard Bundle")
    print("=" * 60)

    for strategy_key in strategy_keys:
        payload = generate_strategy_dashboard(strategy_key, args.output_dir)
        summary = payload["summary"]
        print(
            f"  [{strategy_key}] nav={summary['nav']:.4f} "
            f"ret={summary['strategy_return']:+.2f}% "
            f"excess={summary['excess_return']:+.2f}% "
            f"window={summary['start_date']}->{summary['end_date']}"
        )


if __name__ == "__main__":
    main()
