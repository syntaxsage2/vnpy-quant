"""
Compare research, market-path, and vn.py execution results.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import polars as pl


ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DEFAULT_RESEARCH_PATH: Path = ROOT_DIR / "research_lab" / "ml_output_v5" / "bt_monthly.json"
DEFAULT_SIGNAL_PATH: Path = ROOT_DIR / "research_lab" / "signal" / "v5_top30_monthly.parquet"
DEFAULT_STOCK_PATH: Path = ROOT_DIR / "data" / "stock_daily.parquet"
DEFAULT_OUTPUT_DIR: Path = ROOT_DIR / "research_lab" / "ml_output_v5"


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Compare research and execution results.")
    parser.add_argument(
        "--research-path",
        type=Path,
        default=DEFAULT_RESEARCH_PATH,
        help="Research monthly backtest JSON path.",
    )
    parser.add_argument(
        "--signal-path",
        type=Path,
        default=DEFAULT_SIGNAL_PATH,
        help="Generated vn.py signal parquet path.",
    )
    parser.add_argument(
        "--stock-path",
        type=Path,
        default=DEFAULT_STOCK_PATH,
        help="Main stock_daily parquet path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for comparison CSV/JSON output.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    """Load a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def compute_actual_basket_periods(
    signal_df: pl.DataFrame,
    stock_df: pl.DataFrame,
    rebalance_dates: list[date],
) -> tuple[list[dict], float]:
    """Compute equal-weight basket returns from realized daily pct_chg paths."""
    periods: list[dict] = []
    cumulative: float = 1.0

    for idx in range(len(rebalance_dates) - 1):
        start: date = rebalance_dates[idx]
        end: date = rebalance_dates[idx + 1]

        current_signal: pl.DataFrame = signal_df.filter(pl.col("datetime").dt.date() == start).sort("rank")
        holdings: list[str] = current_signal["ts_code"].to_list()

        period_df: pl.DataFrame = stock_df.filter(
            pl.col("ts_code").is_in(holdings)
            & (pl.col("date") > start)
            & (pl.col("date") <= end)
        )

        daily_basket: pl.DataFrame = (
            period_df.group_by("date")
            .agg(pl.col("ret").mean().alias("basket_ret"))
            .sort("date")
        )

        if daily_basket.is_empty():
            period_return: float = 0.0
        else:
            period_return = float(
                daily_basket.select((pl.col("basket_ret") + 1).product().alias("cum")).item()
            ) - 1

        cumulative *= 1 + period_return
        periods.append(
            {
                "period_start": start.isoformat(),
                "period_end": end.isoformat(),
                "actual_basket_return": round(period_return, 6),
                "top5": holdings[:5],
            }
        )

    return periods, cumulative - 1


def load_scenario_stats(output_dir: Path) -> dict[str, dict]:
    """Load saved vn.py scenario statistics."""
    scenario_dirs: dict[str, str] = {
        "vnpy_baseline": "compare_baseline",
        "vnpy_no_commission": "compare_no_commission",
        "vnpy_fullcash_commission": "compare_fullcash_commission",
        "vnpy_frictionless": "compare_frictionless",
    }

    stats: dict[str, dict] = {}
    for key, folder in scenario_dirs.items():
        stats_path: Path = output_dir / folder / "v5_top30_monthly_vnpy_stats.json"
        if not stats_path.exists():
            continue
        stats[key] = load_json(stats_path)
    return stats


def main() -> None:
    """Build comparison files."""
    args = parse_args()

    research_data: dict = load_json(args.research_path)
    signal_df: pl.DataFrame = pl.read_parquet(args.signal_path).sort(["datetime", "rank"])
    stock_df: pl.DataFrame = (
        pl.scan_parquet(args.stock_path)
        .select(
            [
                pl.col("trade_date").cast(pl.Date).alias("date"),
                pl.col("ts_code"),
                (pl.col("pct_chg") / 100.0).alias("ret"),
            ]
        )
        .collect()
    )

    research_periods: list[dict] = research_data["periods"]
    rebalance_dates: list[date] = [date.fromisoformat(row["date"]) for row in research_periods]
    if not signal_df.is_empty():
        last_signal_date: date = signal_df["datetime"].max().date()
        rebalance_dates.append(last_signal_date)

    actual_periods, actual_cum = compute_actual_basket_periods(
        signal_df=signal_df,
        stock_df=stock_df,
        rebalance_dates=rebalance_dates,
    )

    compare_rows: list[dict] = []
    for research_row, actual_row in zip(research_periods, actual_periods, strict=False):
        compare_rows.append(
            {
                "period_start": research_row["date"],
                "period_end": actual_row["period_end"],
                "research_net_return": round(research_row["port"], 6),
                "research_benchmark_return": round(research_row["bench"], 6),
                "research_turnover": research_row["turnover"],
                "research_cost_pct": round(research_row["cost"] / 100.0, 6),
                "actual_basket_return": actual_row["actual_basket_return"],
                "path_gap": round(actual_row["actual_basket_return"] - research_row["port"], 6),
            }
        )

    scenario_stats: dict[str, dict] = load_scenario_stats(args.output_dir)

    summary: dict = {
        "research_cum_return": research_data["summary"]["cum_port"],
        "actual_basket_cum_return": round(actual_cum, 6),
    }

    for key, value in scenario_stats.items():
        summary[f"{key}_cum_return"] = round(value["total_return"] / 100.0, 6)

    if "vnpy_baseline" in scenario_stats:
        summary["research_to_market_path_drag"] = round(
            research_data["summary"]["cum_port"] - actual_cum, 6
        )
        summary["market_path_to_execution_drag"] = round(
            actual_cum - scenario_stats["vnpy_baseline"]["total_return"] / 100.0,
            6,
        )

    if "vnpy_no_commission" in scenario_stats and "vnpy_baseline" in scenario_stats:
        summary["execution_commission_drag"] = round(
            scenario_stats["vnpy_no_commission"]["total_return"] / 100.0
            - scenario_stats["vnpy_baseline"]["total_return"] / 100.0,
            6,
        )

    if "vnpy_fullcash_commission" in scenario_stats and "vnpy_baseline" in scenario_stats:
        summary["execution_cash_lot_drag"] = round(
            scenario_stats["vnpy_fullcash_commission"]["total_return"] / 100.0
            - scenario_stats["vnpy_baseline"]["total_return"] / 100.0,
            6,
        )

    if "vnpy_frictionless" in scenario_stats and "vnpy_fullcash_commission" in scenario_stats:
        summary["fullcash_commission_drag"] = round(
            scenario_stats["vnpy_frictionless"]["total_return"] / 100.0
            - scenario_stats["vnpy_fullcash_commission"]["total_return"] / 100.0,
            6,
        )

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    periods_path: Path = output_dir / "research_execution_period_compare.csv"
    summary_path: Path = output_dir / "research_execution_compare_summary.json"

    pl.DataFrame(compare_rows).write_csv(periods_path)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[save] summary: {summary_path}")
    print(f"[save] periods: {periods_path}")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
