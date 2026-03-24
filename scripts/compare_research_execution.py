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
        "--signal-name",
        type=str,
        default="v5_top30_monthly",
        help="Signal name for v4a scenario stats lookup.",
    )
    parser.add_argument(
        "--baseline-signal-name",
        type=str,
        default="",
        help="Optional baseline signal name used for baseline/no-commission/fullcash stats lookup.",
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
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="Output tag suffix for comparison files (e.g. 'v4a').",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    """Load a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def derive_baseline_signal_name(signal_name: str) -> str:
    """Infer the baseline signal name from a scenario-specific signal name."""
    if signal_name.endswith("_v4a"):
        return signal_name[:-4]
    return signal_name


def get_signal_rebalance_dates(signal_df: pl.DataFrame) -> list[date]:
    """Extract sorted rebalance dates from the signal parquet itself."""
    return (
        signal_df.select(pl.col("datetime").dt.date().alias("rebalance_date"))
        .unique()
        .sort("rebalance_date")["rebalance_date"]
        .to_list()
    )


def compute_actual_basket_periods(
    signal_df: pl.DataFrame,
    stock_df: pl.DataFrame,
) -> tuple[list[dict], float]:
    """Compute equal-weight basket returns from realized daily pct_chg paths."""
    rebalance_dates: list[date] = get_signal_rebalance_dates(signal_df)
    if len(rebalance_dates) < 2:
        raise ValueError("Signal parquet must contain at least two rebalance dates for comparison.")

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


def load_scenario_stats(
    output_dir: Path,
    signal_name: str = "v5_top30_monthly",
    baseline_signal_name: str = "",
) -> dict[str, dict]:
    """Load saved vn.py scenario statistics."""
    baseline_name: str = baseline_signal_name or derive_baseline_signal_name(signal_name)
    scenario_paths: dict[str, Path] = {
        "vnpy_baseline": output_dir / "compare_baseline" / f"{baseline_name}_vnpy_stats.json",
        "vnpy_no_commission": output_dir / "compare_no_commission" / f"{baseline_name}_vnpy_stats.json",
        "vnpy_fullcash_commission": output_dir / "compare_fullcash_commission" / f"{baseline_name}_vnpy_stats.json",
        "vnpy_frictionless": output_dir / "compare_frictionless" / f"{baseline_name}_vnpy_stats.json",
        "vnpy_v4a": output_dir / "compare_v4a" / f"{signal_name}_vnpy_stats.json",
    }

    stats: dict[str, dict] = {}
    for key, stats_path in scenario_paths.items():
        if not stats_path.exists():
            continue
        stats[key] = load_json(stats_path)
    return stats


def main() -> None:
    """Build comparison files."""
    args = parse_args()
    baseline_signal_name: str = args.baseline_signal_name or derive_baseline_signal_name(args.signal_name)
    is_baseline_signal: bool = args.signal_name == baseline_signal_name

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

    actual_periods, actual_cum = compute_actual_basket_periods(
        signal_df=signal_df,
        stock_df=stock_df,
    )
    if len(actual_periods) != len(research_periods):
        print(
            f"[warn] period count mismatch: research={len(research_periods)} "
            f"signal={len(actual_periods)}"
        )

    compare_rows: list[dict] = []
    for research_row, actual_row in zip(research_periods, actual_periods, strict=False):
        compare_rows.append(
            {
                "period_start": research_row["date"],
                "period_end": actual_row["period_end"],
                "signal_period_start": actual_row["period_start"],
                "signal_period_end": actual_row["period_end"],
                "research_net_return": round(research_row["port"], 6),
                "research_benchmark_return": round(research_row["bench"], 6),
                "research_turnover": research_row["turnover"],
                "research_cost_pct": round(research_row["cost"] / 100.0, 6),
                "actual_basket_return": actual_row["actual_basket_return"],
                "path_gap": round(actual_row["actual_basket_return"] - research_row["port"], 6),
            }
        )

    scenario_stats: dict[str, dict] = load_scenario_stats(
        args.output_dir,
        args.signal_name,
        baseline_signal_name,
    )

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
        if is_baseline_signal:
            summary["market_path_to_execution_drag"] = round(
                actual_cum - scenario_stats["vnpy_baseline"]["total_return"] / 100.0,
                6,
            )

    if (
        is_baseline_signal
        and "vnpy_no_commission" in scenario_stats
        and "vnpy_baseline" in scenario_stats
    ):
        summary["execution_commission_drag"] = round(
            scenario_stats["vnpy_no_commission"]["total_return"] / 100.0
            - scenario_stats["vnpy_baseline"]["total_return"] / 100.0,
            6,
        )

    if (
        is_baseline_signal
        and "vnpy_fullcash_commission" in scenario_stats
        and "vnpy_baseline" in scenario_stats
    ):
        summary["execution_cash_lot_drag"] = round(
            scenario_stats["vnpy_fullcash_commission"]["total_return"] / 100.0
            - scenario_stats["vnpy_baseline"]["total_return"] / 100.0,
            6,
        )

    if (
        is_baseline_signal
        and "vnpy_frictionless" in scenario_stats
        and "vnpy_fullcash_commission" in scenario_stats
    ):
        summary["fullcash_commission_drag"] = round(
            scenario_stats["vnpy_frictionless"]["total_return"] / 100.0
            - scenario_stats["vnpy_fullcash_commission"]["total_return"] / 100.0,
            6,
        )

    if "vnpy_v4a" in scenario_stats:
        summary["market_path_to_v4a_execution_drag"] = round(
            actual_cum - scenario_stats["vnpy_v4a"]["total_return"] / 100.0,
            6,
        )
        summary["research_to_v4a_total_drag"] = round(
            research_data["summary"]["cum_port"] - scenario_stats["vnpy_v4a"]["total_return"] / 100.0,
            6,
        )

    # v4a drag: how much T+1 + tradability constraints cost vs baseline
    if "vnpy_v4a" in scenario_stats and "vnpy_baseline" in scenario_stats:
        summary["v4a_total_drag_vs_baseline"] = round(
            scenario_stats["vnpy_baseline"]["total_return"] / 100.0
            - scenario_stats["vnpy_v4a"]["total_return"] / 100.0,
            6,
        )

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tag_suffix = f"_{args.tag}" if args.tag else ""
    periods_path: Path = output_dir / f"research_execution_period_compare{tag_suffix}.csv"
    summary_path: Path = output_dir / f"research_execution_compare_summary{tag_suffix}.json"

    pl.DataFrame(compare_rows).write_csv(periods_path)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[save] summary: {summary_path}")
    print(f"[save] periods: {periods_path}")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
