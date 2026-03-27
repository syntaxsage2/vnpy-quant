"""
Backfill paper-trading history from strategy rebalance files.

This rebuilds strategy-specific paper-trading artifacts under:
  research_lab/paper_trading/monthly/
  research_lab/paper_trading/biweekly/
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl


ROOT_DIR: Path = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.paper_trade_config import DEFAULT_STRATEGY, resolve_strategy_config, strategy_choices
from scripts.paper_trade_execute import STOCK_PATH, execute_paper_trade
from scripts.paper_trade_mark_to_market import mark_to_market
from scripts.paper_trade_prepare import prepare_paper_trade
from scripts.paper_trade_reconcile import reconcile_paper_trade


CSI1000_PATH: Path = ROOT_DIR / "data" / "index_daily" / "000852.SH.parquet"
ARCHIVE_ROOT: Path = ROOT_DIR / "research_lab" / "archive_runs"

INITIAL_CAPITAL = 1_000_000.0
TOP_N = 30
CASH_RATIO = 0.98
MIN_VOLUME = 100
BUY_COMMISSION_RATE = 0.0015
SELL_COMMISSION_RATE = 0.0015


def parse_args() -> argparse.Namespace:
    today = date.today()
    default_start = f"{today.year}-03-01"
    parser = argparse.ArgumentParser(description="Backfill paper-trading history from rebalance CSVs.")
    parser.add_argument(
        "--strategy",
        choices=strategy_choices(include_both=True),
        default="both",
        help="Strategy preset to rebuild.",
    )
    parser.add_argument("--start-date", type=str, default=default_start, help="Backfill window start date YYYY-MM-DD.")
    parser.add_argument(
        "--end-date",
        type=str,
        default=today.isoformat(),
        help="Backfill window end date YYYY-MM-DD.",
    )
    parser.add_argument("--initial-capital", type=float, default=INITIAL_CAPITAL)
    parser.add_argument("--top-n", type=int, default=TOP_N)
    parser.add_argument("--cash-ratio", type=float, default=CASH_RATIO)
    parser.add_argument("--min-volume", type=int, default=MIN_VOLUME)
    parser.add_argument("--buy-commission-rate", type=float, default=BUY_COMMISSION_RATE)
    parser.add_argument("--sell-commission-rate", type=float, default=SELL_COMMISSION_RATE)
    return parser.parse_args()


def _strategy_keys(strategy: str) -> list[str]:
    return list(strategy_choices()) if strategy == "both" else [strategy]


def _load_rebalance_dates(rebalance_csv: Path, start_date: str, end_date: str) -> list[str]:
    df = pl.read_csv(rebalance_csv, try_parse_dates=True)
    if df["date"].dtype != pl.Date:
        df = df.with_columns(pl.col("date").str.to_date("%Y-%m-%d"))

    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    dates = (
        df.filter(pl.col("date") >= start_dt)
        .filter(pl.col("date") <= end_dt)
        .select("date")
        .unique()
        .sort("date")
        .get_column("date")
        .to_list()
    )
    return [d.isoformat() for d in dates]


def _load_trade_dates(start_date: str, end_date: str) -> list[str]:
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()

    df = (
        pl.read_parquet(CSI1000_PATH, columns=["trade_date"])
        .with_columns(pl.col("trade_date").cast(pl.Date).alias("date"))
        .filter(pl.col("date") >= start_dt)
        .filter(pl.col("date") <= end_dt)
        .select("date")
        .unique()
        .sort("date")
    )
    return [d.isoformat() for d in df.get_column("date").to_list()]


def _has_files(path: Path) -> bool:
    return path.exists() and any(child.is_file() for child in path.rglob("*"))


def _archive_existing_root(paper_root: Path, strategy: str) -> Path | None:
    if not _has_files(paper_root):
        return None

    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_path = ARCHIVE_ROOT / f"{stamp}_paper_trading_reseed_{strategy}"
    shutil.move(str(paper_root), str(archive_path))
    return archive_path


def rebuild_strategy_history(
    *,
    strategy: str,
    start_date: str,
    end_date: str,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
    buy_commission_rate: float,
    sell_commission_rate: float,
) -> dict[str, Any]:
    config = resolve_strategy_config(strategy)
    signal_name = str(config["signal_name"])
    paper_root = Path(config["paper_root"])
    rebalance_csv = Path(config["rebalance_csv"])

    archive_path = _archive_existing_root(paper_root, strategy)
    paper_root.mkdir(parents=True, exist_ok=True)

    execution_dates = _load_rebalance_dates(rebalance_csv, start_date, end_date)
    if not execution_dates:
        return {
            "strategy": strategy,
            "signal_name": signal_name,
            "status": "skipped",
            "reason": "no_rebalance_dates_in_window",
            "archive_path": str(archive_path) if archive_path else None,
        }

    trade_dates = _load_trade_dates(execution_dates[0], end_date)
    execution_set = set(execution_dates)

    for trade_date in trade_dates:
        if trade_date in execution_set:
            prepare_paper_trade(
                paper_root=paper_root,
                signal_name=signal_name,
                rebalance_csv=rebalance_csv,
                execution_date=trade_date,
                state_path=None,
                initial_capital=initial_capital,
                top_n=top_n,
                cash_ratio=cash_ratio,
                min_volume=min_volume,
            )
            execute_paper_trade(
                paper_root=paper_root,
                signal_name=signal_name,
                stock_path=STOCK_PATH,
                execution_date=trade_date,
                state_path=None,
                order_plan_path=None,
                initial_capital=initial_capital,
                top_n=top_n,
                cash_ratio=cash_ratio,
                min_volume=min_volume,
                buy_commission_rate=buy_commission_rate,
                sell_commission_rate=sell_commission_rate,
            )

        mark_to_market(
            paper_root=paper_root,
            signal_name=signal_name,
            stock_path=STOCK_PATH,
            mark_date=trade_date,
            state_path=None,
            initial_capital=initial_capital,
            top_n=top_n,
            cash_ratio=cash_ratio,
            min_volume=min_volume,
        )

        if trade_date in execution_set:
            reconcile_paper_trade(
                paper_root=paper_root,
                signal_name=signal_name,
                execution_date=trade_date,
                state_path=None,
                order_plan_path=None,
                fills_path=None,
                positions_path=None,
                account_path=None,
                initial_capital=initial_capital,
                top_n=top_n,
                cash_ratio=cash_ratio,
                min_volume=min_volume,
            )

    return {
        "strategy": strategy,
        "signal_name": signal_name,
        "status": "ok",
        "archive_path": str(archive_path) if archive_path else None,
        "trade_date_count": len(trade_dates),
        "execution_dates": execution_dates,
        "start_date": trade_dates[0],
        "end_date": trade_dates[-1],
        "paper_root": str(paper_root),
    }


def main() -> None:
    args = parse_args()
    strategy_keys = _strategy_keys(args.strategy)

    print("=" * 60)
    print("  Backfill Paper Trading History")
    print("=" * 60)

    for strategy in strategy_keys:
        result = rebuild_strategy_history(
            strategy=strategy,
            start_date=args.start_date,
            end_date=args.end_date,
            initial_capital=args.initial_capital,
            top_n=args.top_n,
            cash_ratio=args.cash_ratio,
            min_volume=args.min_volume,
            buy_commission_rate=args.buy_commission_rate,
            sell_commission_rate=args.sell_commission_rate,
        )
        print(f"[{strategy}] {result['status']}")
        if result.get("archive_path"):
            print(f"  archive: {result['archive_path']}")
        if result["status"] == "ok":
            print(f"  window:  {result['start_date']} -> {result['end_date']}")
            print(f"  execs:   {', '.join(result['execution_dates'])}")
            print(f"  root:    {result['paper_root']}")
        else:
            print(f"  reason:  {result['reason']}")


if __name__ == "__main__":
    main()
