"""
Run a minimal vn.py alpha backtest on generated signal parquet files.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from vnpy.alpha.lab import AlphaLab
from vnpy.alpha.strategy.backtesting import BacktestingEngine
from vnpy.alpha.strategy.strategies.top_n_signal_strategy import TopNSignalStrategy
from vnpy.trader.constant import Interval


LAB_DIR: Path = ROOT_DIR / "research_lab"
OUTPUT_DIR: Path = ROOT_DIR / "research_lab" / "ml_output_v5"
STOCK_PATH: Path = ROOT_DIR / "data" / "stock_daily.parquet"


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Backtest a generated vn.py signal parquet.")
    parser.add_argument(
        "--lab-dir",
        type=Path,
        default=LAB_DIR,
        help="AlphaLab root path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for daily PnL and stats output.",
    )
    parser.add_argument(
        "--signal-name",
        type=str,
        default="v5_top30_monthly",
        help="Signal parquet name under research_lab/signal.",
    )
    parser.add_argument(
        "--stock-path",
        type=Path,
        default=STOCK_PATH,
        help="Daily stock parquet used to sync missing AlphaLab bar files.",
    )
    parser.add_argument(
        "--capital",
        type=int,
        default=1_000_000,
        help="Initial capital.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="Target holdings on each rebalance date.",
    )
    parser.add_argument(
        "--cash-ratio",
        type=float,
        default=0.98,
        help="Portfolio cash utilization ratio.",
    )
    parser.add_argument(
        "--min-volume",
        type=int,
        default=100,
        help="Minimum stock trading unit.",
    )
    parser.add_argument(
        "--price-add",
        type=float,
        default=0.02,
        help="Order price adjustment ratio.",
    )
    parser.add_argument(
        "--long-rate",
        type=float,
        default=0.0015,
        help="Buy-side commission rate.",
    )
    parser.add_argument(
        "--short-rate",
        type=float,
        default=0.0015,
        help="Sell-side commission rate.",
    )
    parser.add_argument(
        "--pricetick",
        type=float,
        default=0.01,
        help="Default stock price tick.",
    )
    parser.add_argument(
        "--size",
        type=float,
        default=1.0,
        help="Contract size.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="",
        help="Optional start date in YYYY-MM-DD.",
    )
    parser.add_argument(
        "--end",
        type=str,
        default="",
        help="Optional end date in YYYY-MM-DD.",
    )
    parser.add_argument(
        "--skip-sync-daily-bars",
        action="store_true",
        help="Skip syncing missing daily bar parquet files from data/stock_daily.parquet.",
    )
    return parser.parse_args()


def ensure_contract_settings(
    lab: AlphaLab,
    vt_symbols: list[str],
    long_rate: float,
    short_rate: float,
    size: float,
    pricetick: float,
) -> None:
    """Create or overwrite stock contract settings in a single write."""
    contract_path: Path = lab.contract_path
    contracts: dict = {}

    if contract_path.exists():
        try:
            with open(contract_path, encoding="utf-8") as f:
                contracts = json.load(f)
        except json.JSONDecodeError:
            contracts = {}

    for vt_symbol in vt_symbols:
        contracts[vt_symbol] = {
            "long_rate": long_rate,
            "short_rate": short_rate,
            "size": size,
            "pricetick": pricetick,
        }

    with open(contract_path, "w", encoding="utf-8") as f:
        json.dump(contracts, f, indent=4, ensure_ascii=False)


def vt_symbol_to_ts_code(vt_symbol: str) -> str:
    """Map vn.py vt_symbol back to Tushare code format."""
    if vt_symbol.endswith(".SSE"):
        return vt_symbol[:-4] + ".SH"
    if vt_symbol.endswith(".SZSE"):
        return vt_symbol[:-5] + ".SZ"
    if vt_symbol.endswith(".BSE"):
        return vt_symbol[:-4] + ".BJ"
    raise ValueError(f"Unsupported vt_symbol suffix: {vt_symbol}")


def sync_daily_bars(
    lab_dir: Path,
    stock_path: Path,
    signal_df: pl.DataFrame,
    start: datetime,
    end: datetime,
) -> None:
    """Sync missing AlphaLab daily bar files from the main stock parquet."""
    daily_dir: Path = lab_dir / "daily"
    daily_dir.mkdir(parents=True, exist_ok=True)

    existing_files: set[str] = {path.stem for path in daily_dir.glob("*.parquet")}
    requested_symbols: list[str] = sorted(signal_df["vt_symbol"].unique().to_list())
    missing_symbols: list[str] = [vt_symbol for vt_symbol in requested_symbols if vt_symbol not in existing_files]
    if not missing_symbols:
        print("[sync] no missing daily bar files")
        return

    if "ts_code" in signal_df.columns:
        mapping_rows: list[dict] = (
            signal_df.select(["vt_symbol", "ts_code"]).unique().iter_rows(named=True)
        )
        vt_to_ts: dict[str, str] = {row["vt_symbol"]: row["ts_code"] for row in mapping_rows}
    else:
        vt_to_ts = {vt_symbol: vt_symbol_to_ts_code(vt_symbol) for vt_symbol in missing_symbols}

    missing_ts_codes: list[str] = [vt_to_ts[vt_symbol] for vt_symbol in missing_symbols]
    print(f"[sync] building {len(missing_symbols)} missing daily files from {stock_path}")

    raw_df: pl.DataFrame = (
        pl.scan_parquet(stock_path)
        .filter(pl.col("ts_code").is_in(missing_ts_codes))
        .filter(pl.col("trade_date") >= start)
        .filter(pl.col("trade_date") <= end)
        .select(
            [
                "ts_code",
                "trade_date",
                "open",
                "high",
                "low",
                "close",
                "vol",
                "amount",
            ]
        )
        .collect()
    )
    if raw_df.is_empty():
        raise ValueError("No stock rows found for the requested signal symbols and date range.")

    synced_df: pl.DataFrame = raw_df.with_columns(
        pl.col("trade_date").cast(pl.Datetime("ns")).alias("datetime"),
        pl.when(pl.col("ts_code").str.ends_with(".SH"))
        .then(pl.col("ts_code").str.replace(r"\.SH$", ".SSE"))
        .when(pl.col("ts_code").str.ends_with(".SZ"))
        .then(pl.col("ts_code").str.replace(r"\.SZ$", ".SZSE"))
        .when(pl.col("ts_code").str.ends_with(".BJ"))
        .then(pl.col("ts_code").str.replace(r"\.BJ$", ".BSE"))
        .otherwise(pl.lit(""))
        .alias("vt_symbol"),
        pl.col("vol").cast(pl.Float64).alias("volume"),
        (pl.col("amount") * 1000).cast(pl.Float64).alias("turnover"),
        pl.lit(0.0).alias("open_interest"),
    ).select(
        [
            "datetime",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "turnover",
            "open_interest",
            "vt_symbol",
        ]
    )

    for vt_symbol in missing_symbols:
        file_df: pl.DataFrame = (
            synced_df.filter(pl.col("vt_symbol") == vt_symbol)
            .drop("vt_symbol")
            .sort("datetime")
        )
        if file_df.is_empty():
            continue
        file_df.write_parquet(daily_dir / f"{vt_symbol}.parquet")


def to_jsonable(value):
    """Convert date-like objects for JSON output."""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def main() -> None:
    """Load signal parquet and run backtesting."""
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    lab: AlphaLab = AlphaLab(str(args.lab_dir))
    signal_df: pl.DataFrame | None = lab.load_signal(args.signal_name)
    if signal_df is None or signal_df.is_empty():
        raise FileNotFoundError(
            f"Signal parquet '{args.signal_name}' was not found or is empty under {args.lab_dir / 'signal'}."
        )

    required_cols: set[str] = {"datetime", "vt_symbol", "signal"}
    missing_cols: set[str] = required_cols.difference(signal_df.columns)
    if missing_cols:
        raise ValueError(f"Signal parquet is missing required columns: {sorted(missing_cols)}")

    signal_df = signal_df.sort(["datetime", "signal"], descending=[False, True])
    vt_symbols: list[str] = sorted(signal_df["vt_symbol"].unique().to_list())

    ensure_contract_settings(
        lab=lab,
        vt_symbols=vt_symbols,
        long_rate=args.long_rate,
        short_rate=args.short_rate,
        size=args.size,
        pricetick=args.pricetick,
    )

    signal_start = signal_df["datetime"].min()
    signal_end = signal_df["datetime"].max()

    start = signal_start if not args.start else datetime.strptime(args.start, "%Y-%m-%d")
    end = signal_end + timedelta(days=40) if not args.end else datetime.strptime(args.end, "%Y-%m-%d")

    if not args.skip_sync_daily_bars:
        sync_daily_bars(
            lab_dir=args.lab_dir,
            stock_path=args.stock_path,
            signal_df=signal_df,
            start=start,
            end=end,
        )

    engine: BacktestingEngine = BacktestingEngine(lab)
    engine.set_parameters(
        vt_symbols=vt_symbols,
        interval=Interval.DAILY,
        start=start,
        end=end,
        capital=args.capital,
    )
    engine.add_strategy(
        TopNSignalStrategy,
        {
            "top_n": args.top_n,
            "cash_ratio": args.cash_ratio,
            "min_volume": args.min_volume,
            "price_add": args.price_add,
        },
        signal_df,
    )
    engine.load_data()
    engine.run_backtesting()
    engine.calculate_result()
    statistics = engine.calculate_statistics()
    daily_df = engine.daily_df if hasattr(engine, "daily_df") else None

    if daily_df is not None:
        daily_path: Path = output_dir / f"{args.signal_name}_vnpy_daily.parquet"
        daily_df.write_parquet(daily_path)
        print(f"[save] daily pnl:  {daily_path}")

    stats_path: Path = output_dir / f"{args.signal_name}_vnpy_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(
            {key: to_jsonable(value) for key, value in statistics.items()},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[save] statistics: {stats_path}")


if __name__ == "__main__":
    main()
