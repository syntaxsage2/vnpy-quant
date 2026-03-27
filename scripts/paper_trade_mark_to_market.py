"""
Mark paper-trading positions to market using execution-day close prices.
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import polars as pl

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.paper_trade_common import (
    ensure_paper_dirs,
    load_daily_market_snapshot,
    load_state,
    now_iso,
    save_state,
    vt_symbol_to_ts_code,
)
from scripts.paper_trade_config import DEFAULT_STRATEGY, resolve_strategy_config, strategy_choices


STOCK_PATH: Path = ROOT_DIR / "data" / "stock_daily.parquet"

POSITION_COLUMNS: list[str] = [
    "vt_symbol",
    "ts_code",
    "volume",
    "avg_price",
    "last_price",
    "market_value",
    "weight",
    "last_trade_date",
]


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Mark Phase 5 paper-trading positions to market using close prices."
    )
    parser.add_argument(
        "--strategy",
        choices=strategy_choices(),
        default=DEFAULT_STRATEGY,
        help="Named strategy preset for paper_root/signal_name defaults.",
    )
    parser.add_argument("--paper-root", type=Path, default=None)
    parser.add_argument("--state-path", type=Path, default=None)
    parser.add_argument("--signal-name", type=str, default=None)
    parser.add_argument("--stock-path", type=Path, default=STOCK_PATH)
    parser.add_argument(
        "--mark-date",
        type=str,
        default="",
        help="Mark-to-market date in YYYY-MM-DD. Defaults to latest_state.as_of_date.",
    )
    parser.add_argument("--initial-capital", type=float, default=1_000_000)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--cash-ratio", type=float, default=0.98)
    parser.add_argument("--min-volume", type=int, default=100)
    return parser.parse_args()


def _empty_frame(columns: list[str]) -> pl.DataFrame:
    """Build an empty DataFrame with a stable column order."""
    return pl.DataFrame({column: [] for column in columns})


def _resolve_mark_date(state: dict[str, Any], explicit_mark_date: str) -> str:
    """Resolve mark date from CLI input or state."""
    if explicit_mark_date:
        return explicit_mark_date

    as_of_date = state.get("as_of_date")
    if as_of_date:
        return str(as_of_date)

    raise ValueError("No mark date provided and latest_state.json has no as_of_date.")


def _resolve_close_price(position: dict[str, Any], snapshot: dict[str, Any] | None) -> tuple[float, str]:
    """Resolve the close price used for mark-to-market."""
    if snapshot:
        close_price = float(snapshot.get("close", 0.0) or 0.0)
        if close_price > 0:
            return close_price, "close"

        open_price = float(snapshot.get("open", 0.0) or 0.0)
        if open_price > 0:
            return open_price, "open_fallback"

    if position.get("last_price") is not None:
        return float(position["last_price"]), "stale_last_price"
    if position.get("avg_price") is not None:
        return float(position["avg_price"]), "stale_avg_price"
    return 0.0, "missing_price"


def mark_to_market(
    *,
    paper_root: Path,
    signal_name: str,
    stock_path: Path,
    mark_date: str,
    state_path: Path | None,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
) -> dict[str, Any]:
    """Update paper-trading positions and account to the close-price valuation."""
    paper_dirs = ensure_paper_dirs(paper_root)
    resolved_state_path: Path = state_path or (paper_dirs["state"] / "latest_state.json")

    state = load_state(
        resolved_state_path,
        signal_name=signal_name,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )
    resolved_mark_date = _resolve_mark_date(state, mark_date)

    previous_account: dict[str, Any] = dict(state.get("account") or {})
    previous_holding_value: float = float(previous_account.get("holding_value", 0.0) or 0.0)
    previous_total_equity: float = float(previous_account.get("total_equity", 0.0) or 0.0)
    cash: float = float(previous_account.get("cash", 0.0) or 0.0)
    initial_capital_value: float = float(previous_account.get("initial_capital", initial_capital))

    current_positions: list[dict[str, Any]] = list(state.get("positions") or [])
    vt_symbols: list[str] = [
        position["vt_symbol"]
        for position in current_positions
        if position.get("vt_symbol")
    ]
    market_snapshot = load_daily_market_snapshot(
        stock_path=stock_path,
        vt_symbols=sorted(vt_symbols),
        trade_date=resolved_mark_date,
    )

    priced_count = 0
    missing_symbols: list[str] = []
    next_positions: list[dict[str, Any]] = []
    holding_value = 0.0

    for position in current_positions:
        vt_symbol = position["vt_symbol"]
        snapshot = market_snapshot.get(vt_symbol)
        close_price, price_source = _resolve_close_price(position, snapshot)
        if price_source in {"close", "open_fallback"}:
            priced_count += 1
        else:
            missing_symbols.append(vt_symbol)

        volume = float(position.get("volume", 0.0) or 0.0)
        market_value = volume * close_price
        holding_value += market_value
        next_positions.append(
            {
                "vt_symbol": vt_symbol,
                "ts_code": position.get("ts_code") or vt_symbol_to_ts_code(vt_symbol),
                "volume": volume,
                "avg_price": float(position.get("avg_price", 0.0) or 0.0),
                "last_price": close_price,
                "market_value": market_value,
                "weight": 0.0,
                "last_trade_date": position.get("last_trade_date"),
            }
        )

    total_equity = cash + holding_value
    for position in next_positions:
        position["weight"] = position["market_value"] / total_equity if total_equity > 0 else 0.0

    summary: dict[str, Any] = {
        "status": "marked_to_market",
        "mark_date": resolved_mark_date,
        "position_count": len(next_positions),
        "priced_position_count": priced_count,
        "missing_price_count": len(missing_symbols),
        "missing_price_symbols": missing_symbols,
        "cash": cash,
        "holding_value": holding_value,
        "total_equity": total_equity,
        "nav": total_equity / initial_capital_value if initial_capital_value else 0.0,
        "previous_holding_value": previous_holding_value,
        "previous_total_equity": previous_total_equity,
        "holding_pnl": holding_value - previous_holding_value,
        "daily_pnl": total_equity - previous_total_equity,
        "marked_at": now_iso(),
    }

    positions_df = _empty_frame(POSITION_COLUMNS) if not next_positions else pl.DataFrame(next_positions).select(POSITION_COLUMNS)
    positions_path: Path = paper_dirs["positions"] / f"{resolved_mark_date}_positions.csv"
    account_path: Path = paper_dirs["account"] / f"{resolved_mark_date}_account.json"

    positions_df.write_csv(positions_path)
    with open(account_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    next_state = deepcopy(state)
    next_state["as_of_date"] = resolved_mark_date
    next_state["positions"] = next_positions
    next_state["account"] = {
        "initial_capital": initial_capital_value,
        "cash": cash,
        "holding_value": holding_value,
        "total_equity": total_equity,
        "nav": summary["nav"],
    }

    pending_plan = next_state.get("pending_plan")
    if pending_plan and str(pending_plan.get("execution_date")) == resolved_mark_date:
        next_state["pending_plan"] = {
            **dict(pending_plan),
            "status": "marked_to_market",
            "positions_path": str(positions_path),
            "account_path": str(account_path),
            "mark_to_market_summary": summary,
            "marked_to_market_at": now_iso(),
        }

    next_state["last_files"] = {
        **dict(next_state.get("last_files") or {}),
        "latest_positions": str(positions_path),
        "latest_account": str(account_path),
    }
    save_state(resolved_state_path, next_state)

    return {
        "state_path": resolved_state_path,
        "positions_path": positions_path,
        "account_path": account_path,
        "summary": summary,
    }


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    strategy_config = resolve_strategy_config(
        args.strategy,
        paper_root=args.paper_root,
        signal_name=args.signal_name,
    )
    result = mark_to_market(
        paper_root=Path(strategy_config["paper_root"]),
        signal_name=str(strategy_config["signal_name"]),
        stock_path=args.stock_path,
        mark_date=args.mark_date,
        state_path=args.state_path,
        initial_capital=args.initial_capital,
        top_n=args.top_n,
        cash_ratio=args.cash_ratio,
        min_volume=args.min_volume,
    )

    summary = result["summary"]
    print(f"[mark] date: {summary['mark_date']}")
    print(
        "[mark] account: "
        f"cash={summary['cash']:.2f} "
        f"holding={summary['holding_value']:.2f} "
        f"equity={summary['total_equity']:.2f} "
        f"nav={summary['nav']:.6f}"
    )
    print(
        "[mark] prices: "
        f"priced={summary['priced_position_count']} "
        f"missing={summary['missing_price_count']}"
    )
    print(f"[save] positions: {result['positions_path']}")
    print(f"[save] account:   {result['account_path']}")
    print(f"[save] state:     {result['state_path']}")


if __name__ == "__main__":
    main()
