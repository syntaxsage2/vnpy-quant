"""
Execute a prepared Phase 5 paper-trading order plan on the execution-day open.
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.paper_trade_common import (
    ensure_paper_dirs,
    floor_to_lot,
    load_daily_market_snapshot,
    load_order_plan_slice,
    load_state,
    now_iso,
    save_state,
    vt_symbol_to_ts_code,
)
from scripts.paper_trade_config import DEFAULT_STRATEGY, resolve_strategy_config, strategy_choices


STOCK_PATH: Path = ROOT_DIR / "data" / "stock_daily.parquet"

FILL_COLUMNS: list[str] = [
    "date",
    "observation_date",
    "vt_symbol",
    "ts_code",
    "side",
    "status",
    "reason",
    "plan_action",
    "reference_action",
    "rank",
    "target_weight",
    "requested_volume",
    "filled_volume",
    "remaining_volume",
    "price",
    "turnover",
    "commission",
    "current_volume_before",
    "current_volume_after",
    "target_volume",
]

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
        description="Execute a prepared Phase 5 paper-trading order plan on the execution-day open."
    )
    parser.add_argument(
        "--strategy",
        choices=strategy_choices(),
        default=DEFAULT_STRATEGY,
        help="Named strategy preset for paper_root/signal_name defaults.",
    )
    parser.add_argument("--paper-root", type=Path, default=None)
    parser.add_argument("--state-path", type=Path, default=None)
    parser.add_argument("--order-plan", type=Path, default=None)
    parser.add_argument("--signal-name", type=str, default=None)
    parser.add_argument("--stock-path", type=Path, default=STOCK_PATH)
    parser.add_argument("--execution-date", type=str, default="")
    parser.add_argument("--initial-capital", type=float, default=1_000_000)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--cash-ratio", type=float, default=0.98)
    parser.add_argument("--min-volume", type=int, default=100)
    parser.add_argument("--buy-commission-rate", type=float, default=0.0015)
    parser.add_argument("--sell-commission-rate", type=float, default=0.0015)
    return parser.parse_args()


def _date_to_str(value: Any) -> str:
    """Convert supported date-like objects to YYYY-MM-DD."""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _empty_frame(columns: list[str]) -> pl.DataFrame:
    """Build an empty DataFrame with a stable column order."""
    return pl.DataFrame({column: [] for column in columns})


def _fill_row(**kwargs: Any) -> dict[str, Any]:
    """Create a normalized fill row."""
    row = {column: None for column in FILL_COLUMNS}
    row.update(kwargs)
    return row


def _position_reference_price(position: dict[str, Any], snapshot: dict[str, Any] | None) -> float:
    """Get the best available execution-day reference price for a position."""
    if snapshot and float(snapshot.get("open", 0.0) or 0.0) > 0:
        return float(snapshot["open"])
    if position.get("last_price") is not None:
        return float(position["last_price"])
    if position.get("avg_price") is not None:
        return float(position["avg_price"])
    return 0.0


def _is_limit_up(snapshot: dict[str, Any] | None) -> bool:
    """Check whether the symbol is at limit-up on the execution-day open."""
    if not snapshot:
        return False
    open_price = float(snapshot.get("open", 0.0) or 0.0)
    up_limit = float(snapshot.get("up_limit", 0.0) or 0.0)
    return open_price > 0 and up_limit > 0 and open_price >= up_limit


def _is_limit_down(snapshot: dict[str, Any] | None) -> bool:
    """Check whether the symbol is at limit-down on the execution-day open."""
    if not snapshot:
        return False
    open_price = float(snapshot.get("open", 0.0) or 0.0)
    down_limit = float(snapshot.get("down_limit", 0.0) or 0.0)
    return open_price > 0 and down_limit > 0 and open_price <= down_limit


def _load_market_snapshot(
    stock_path: Path,
    vt_symbols: list[str],
    execution_date: str,
) -> dict[str, dict[str, Any]]:
    """Load execution-day open/close/limit rows for the requested symbols."""
    if not vt_symbols:
        return {}
    if not stock_path.exists():
        raise FileNotFoundError(f"Stock parquet not found: {stock_path}")

    trade_date = datetime.strptime(execution_date, "%Y-%m-%d").date()
    ts_codes: list[str] = [vt_symbol_to_ts_code(vt_symbol) for vt_symbol in vt_symbols]
    ts_to_vt: dict[str, str] = {
        vt_symbol_to_ts_code(vt_symbol): vt_symbol
        for vt_symbol in vt_symbols
    }

    df: pl.DataFrame = (
        pl.scan_parquet(stock_path)
        .filter(pl.col("ts_code").is_in(ts_codes))
        .filter(pl.col("trade_date").cast(pl.Date) == trade_date)
        .select(["ts_code", "trade_date", "open", "close", "up_limit", "down_limit"])
        .collect()
    )

    snapshot: dict[str, dict[str, Any]] = {}
    for row in df.iter_rows(named=True):
        vt_symbol = ts_to_vt[row["ts_code"]]
        snapshot[vt_symbol] = {
            "ts_code": row["ts_code"],
            "trade_date": _date_to_str(row["trade_date"].date() if hasattr(row["trade_date"], "date") else row["trade_date"]),
            "open": float(row["open"]) if row["open"] is not None else 0.0,
            "close": float(row["close"]) if row["close"] is not None else 0.0,
            "up_limit": float(row["up_limit"]) if row["up_limit"] is not None else 0.0,
            "down_limit": float(row["down_limit"]) if row["down_limit"] is not None else 0.0,
        }
    return snapshot


def _load_order_plan_path(
    state: dict[str, Any],
    explicit_order_plan: Path | None,
) -> Path:
    """Resolve the order-plan path from CLI or state metadata."""
    if explicit_order_plan is not None:
        return explicit_order_plan

    pending_plan: dict[str, Any] | None = state.get("pending_plan")
    if pending_plan and pending_plan.get("order_plan_path"):
        return Path(str(pending_plan["order_plan_path"]))

    raise ValueError("No order plan path provided and latest_state.json has no pending_plan.order_plan_path.")


def _execution_date_from_inputs(
    state: dict[str, Any],
    explicit_execution_date: str,
) -> str:
    """Resolve execution date from CLI override or pending-plan metadata."""
    if explicit_execution_date:
        return explicit_execution_date

    pending_plan: dict[str, Any] | None = state.get("pending_plan")
    if pending_plan and pending_plan.get("execution_date"):
        return str(pending_plan["execution_date"])

    return ""


def _buy_position(
    positions: dict[str, dict[str, Any]],
    *,
    vt_symbol: str,
    ts_code: str,
    price: float,
    volume: float,
    execution_date: str,
) -> None:
    """Apply a buy fill to the in-memory position map."""
    existing = positions.get(vt_symbol)
    if existing is None:
        positions[vt_symbol] = {
            "vt_symbol": vt_symbol,
            "ts_code": ts_code,
            "volume": volume,
            "avg_price": price,
            "last_price": price,
            "market_value": volume * price,
            "weight": 0.0,
            "last_trade_date": execution_date,
        }
        return

    old_volume = float(existing.get("volume", 0.0) or 0.0)
    old_avg_price = float(existing.get("avg_price", 0.0) or 0.0)
    new_volume = old_volume + volume
    if new_volume <= 0:
        return

    weighted_cost = old_volume * old_avg_price + volume * price
    existing["volume"] = new_volume
    existing["avg_price"] = weighted_cost / new_volume
    existing["last_price"] = price
    existing["market_value"] = new_volume * price
    existing["last_trade_date"] = execution_date


def _sell_position(
    positions: dict[str, dict[str, Any]],
    *,
    vt_symbol: str,
    volume: float,
    price: float,
    execution_date: str,
) -> float:
    """Apply a sell fill and return the remaining position volume."""
    existing = positions.get(vt_symbol)
    if existing is None:
        return 0.0

    old_volume = float(existing.get("volume", 0.0) or 0.0)
    remaining_volume = max(old_volume - volume, 0.0)

    if remaining_volume <= 0:
        positions.pop(vt_symbol, None)
        return 0.0

    existing["volume"] = remaining_volume
    existing["last_price"] = price
    existing["market_value"] = remaining_volume * price
    existing["last_trade_date"] = execution_date
    return remaining_volume


def _finalize_positions(
    positions: dict[str, dict[str, Any]],
    market_snapshot: dict[str, dict[str, Any]],
    total_equity: float,
) -> list[dict[str, Any]]:
    """Build the persisted end-of-open positions snapshot."""
    finalized: list[dict[str, Any]] = []
    for vt_symbol, position in sorted(positions.items()):
        volume = float(position.get("volume", 0.0) or 0.0)
        if volume <= 0:
            continue

        snapshot = market_snapshot.get(vt_symbol)
        last_price = _position_reference_price(position, snapshot)
        market_value = volume * last_price
        weight = market_value / total_equity if total_equity > 0 else 0.0
        finalized.append(
            {
                "vt_symbol": vt_symbol,
                "ts_code": position.get("ts_code") or vt_symbol_to_ts_code(vt_symbol),
                "volume": volume,
                "avg_price": float(position.get("avg_price", 0.0) or 0.0),
                "last_price": last_price,
                "market_value": market_value,
                "weight": weight,
                "last_trade_date": position.get("last_trade_date"),
            }
        )
    return finalized


def _simulate_execution(
    state: dict[str, Any],
    order_plan_df: pl.DataFrame,
    market_snapshot: dict[str, dict[str, Any]],
    *,
    buy_commission_rate: float,
    sell_commission_rate: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Simulate open-auction execution under Phase 4 conservative trading rules."""
    strategy = dict(state.get("strategy") or {})
    account = dict(state.get("account") or {})
    positions: dict[str, dict[str, Any]] = {
        position["vt_symbol"]: deepcopy(position)
        for position in list(state.get("positions") or [])
        if position.get("vt_symbol")
    }

    cash: float = float(account.get("cash", 0.0) or 0.0)
    initial_capital: float = float(account.get("initial_capital", 0.0) or 0.0)
    cash_ratio: float = float(strategy.get("cash_ratio", 0.98))
    min_volume: int = int(strategy.get("min_volume", 100))

    execution_date: str = _date_to_str(order_plan_df["date"][0])
    observation_date: str = (
        _date_to_str(order_plan_df["observation_date"][0])
        if "observation_date" in order_plan_df.columns
        else execution_date
    )

    target_rows: list[dict[str, Any]] = (
        order_plan_df
        .filter(pl.col("target_weight") > 0)
        .sort(["rank", "vt_symbol"], nulls_last=True)
        .to_dicts()
    )
    target_symbols: set[str] = {row["vt_symbol"] for row in target_rows}

    starting_equity: float = cash
    for vt_symbol, position in positions.items():
        starting_equity += float(position.get("volume", 0.0) or 0.0) * _position_reference_price(
            position,
            market_snapshot.get(vt_symbol),
        )

    fill_rows: list[dict[str, Any]] = []
    locked_symbols: set[str] = set()
    blocked_new_rows: list[tuple[dict[str, Any], str]] = []
    allocation_rows: list[dict[str, Any]] = []

    for vt_symbol in sorted(set(positions).difference(target_symbols)):
        position = positions[vt_symbol]
        ts_code = position.get("ts_code") or vt_symbol_to_ts_code(vt_symbol)
        current_volume = float(position.get("volume", 0.0) or 0.0)
        snapshot = market_snapshot.get(vt_symbol)

        if snapshot is None:
            locked_symbols.add(vt_symbol)
            fill_rows.append(
                _fill_row(
                    date=execution_date,
                    observation_date=observation_date,
                    vt_symbol=vt_symbol,
                    ts_code=ts_code,
                    side="SELL",
                    status="SKIPPED",
                    reason="sell_suspended",
                    plan_action="SELL",
                    reference_action="SELL",
                    requested_volume=current_volume,
                    filled_volume=0.0,
                    remaining_volume=current_volume,
                    price=None,
                    turnover=0.0,
                    commission=0.0,
                    current_volume_before=current_volume,
                    current_volume_after=current_volume,
                    target_volume=0.0,
                )
            )
            continue

        if _is_limit_down(snapshot):
            locked_symbols.add(vt_symbol)
            fill_rows.append(
                _fill_row(
                    date=execution_date,
                    observation_date=observation_date,
                    vt_symbol=vt_symbol,
                    ts_code=ts_code,
                    side="SELL",
                    status="SKIPPED",
                    reason="sell_limit_down",
                    plan_action="SELL",
                    reference_action="SELL",
                    requested_volume=current_volume,
                    filled_volume=0.0,
                    remaining_volume=current_volume,
                    price=float(snapshot["open"]),
                    turnover=0.0,
                    commission=0.0,
                    current_volume_before=current_volume,
                    current_volume_after=current_volume,
                    target_volume=0.0,
                )
            )
            continue

        price = float(snapshot["open"])
        turnover = current_volume * price
        commission = turnover * sell_commission_rate
        cash += turnover - commission
        _sell_position(
            positions,
            vt_symbol=vt_symbol,
            volume=current_volume,
            price=price,
            execution_date=execution_date,
        )
        fill_rows.append(
            _fill_row(
                date=execution_date,
                observation_date=observation_date,
                vt_symbol=vt_symbol,
                ts_code=ts_code,
                side="SELL",
                status="FILLED",
                reason="filled",
                plan_action="SELL",
                reference_action="SELL",
                requested_volume=current_volume,
                filled_volume=current_volume,
                remaining_volume=0.0,
                price=price,
                turnover=turnover,
                commission=commission,
                current_volume_before=current_volume,
                current_volume_after=0.0,
                target_volume=0.0,
            )
        )

    for row in target_rows:
        vt_symbol = row["vt_symbol"]
        snapshot = market_snapshot.get(vt_symbol)
        current_position = positions.get(vt_symbol)

        if current_position is not None:
            if snapshot is None:
                locked_symbols.add(vt_symbol)
            else:
                allocation_rows.append(row)
            continue

        if snapshot is None:
            blocked_new_rows.append((row, "buy_suspended"))
            continue

        if _is_limit_up(snapshot):
            blocked_new_rows.append((row, "buy_limit_up"))
            continue

        allocation_rows.append(row)

    locked_value: float = 0.0
    for vt_symbol in locked_symbols:
        position = positions.get(vt_symbol)
        if position is None:
            continue
        locked_value += float(position.get("volume", 0.0) or 0.0) * _position_reference_price(
            position,
            market_snapshot.get(vt_symbol),
        )

    allocation_count: int = len(allocation_rows)
    target_value: float = 0.0
    if allocation_count > 0:
        target_value = max(starting_equity * cash_ratio - locked_value, 0.0) / allocation_count

    computed_targets: list[dict[str, Any]] = []
    for row in allocation_rows:
        vt_symbol = row["vt_symbol"]
        snapshot = market_snapshot[vt_symbol]
        price = float(snapshot["open"])
        current_volume = float(positions.get(vt_symbol, {}).get("volume", 0.0) or 0.0)
        target_volume = floor_to_lot(target_value / price, min_volume)
        computed_targets.append(
            {
                **row,
                "price": price,
                "current_volume": current_volume,
                "target_volume": target_volume,
            }
        )

    for item in computed_targets:
        vt_symbol = item["vt_symbol"]
        ts_code = item.get("ts_code") or vt_symbol_to_ts_code(vt_symbol)
        snapshot = market_snapshot.get(vt_symbol)
        current_volume = float(positions.get(vt_symbol, {}).get("volume", 0.0) or 0.0)
        target_volume = float(item["target_volume"])
        sell_volume = current_volume - target_volume

        if sell_volume <= 0:
            continue

        if snapshot is None:
            fill_rows.append(
                _fill_row(
                    date=execution_date,
                    observation_date=observation_date,
                    vt_symbol=vt_symbol,
                    ts_code=ts_code,
                    side="SELL",
                    status="SKIPPED",
                    reason="sell_suspended",
                    plan_action=item.get("plan_action"),
                    reference_action=item.get("reference_action"),
                    rank=item.get("rank"),
                    target_weight=float(item.get("target_weight", 0.0) or 0.0),
                    requested_volume=sell_volume,
                    filled_volume=0.0,
                    remaining_volume=sell_volume,
                    price=None,
                    turnover=0.0,
                    commission=0.0,
                    current_volume_before=current_volume,
                    current_volume_after=current_volume,
                    target_volume=target_volume,
                )
            )
            continue

        if _is_limit_down(snapshot):
            fill_rows.append(
                _fill_row(
                    date=execution_date,
                    observation_date=observation_date,
                    vt_symbol=vt_symbol,
                    ts_code=ts_code,
                    side="SELL",
                    status="SKIPPED",
                    reason="sell_limit_down",
                    plan_action=item.get("plan_action"),
                    reference_action=item.get("reference_action"),
                    rank=item.get("rank"),
                    target_weight=float(item.get("target_weight", 0.0) or 0.0),
                    requested_volume=sell_volume,
                    filled_volume=0.0,
                    remaining_volume=sell_volume,
                    price=float(snapshot["open"]),
                    turnover=0.0,
                    commission=0.0,
                    current_volume_before=current_volume,
                    current_volume_after=current_volume,
                    target_volume=target_volume,
                )
            )
            continue

        price = float(snapshot["open"])
        turnover = sell_volume * price
        commission = turnover * sell_commission_rate
        cash += turnover - commission
        remaining_volume = _sell_position(
            positions,
            vt_symbol=vt_symbol,
            volume=sell_volume,
            price=price,
            execution_date=execution_date,
        )
        fill_rows.append(
            _fill_row(
                date=execution_date,
                observation_date=observation_date,
                vt_symbol=vt_symbol,
                ts_code=ts_code,
                side="SELL",
                status="FILLED",
                reason="filled",
                plan_action=item.get("plan_action"),
                reference_action=item.get("reference_action"),
                rank=item.get("rank"),
                target_weight=float(item.get("target_weight", 0.0) or 0.0),
                requested_volume=sell_volume,
                filled_volume=sell_volume,
                remaining_volume=0.0,
                price=price,
                turnover=turnover,
                commission=commission,
                current_volume_before=current_volume,
                current_volume_after=remaining_volume,
                target_volume=target_volume,
            )
        )

    for row, reason in blocked_new_rows:
        fill_rows.append(
            _fill_row(
                date=execution_date,
                observation_date=observation_date,
                vt_symbol=row["vt_symbol"],
                ts_code=row.get("ts_code") or vt_symbol_to_ts_code(row["vt_symbol"]),
                side="BUY",
                status="SKIPPED",
                reason=reason,
                plan_action=row.get("plan_action"),
                reference_action=row.get("reference_action"),
                rank=row.get("rank"),
                target_weight=float(row.get("target_weight", 0.0) or 0.0),
                requested_volume=None,
                filled_volume=0.0,
                remaining_volume=None,
                price=float(market_snapshot[row["vt_symbol"]]["open"]) if row["vt_symbol"] in market_snapshot else None,
                turnover=0.0,
                commission=0.0,
                current_volume_before=0.0,
                current_volume_after=0.0,
                target_volume=None,
            )
        )

    for item in computed_targets:
        vt_symbol = item["vt_symbol"]
        ts_code = item.get("ts_code") or vt_symbol_to_ts_code(vt_symbol)
        snapshot = market_snapshot.get(vt_symbol)
        current_volume = float(positions.get(vt_symbol, {}).get("volume", 0.0) or 0.0)
        target_volume = float(item["target_volume"])
        buy_volume = target_volume - current_volume

        if buy_volume <= 0:
            if current_volume == 0 and target_volume == 0:
                fill_rows.append(
                    _fill_row(
                        date=execution_date,
                        observation_date=observation_date,
                        vt_symbol=vt_symbol,
                        ts_code=ts_code,
                        side="BUY",
                        status="SKIPPED",
                        reason="target_volume_zero",
                        plan_action=item.get("plan_action"),
                        reference_action=item.get("reference_action"),
                        rank=item.get("rank"),
                        target_weight=float(item.get("target_weight", 0.0) or 0.0),
                        requested_volume=0.0,
                        filled_volume=0.0,
                        remaining_volume=0.0,
                        price=float(snapshot["open"]) if snapshot is not None else None,
                        turnover=0.0,
                        commission=0.0,
                        current_volume_before=0.0,
                        current_volume_after=0.0,
                        target_volume=0.0,
                    )
                )
            continue

        if snapshot is None:
            fill_rows.append(
                _fill_row(
                    date=execution_date,
                    observation_date=observation_date,
                    vt_symbol=vt_symbol,
                    ts_code=ts_code,
                    side="BUY",
                    status="SKIPPED",
                    reason="buy_suspended",
                    plan_action=item.get("plan_action"),
                    reference_action=item.get("reference_action"),
                    rank=item.get("rank"),
                    target_weight=float(item.get("target_weight", 0.0) or 0.0),
                    requested_volume=buy_volume,
                    filled_volume=0.0,
                    remaining_volume=buy_volume,
                    price=None,
                    turnover=0.0,
                    commission=0.0,
                    current_volume_before=current_volume,
                    current_volume_after=current_volume,
                    target_volume=target_volume,
                )
            )
            continue

        if _is_limit_up(snapshot):
            fill_rows.append(
                _fill_row(
                    date=execution_date,
                    observation_date=observation_date,
                    vt_symbol=vt_symbol,
                    ts_code=ts_code,
                    side="BUY",
                    status="SKIPPED",
                    reason="buy_limit_up",
                    plan_action=item.get("plan_action"),
                    reference_action=item.get("reference_action"),
                    rank=item.get("rank"),
                    target_weight=float(item.get("target_weight", 0.0) or 0.0),
                    requested_volume=buy_volume,
                    filled_volume=0.0,
                    remaining_volume=buy_volume,
                    price=float(snapshot["open"]),
                    turnover=0.0,
                    commission=0.0,
                    current_volume_before=current_volume,
                    current_volume_after=current_volume,
                    target_volume=target_volume,
                )
            )
            continue

        price = float(snapshot["open"])
        max_affordable = floor_to_lot(
            cash / (price * (1 + buy_commission_rate)),
            min_volume,
        )
        filled_volume = min(buy_volume, max_affordable)

        if filled_volume <= 0:
            fill_rows.append(
                _fill_row(
                    date=execution_date,
                    observation_date=observation_date,
                    vt_symbol=vt_symbol,
                    ts_code=ts_code,
                    side="BUY",
                    status="SKIPPED",
                    reason="insufficient_cash",
                    plan_action=item.get("plan_action"),
                    reference_action=item.get("reference_action"),
                    rank=item.get("rank"),
                    target_weight=float(item.get("target_weight", 0.0) or 0.0),
                    requested_volume=buy_volume,
                    filled_volume=0.0,
                    remaining_volume=buy_volume,
                    price=price,
                    turnover=0.0,
                    commission=0.0,
                    current_volume_before=current_volume,
                    current_volume_after=current_volume,
                    target_volume=target_volume,
                )
            )
            continue

        turnover = filled_volume * price
        commission = turnover * buy_commission_rate
        cash -= turnover + commission
        _buy_position(
            positions,
            vt_symbol=vt_symbol,
            ts_code=ts_code,
            price=price,
            volume=filled_volume,
            execution_date=execution_date,
        )
        fill_rows.append(
            _fill_row(
                date=execution_date,
                observation_date=observation_date,
                vt_symbol=vt_symbol,
                ts_code=ts_code,
                side="BUY",
                status="FILLED" if filled_volume == buy_volume else "PARTIAL",
                reason="filled" if filled_volume == buy_volume else "insufficient_cash",
                plan_action=item.get("plan_action"),
                reference_action=item.get("reference_action"),
                rank=item.get("rank"),
                target_weight=float(item.get("target_weight", 0.0) or 0.0),
                requested_volume=buy_volume,
                filled_volume=filled_volume,
                remaining_volume=max(buy_volume - filled_volume, 0.0),
                price=price,
                turnover=turnover,
                commission=commission,
                current_volume_before=current_volume,
                current_volume_after=float(positions[vt_symbol]["volume"]),
                target_volume=target_volume,
            )
        )

    holding_value = 0.0
    for vt_symbol, position in positions.items():
        holding_value += float(position.get("volume", 0.0) or 0.0) * _position_reference_price(
            position,
            market_snapshot.get(vt_symbol),
        )

    total_equity = cash + holding_value
    finalized_positions = _finalize_positions(positions, market_snapshot, total_equity)

    trade_rows = [row for row in fill_rows if row["status"] in {"FILLED", "PARTIAL"}]
    summary = {
        "status": "executed",
        "execution_date": execution_date,
        "observation_date": observation_date,
        "target_count": len(target_symbols),
        "trade_count": len(trade_rows),
        "filled_buy_count": sum(1 for row in trade_rows if row["side"] == "BUY"),
        "filled_sell_count": sum(1 for row in trade_rows if row["side"] == "SELL"),
        "skipped_buy_count": sum(1 for row in fill_rows if row["side"] == "BUY" and row["status"] == "SKIPPED"),
        "skipped_sell_count": sum(1 for row in fill_rows if row["side"] == "SELL" and row["status"] == "SKIPPED"),
        "total_turnover": sum(float(row["turnover"] or 0.0) for row in trade_rows),
        "total_commission": sum(float(row["commission"] or 0.0) for row in trade_rows),
        "cash": cash,
        "holding_value": holding_value,
        "total_equity": total_equity,
        "nav": total_equity / initial_capital if initial_capital else 0.0,
        "position_count": len(finalized_positions),
        "executed_at": now_iso(),
    }
    return fill_rows, finalized_positions, summary


def execute_paper_trade(
    *,
    paper_root: Path,
    signal_name: str,
    stock_path: Path,
    execution_date: str,
    state_path: Path | None,
    order_plan_path: Path | None,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
    buy_commission_rate: float,
    sell_commission_rate: float,
) -> dict[str, Any]:
    """Execute the prepared order plan and persist fills, positions, account, and state."""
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
    resolved_order_plan_path = _load_order_plan_path(state, order_plan_path)
    resolved_execution_date = _execution_date_from_inputs(state, execution_date)
    order_plan_df = load_order_plan_slice(
        resolved_order_plan_path,
        execution_date=resolved_execution_date or None,
    )
    resolved_execution_date = _date_to_str(order_plan_df["date"][0])

    symbols: set[str] = set(order_plan_df["vt_symbol"].to_list())
    symbols.update(
        position["vt_symbol"]
        for position in list(state.get("positions") or [])
        if position.get("vt_symbol")
    )
    market_snapshot = load_daily_market_snapshot(
        stock_path=stock_path,
        vt_symbols=sorted(symbols),
        trade_date=resolved_execution_date,
    )

    fill_rows, positions, summary = _simulate_execution(
        state,
        order_plan_df,
        market_snapshot,
        buy_commission_rate=buy_commission_rate,
        sell_commission_rate=sell_commission_rate,
    )

    fills_df = _empty_frame(FILL_COLUMNS) if not fill_rows else pl.DataFrame(fill_rows).select(FILL_COLUMNS)
    positions_df = _empty_frame(POSITION_COLUMNS) if not positions else pl.DataFrame(positions).select(POSITION_COLUMNS)

    fills_path: Path = paper_dirs["fills"] / f"{resolved_execution_date}_fills.csv"
    positions_path: Path = paper_dirs["positions"] / f"{resolved_execution_date}_positions.csv"
    account_path: Path = paper_dirs["account"] / f"{resolved_execution_date}_account.json"

    fills_df.write_csv(fills_path)
    positions_df.write_csv(positions_path)
    with open(account_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    next_state = deepcopy(state)
    next_state["as_of_date"] = resolved_execution_date
    next_state["account"] = {
        "initial_capital": float(state["account"]["initial_capital"]),
        "cash": float(summary["cash"]),
        "holding_value": float(summary["holding_value"]),
        "total_equity": float(summary["total_equity"]),
        "nav": float(summary["nav"]),
    }
    next_state["positions"] = positions
    next_state["pending_plan"] = {
        **dict(next_state.get("pending_plan") or {}),
        "status": "executed",
        "execution_date": resolved_execution_date,
        "order_plan_path": str(resolved_order_plan_path),
        "fills_path": str(fills_path),
        "positions_path": str(positions_path),
        "account_path": str(account_path),
        "execution_summary": summary,
        "executed_at": now_iso(),
    }
    next_state["last_files"] = {
        **dict(next_state.get("last_files") or {}),
        "latest_order_plan": str(resolved_order_plan_path),
        "latest_fills": str(fills_path),
        "latest_positions": str(positions_path),
        "latest_account": str(account_path),
    }
    save_state(resolved_state_path, next_state)

    return {
        "state_path": resolved_state_path,
        "fills_path": fills_path,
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
    result = execute_paper_trade(
        paper_root=Path(strategy_config["paper_root"]),
        signal_name=str(strategy_config["signal_name"]),
        stock_path=args.stock_path,
        execution_date=args.execution_date,
        state_path=args.state_path,
        order_plan_path=args.order_plan,
        initial_capital=args.initial_capital,
        top_n=args.top_n,
        cash_ratio=args.cash_ratio,
        min_volume=args.min_volume,
        buy_commission_rate=args.buy_commission_rate,
        sell_commission_rate=args.sell_commission_rate,
    )

    summary = result["summary"]
    print(f"[execute] execution date: {summary['execution_date']}")
    print(
        "[execute] fills: "
        f"buy={summary['filled_buy_count']} "
        f"sell={summary['filled_sell_count']} "
        f"skip_buy={summary['skipped_buy_count']} "
        f"skip_sell={summary['skipped_sell_count']}"
    )
    print(
        "[execute] account: "
        f"cash={summary['cash']:.2f} "
        f"holding={summary['holding_value']:.2f} "
        f"equity={summary['total_equity']:.2f} "
        f"nav={summary['nav']:.6f}"
    )
    print(f"[save] fills:     {result['fills_path']}")
    print(f"[save] positions: {result['positions_path']}")
    print(f"[save] account:   {result['account_path']}")
    print(f"[save] state:     {result['state_path']}")


if __name__ == "__main__":
    main()
