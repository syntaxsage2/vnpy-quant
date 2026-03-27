"""
Shared helpers for Phase 5 paper-trading scripts.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from scripts.paper_trade_config import DEFAULT_STRATEGY, get_strategy_config


ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DEFAULT_PAPER_ROOT: Path = Path(get_strategy_config(DEFAULT_STRATEGY)["paper_root"])
STATE_SCHEMA_VERSION: int = 1


def now_iso() -> str:
    """Return current local timestamp in ISO format."""
    return datetime.now().isoformat(timespec="seconds")


def ensure_paper_dirs(paper_root: Path) -> dict[str, Path]:
    """Create the default Phase 5 output directories."""
    paths: dict[str, Path] = {
        "root": paper_root,
        "state": paper_root / "state",
        "account": paper_root / "account",
        "positions": paper_root / "positions",
        "orders": paper_root / "orders",
        "fills": paper_root / "fills",
        "journal": paper_root / "journal",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def build_default_state(
    *,
    signal_name: str,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
    state_date: str | None = None,
) -> dict[str, Any]:
    """Build the default latest_state.json payload."""
    capital: float = float(initial_capital)
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "updated_at": now_iso(),
        "as_of_date": state_date,
        "strategy": {
            "signal_name": signal_name,
            "top_n": int(top_n),
            "cash_ratio": float(cash_ratio),
            "min_volume": int(min_volume),
        },
        "account": {
            "initial_capital": capital,
            "cash": capital,
            "holding_value": 0.0,
            "total_equity": capital,
            "nav": 1.0,
        },
        "positions": [],
        "pending_plan": None,
        "last_files": {},
    }


def _position_market_value(position: dict[str, Any]) -> float:
    """Estimate current market value for a stored position row."""
    market_value = position.get("market_value")
    if market_value is not None:
        return float(market_value)

    volume: float = float(position.get("volume", 0.0) or 0.0)
    last_price = position.get("last_price")
    if last_price is not None:
        return volume * float(last_price)

    avg_price = position.get("avg_price")
    if avg_price is not None:
        return volume * float(avg_price)

    return 0.0


def _normalize_positions(positions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize stored position rows into a stable JSON shape."""
    normalized: list[dict[str, Any]] = []
    for raw in positions:
        position = dict(raw)
        volume: float = float(position.get("volume", 0.0) or 0.0)
        if volume <= 0:
            continue

        normalized.append(
            {
                "vt_symbol": str(position.get("vt_symbol", "")),
                "ts_code": position.get("ts_code"),
                "volume": volume,
                "avg_price": float(position.get("avg_price", 0.0) or 0.0),
                "last_price": float(position.get("last_price", 0.0) or 0.0),
                "market_value": _position_market_value(position),
                "weight": float(position.get("weight", 0.0) or 0.0),
                "last_trade_date": position.get("last_trade_date"),
            }
        )

    normalized.sort(key=lambda row: row["vt_symbol"])
    return normalized


def normalize_state(
    state: dict[str, Any],
    *,
    signal_name: str,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
) -> dict[str, Any]:
    """Backfill missing keys and normalize scalar types in state payloads."""
    baseline: dict[str, Any] = build_default_state(
        signal_name=signal_name,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )
    merged: dict[str, Any] = deepcopy(baseline)
    merged.update(state)

    strategy: dict[str, Any] = dict(merged.get("strategy") or {})
    merged["strategy"] = {
        "signal_name": str(strategy.get("signal_name") or signal_name),
        "top_n": int(strategy.get("top_n", top_n)),
        "cash_ratio": float(strategy.get("cash_ratio", cash_ratio)),
        "min_volume": int(strategy.get("min_volume", min_volume)),
    }

    account: dict[str, Any] = dict(merged.get("account") or {})
    initial = float(account.get("initial_capital", initial_capital))
    cash = float(account.get("cash", initial))
    holding_value = float(account.get("holding_value", 0.0))
    total_equity = float(account.get("total_equity", cash + holding_value))
    nav = float(account.get("nav", total_equity / initial if initial else 0.0))
    merged["account"] = {
        "initial_capital": initial,
        "cash": cash,
        "holding_value": holding_value,
        "total_equity": total_equity,
        "nav": nav,
    }

    merged["schema_version"] = int(merged.get("schema_version", STATE_SCHEMA_VERSION))
    merged["positions"] = _normalize_positions(list(merged.get("positions") or []))
    merged["pending_plan"] = merged.get("pending_plan")
    merged["last_files"] = dict(merged.get("last_files") or {})
    merged["updated_at"] = str(merged.get("updated_at") or now_iso())
    merged["as_of_date"] = merged.get("as_of_date")
    return merged


def load_state(
    state_path: Path,
    *,
    signal_name: str,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
) -> dict[str, Any]:
    """Load latest_state.json or initialize a default payload."""
    if not state_path.exists():
        return build_default_state(
            signal_name=signal_name,
            initial_capital=initial_capital,
            top_n=top_n,
            cash_ratio=cash_ratio,
            min_volume=min_volume,
        )

    with open(state_path, encoding="utf-8") as f:
        raw_state = json.load(f)

    return normalize_state(
        raw_state,
        signal_name=signal_name,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    """Persist latest_state.json with an updated timestamp."""
    payload: dict[str, Any] = deepcopy(state)
    payload["updated_at"] = now_iso()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _to_date(value: Any) -> date:
    """Convert supported values into date objects."""
    if isinstance(value, date):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        return datetime.strptime(value, "%Y-%m-%d").date()
    raise TypeError(f"Unsupported date value: {value!r}")


def vt_symbol_to_ts_code(vt_symbol: str) -> str:
    """Map vn.py vt_symbol back to Tushare code format."""
    if vt_symbol.endswith(".SSE"):
        return vt_symbol[:-4] + ".SH"
    if vt_symbol.endswith(".SZSE"):
        return vt_symbol[:-5] + ".SZ"
    if vt_symbol.endswith(".BSE"):
        return vt_symbol[:-4] + ".BJ"
    raise ValueError(f"Unsupported vt_symbol suffix: {vt_symbol}")


def floor_to_lot(volume: float, min_volume: int) -> float:
    """Round volume down to the nearest tradable lot size."""
    if min_volume <= 0:
        raise ValueError("min_volume must be positive.")
    if volume <= 0:
        return 0.0
    return float(math.floor(volume / min_volume) * min_volume)


def load_daily_market_snapshot(
    stock_path: Path,
    vt_symbols: list[str],
    trade_date: str,
) -> dict[str, dict[str, Any]]:
    """Load daily open/close/limit rows for the requested symbols on a given trade date."""
    if not vt_symbols:
        return {}
    if not stock_path.exists():
        raise FileNotFoundError(f"Stock parquet not found: {stock_path}")

    trade_day = datetime.strptime(trade_date, "%Y-%m-%d").date()
    ts_codes: list[str] = [vt_symbol_to_ts_code(vt_symbol) for vt_symbol in vt_symbols]
    ts_to_vt: dict[str, str] = {
        vt_symbol_to_ts_code(vt_symbol): vt_symbol
        for vt_symbol in vt_symbols
    }

    df: pl.DataFrame = (
        pl.scan_parquet(stock_path)
        .filter(pl.col("ts_code").is_in(ts_codes))
        .filter(pl.col("trade_date").cast(pl.Date) == trade_day)
        .select(["ts_code", "trade_date", "open", "close", "up_limit", "down_limit"])
        .collect()
    )

    snapshot: dict[str, dict[str, Any]] = {}
    for row in df.iter_rows(named=True):
        vt_symbol = ts_to_vt[row["ts_code"]]
        trade_value = row["trade_date"]
        if hasattr(trade_value, "date"):
            trade_value = trade_value.date()

        snapshot[vt_symbol] = {
            "ts_code": row["ts_code"],
            "trade_date": trade_value.isoformat() if hasattr(trade_value, "isoformat") else str(trade_value),
            "open": float(row["open"]) if row["open"] is not None else 0.0,
            "close": float(row["close"]) if row["close"] is not None else 0.0,
            "up_limit": float(row["up_limit"]) if row["up_limit"] is not None else 0.0,
            "down_limit": float(row["down_limit"]) if row["down_limit"] is not None else 0.0,
        }
    return snapshot


def load_rebalance_slice(rebalance_csv: Path, execution_date: str | None = None) -> pl.DataFrame:
    """Load a single execution-date slice from the rebalance CSV."""
    if not rebalance_csv.exists():
        raise FileNotFoundError(f"Rebalance CSV not found: {rebalance_csv}")

    df: pl.DataFrame = pl.read_csv(rebalance_csv, try_parse_dates=True)
    required_columns: set[str] = {"date", "vt_symbol", "target_weight"}
    missing_columns: set[str] = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Rebalance CSV missing columns: {sorted(missing_columns)}")

    if df["date"].dtype != pl.Date:
        df = df.with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
    if "observation_date" in df.columns and df["observation_date"].dtype != pl.Date:
        df = df.with_columns(pl.col("observation_date").str.to_date("%Y-%m-%d"))

    target_date: date
    if execution_date:
        target_date = _to_date(execution_date)
    else:
        latest_value = df["date"].max()
        if latest_value is None:
            raise ValueError(f"Rebalance CSV is empty: {rebalance_csv}")
        target_date = _to_date(latest_value)

    sliced: pl.DataFrame = df.filter(pl.col("date") == target_date)
    if sliced.is_empty():
        raise ValueError(f"No rebalance rows found for execution date {target_date}")

    return sliced.sort(["date", "action", "rank"], nulls_last=True)


def load_order_plan_slice(order_plan_csv: Path, execution_date: str | None = None) -> pl.DataFrame:
    """Load a single execution-date slice from the prepared order-plan CSV."""
    if not order_plan_csv.exists():
        raise FileNotFoundError(f"Order plan CSV not found: {order_plan_csv}")

    df: pl.DataFrame = pl.read_csv(order_plan_csv, try_parse_dates=True)
    required_columns: set[str] = {"date", "vt_symbol", "plan_action", "target_weight"}
    missing_columns: set[str] = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Order plan CSV missing columns: {sorted(missing_columns)}")

    if df["date"].dtype != pl.Date:
        df = df.with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
    if "observation_date" in df.columns and df["observation_date"].dtype != pl.Date:
        df = df.with_columns(pl.col("observation_date").str.to_date("%Y-%m-%d"))

    target_date: date
    if execution_date:
        target_date = _to_date(execution_date)
    else:
        latest_value = df["date"].max()
        if latest_value is None:
            raise ValueError(f"Order plan CSV is empty: {order_plan_csv}")
        target_date = _to_date(latest_value)

    sliced: pl.DataFrame = df.filter(pl.col("date") == target_date)
    if sliced.is_empty():
        raise ValueError(f"No order-plan rows found for execution date {target_date}")

    return sliced.sort(["date", "plan_action", "rank"], nulls_last=True)


def build_order_plan(
    state: dict[str, Any],
    target_df: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Compare current paper positions with target rows and build an order plan."""
    if target_df.is_empty():
        raise ValueError("Target rebalance slice is empty.")

    execution_date: date = _to_date(target_df["date"][0])
    if "observation_date" in target_df.columns and target_df["observation_date"][0] is not None:
        observation_date: date = _to_date(target_df["observation_date"][0])
    else:
        observation_date = execution_date

    target_only_df: pl.DataFrame = target_df.filter(pl.col("target_weight") > 0)
    if target_only_df.is_empty():
        raise ValueError("No positive target weights found in the rebalance slice.")

    current_positions: list[dict[str, Any]] = list(state.get("positions") or [])
    current_map: dict[str, dict[str, Any]] = {
        position["vt_symbol"]: position
        for position in current_positions
        if position.get("vt_symbol")
    }

    account: dict[str, Any] = dict(state.get("account") or {})
    total_equity: float = float(account.get("total_equity", 0.0) or 0.0)
    if total_equity <= 0:
        total_equity = float(account.get("cash", 0.0) or 0.0)
    if total_equity <= 0:
        total_equity = float(account.get("initial_capital", 0.0) or 0.0)

    plan_rows: list[dict[str, Any]] = []

    for row in target_only_df.iter_rows(named=True):
        vt_symbol: str = row["vt_symbol"]
        current_position: dict[str, Any] | None = current_map.pop(vt_symbol, None)
        current_volume: float = 0.0
        current_market_value: float = 0.0
        current_weight: float = 0.0
        current_avg_price: float = 0.0

        if current_position is not None:
            current_volume = float(current_position.get("volume", 0.0) or 0.0)
            current_market_value = _position_market_value(current_position)
            current_avg_price = float(current_position.get("avg_price", 0.0) or 0.0)
            if total_equity > 0:
                current_weight = current_market_value / total_equity

        plan_rows.append(
            {
                "date": execution_date,
                "observation_date": observation_date,
                "ts_code": row.get("ts_code") or (current_position or {}).get("ts_code"),
                "vt_symbol": vt_symbol,
                "score": row.get("score"),
                "rank": row.get("rank"),
                "target_weight": float(row.get("target_weight", 0.0) or 0.0),
                "plan_action": "HOLD" if current_volume > 0 else "BUY",
                "reference_action": row.get("action"),
                "current_volume": current_volume,
                "current_avg_price": current_avg_price,
                "current_market_value": current_market_value,
                "current_weight": current_weight,
                "in_current_portfolio": current_volume > 0,
                "in_target_portfolio": True,
            }
        )

    for vt_symbol, current_position in current_map.items():
        current_volume = float(current_position.get("volume", 0.0) or 0.0)
        current_market_value = _position_market_value(current_position)
        current_weight = current_market_value / total_equity if total_equity > 0 else 0.0
        plan_rows.append(
            {
                "date": execution_date,
                "observation_date": observation_date,
                "ts_code": current_position.get("ts_code"),
                "vt_symbol": vt_symbol,
                "score": None,
                "rank": None,
                "target_weight": 0.0,
                "plan_action": "SELL",
                "reference_action": "SELL",
                "current_volume": current_volume,
                "current_avg_price": float(current_position.get("avg_price", 0.0) or 0.0),
                "current_market_value": current_market_value,
                "current_weight": current_weight,
                "in_current_portfolio": True,
                "in_target_portfolio": False,
            }
        )

    plan_df: pl.DataFrame = pl.DataFrame(plan_rows).with_columns(
        pl.when(pl.col("plan_action") == "SELL")
        .then(pl.lit(0))
        .when(pl.col("plan_action") == "BUY")
        .then(pl.lit(1))
        .otherwise(pl.lit(2))
        .alias("_action_order"),
        pl.col("rank").fill_null(999999).alias("_rank_order"),
    ).sort(["_action_order", "_rank_order", "vt_symbol"]).drop(["_action_order", "_rank_order"])

    target_symbols: set[str] = set(target_only_df["vt_symbol"].to_list())
    current_symbols: set[str] = {
        position["vt_symbol"]
        for position in current_positions
        if position.get("vt_symbol")
    }

    summary: dict[str, Any] = {
        "execution_date": execution_date.isoformat(),
        "observation_date": observation_date.isoformat(),
        "signal_name": state["strategy"]["signal_name"],
        "target_count": len(target_symbols),
        "current_position_count": len(current_symbols),
        "planned_buy_count": int(plan_df.filter(pl.col("plan_action") == "BUY").height),
        "planned_sell_count": int(plan_df.filter(pl.col("plan_action") == "SELL").height),
        "planned_hold_count": int(plan_df.filter(pl.col("plan_action") == "HOLD").height),
        "estimated_cash": float(account.get("cash", 0.0) or 0.0),
        "estimated_total_equity": total_equity,
    }
    return plan_df, summary


def attach_pending_plan(
    state: dict[str, Any],
    *,
    summary: dict[str, Any],
    order_plan_path: Path,
    rebalance_csv: Path,
) -> dict[str, Any]:
    """Update state with the latest prepared plan metadata."""
    next_state: dict[str, Any] = deepcopy(state)
    next_state["pending_plan"] = {
        "status": "prepared",
        **summary,
        "order_plan_path": str(order_plan_path),
        "rebalance_csv": str(rebalance_csv),
        "prepared_at": now_iso(),
    }
    next_state["last_files"] = {
        **dict(next_state.get("last_files") or {}),
        "latest_order_plan": str(order_plan_path),
    }
    return next_state
