from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import polars as pl

from scripts.paper_trade_mark_to_market import mark_to_market


def make_local_test_dir(label: str) -> Path:
    """Create a workspace-local directory to avoid Windows temp permission issues."""
    root = Path.cwd() / ".paper_trade_test_runs"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{label}_{uuid4().hex}"
    path.mkdir()
    return path


def write_state(path: Path, payload: dict) -> None:
    """Persist a JSON state payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_stock_snapshot(path: Path, rows: list[dict]) -> None:
    """Write a minimal stock_daily-compatible parquet for tests."""
    pl.DataFrame(rows).with_columns(
        pl.col("trade_date").str.to_date("%Y-%m-%d")
    ).write_parquet(path)


def test_mark_to_market_updates_close_value_and_state() -> None:
    """Close-price valuation should update positions, account, and pending-plan status."""
    temp_dir = make_local_test_dir("mark_to_market")
    paper_root = temp_dir / "paper_trading"
    state_path = paper_root / "state" / "latest_state.json"
    stock_path = temp_dir / "stock_daily.parquet"

    write_state(
        state_path,
        {
            "schema_version": 1,
            "updated_at": "2025-01-03T09:31:00",
            "as_of_date": "2025-01-03",
            "strategy": {
                "signal_name": "demo_signal",
                "top_n": 1,
                "cash_ratio": 1.0,
                "min_volume": 1,
            },
            "account": {
                "initial_capital": 1_000.0,
                "cash": 100.0,
                "holding_value": 900.0,
                "total_equity": 1_000.0,
                "nav": 1.0,
            },
            "positions": [
                {
                    "vt_symbol": "600000.SSE",
                    "ts_code": "600000.SH",
                    "volume": 100.0,
                    "avg_price": 9.0,
                    "last_price": 9.0,
                    "market_value": 900.0,
                    "weight": 0.9,
                    "last_trade_date": "2025-01-03",
                }
            ],
            "pending_plan": {
                "status": "executed",
                "execution_date": "2025-01-03",
            },
            "last_files": {},
        },
    )

    write_stock_snapshot(
        stock_path,
        [
            {"ts_code": "600000.SH", "trade_date": "2025-01-03", "open": 9.0, "close": 10.0, "up_limit": 11.0, "down_limit": 8.0},
        ],
    )

    result = mark_to_market(
        paper_root=paper_root,
        signal_name="demo_signal",
        stock_path=stock_path,
        mark_date="2025-01-03",
        state_path=state_path,
        initial_capital=1_000,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
    )

    summary = result["summary"]
    assert summary["status"] == "marked_to_market"
    assert summary["holding_value"] == 1_000.0
    assert summary["total_equity"] == 1_100.0
    assert summary["nav"] == 1.1
    assert summary["daily_pnl"] == 100.0
    assert summary["missing_price_count"] == 0

    positions = pl.read_csv(result["positions_path"])
    assert positions["last_price"].to_list() == [10.0]
    assert positions["market_value"].to_list() == [1_000.0]

    with open(result["state_path"], encoding="utf-8") as f:
        state = json.load(f)
    assert state["account"]["total_equity"] == 1_100.0
    assert state["pending_plan"]["status"] == "marked_to_market"
    assert state["pending_plan"]["mark_to_market_summary"]["daily_pnl"] == 100.0


def test_mark_to_market_keeps_stale_price_when_data_missing() -> None:
    """Missing daily bars should keep the previous price and surface an exception marker."""
    temp_dir = make_local_test_dir("mark_to_market_missing")
    paper_root = temp_dir / "paper_trading"
    state_path = paper_root / "state" / "latest_state.json"
    stock_path = temp_dir / "stock_daily.parquet"

    write_state(
        state_path,
        {
            "schema_version": 1,
            "updated_at": "2025-01-03T09:31:00",
            "as_of_date": "2025-01-03",
            "strategy": {
                "signal_name": "demo_signal",
                "top_n": 1,
                "cash_ratio": 1.0,
                "min_volume": 1,
            },
            "account": {
                "initial_capital": 1_000.0,
                "cash": 100.0,
                "holding_value": 900.0,
                "total_equity": 1_000.0,
                "nav": 1.0,
            },
            "positions": [
                {
                    "vt_symbol": "600000.SSE",
                    "ts_code": "600000.SH",
                    "volume": 100.0,
                    "avg_price": 9.0,
                    "last_price": 9.0,
                    "market_value": 900.0,
                    "weight": 0.9,
                    "last_trade_date": "2025-01-03",
                }
            ],
            "pending_plan": None,
            "last_files": {},
        },
    )

    write_stock_snapshot(
        stock_path,
        [
            {"ts_code": "000001.SZ", "trade_date": "2025-01-03", "open": 10.0, "close": 10.0, "up_limit": 11.0, "down_limit": 9.0},
        ],
    )

    result = mark_to_market(
        paper_root=paper_root,
        signal_name="demo_signal",
        stock_path=stock_path,
        mark_date="2025-01-03",
        state_path=state_path,
        initial_capital=1_000,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
    )

    summary = result["summary"]
    assert summary["holding_value"] == 900.0
    assert summary["total_equity"] == 1_000.0
    assert summary["daily_pnl"] == 0.0
    assert summary["missing_price_count"] == 1
    assert summary["missing_price_symbols"] == ["600000.SSE"]

    positions = pl.read_csv(result["positions_path"])
    assert positions["last_price"].to_list() == [9.0]
