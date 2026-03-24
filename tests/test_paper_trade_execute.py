from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import polars as pl

from scripts.paper_trade_execute import execute_paper_trade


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


def test_execute_paper_trade_buys_targets_and_updates_state() -> None:
    """Execution should buy target symbols at the open and persist state snapshots."""
    temp_dir = make_local_test_dir("execute_buy")
    paper_root = temp_dir / "paper_trading"
    state_path = paper_root / "state" / "latest_state.json"
    order_plan_path = temp_dir / "2025-01-03_order_plan.csv"
    stock_path = temp_dir / "stock_daily.parquet"

    pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "600000.SH",
                "vt_symbol": "600000.SSE",
                "rank": 1,
                "target_weight": 0.5,
                "plan_action": "BUY",
                "reference_action": "BUY",
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "000001.SZ",
                "vt_symbol": "000001.SZSE",
                "rank": 2,
                "target_weight": 0.5,
                "plan_action": "BUY",
                "reference_action": "BUY",
            },
        ]
    ).write_csv(order_plan_path)

    write_stock_snapshot(
        stock_path,
        [
            {"ts_code": "600000.SH", "trade_date": "2025-01-03", "open": 10.0, "close": 10.0, "up_limit": 11.0, "down_limit": 9.0},
            {"ts_code": "000001.SZ", "trade_date": "2025-01-03", "open": 20.0, "close": 20.0, "up_limit": 22.0, "down_limit": 18.0},
        ],
    )

    result = execute_paper_trade(
        paper_root=paper_root,
        signal_name="demo_signal",
        stock_path=stock_path,
        execution_date="2025-01-03",
        state_path=state_path,
        order_plan_path=order_plan_path,
        initial_capital=10_000,
        top_n=2,
        cash_ratio=1.0,
        min_volume=1,
        buy_commission_rate=0.0,
        sell_commission_rate=0.0,
    )

    summary = result["summary"]
    assert summary["trade_count"] == 2
    assert summary["filled_buy_count"] == 2
    assert summary["cash"] == 0.0
    assert summary["holding_value"] == 10_000.0
    assert summary["total_equity"] == 10_000.0
    assert summary["nav"] == 1.0

    positions = pl.read_csv(result["positions_path"])
    assert positions["vt_symbol"].to_list() == ["000001.SZSE", "600000.SSE"]
    assert positions["volume"].to_list() == [250.0, 500.0]

    fills = pl.read_csv(result["fills_path"])
    assert fills["status"].to_list() == ["FILLED", "FILLED"]
    assert fills["side"].to_list() == ["BUY", "BUY"]

    with open(result["state_path"], encoding="utf-8") as f:
        state = json.load(f)
    assert state["as_of_date"] == "2025-01-03"
    assert state["pending_plan"]["status"] == "executed"
    assert state["account"]["cash"] == 0.0
    assert len(state["positions"]) == 2


def test_execute_skips_limit_up_buy() -> None:
    """A limit-up target should be skipped and leave cash unchanged."""
    temp_dir = make_local_test_dir("execute_limit_up")
    paper_root = temp_dir / "paper_trading"
    order_plan_path = temp_dir / "2025-01-03_order_plan.csv"
    stock_path = temp_dir / "stock_daily.parquet"

    pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "600000.SH",
                "vt_symbol": "600000.SSE",
                "rank": 1,
                "target_weight": 1.0,
                "plan_action": "BUY",
                "reference_action": "BUY",
            }
        ]
    ).write_csv(order_plan_path)

    write_stock_snapshot(
        stock_path,
        [
            {"ts_code": "600000.SH", "trade_date": "2025-01-03", "open": 10.0, "close": 10.0, "up_limit": 10.0, "down_limit": 9.0},
        ],
    )

    result = execute_paper_trade(
        paper_root=paper_root,
        signal_name="demo_signal",
        stock_path=stock_path,
        execution_date="2025-01-03",
        state_path=None,
        order_plan_path=order_plan_path,
        initial_capital=10_000,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
        buy_commission_rate=0.0,
        sell_commission_rate=0.0,
    )

    summary = result["summary"]
    assert summary["trade_count"] == 0
    assert summary["skipped_buy_count"] == 1
    assert summary["cash"] == 10_000.0
    assert summary["position_count"] == 0

    fills = pl.read_csv(result["fills_path"])
    assert fills["reason"].to_list() == ["buy_limit_up"]
    assert fills["status"].to_list() == ["SKIPPED"]


def test_execute_keeps_limit_down_sell_and_does_not_force_replacement() -> None:
    """A blocked sell should keep the old holding and should not force a replacement buy."""
    temp_dir = make_local_test_dir("execute_limit_down")
    paper_root = temp_dir / "paper_trading"
    state_path = paper_root / "state" / "latest_state.json"
    order_plan_path = temp_dir / "2025-01-03_order_plan.csv"
    stock_path = temp_dir / "stock_daily.parquet"

    write_state(
        state_path,
        {
            "schema_version": 1,
            "updated_at": "2025-01-02T16:00:00",
            "as_of_date": "2025-01-02",
            "strategy": {
                "signal_name": "demo_signal",
                "top_n": 1,
                "cash_ratio": 1.0,
                "min_volume": 1,
            },
            "account": {
                "initial_capital": 100.0,
                "cash": 0.0,
                "holding_value": 100.0,
                "total_equity": 100.0,
                "nav": 1.0,
            },
            "positions": [
                {
                    "vt_symbol": "600000.SSE",
                    "ts_code": "600000.SH",
                    "volume": 10.0,
                    "avg_price": 10.0,
                    "last_price": 10.0,
                    "market_value": 100.0,
                    "weight": 1.0,
                    "last_trade_date": "2025-01-02",
                }
            ],
            "pending_plan": None,
            "last_files": {},
        },
    )

    pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "600000.SH",
                "vt_symbol": "600000.SSE",
                "rank": None,
                "target_weight": 0.0,
                "plan_action": "SELL",
                "reference_action": "SELL",
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "000001.SZ",
                "vt_symbol": "000001.SZSE",
                "rank": 1,
                "target_weight": 1.0,
                "plan_action": "BUY",
                "reference_action": "BUY",
            },
        ]
    ).write_csv(order_plan_path)

    write_stock_snapshot(
        stock_path,
        [
            {"ts_code": "600000.SH", "trade_date": "2025-01-03", "open": 9.0, "close": 9.0, "up_limit": 11.0, "down_limit": 9.0},
            {"ts_code": "000001.SZ", "trade_date": "2025-01-03", "open": 5.0, "close": 5.0, "up_limit": 5.5, "down_limit": 4.5},
        ],
    )

    result = execute_paper_trade(
        paper_root=paper_root,
        signal_name="demo_signal",
        stock_path=stock_path,
        execution_date="2025-01-03",
        state_path=state_path,
        order_plan_path=order_plan_path,
        initial_capital=100,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
        buy_commission_rate=0.0,
        sell_commission_rate=0.0,
    )

    summary = result["summary"]
    assert summary["trade_count"] == 0
    assert summary["skipped_sell_count"] == 1
    assert summary["skipped_buy_count"] == 1
    assert summary["cash"] == 0.0
    assert summary["holding_value"] == 90.0
    assert summary["total_equity"] == 90.0
    assert summary["position_count"] == 1

    positions = pl.read_csv(result["positions_path"])
    assert positions["vt_symbol"].to_list() == ["600000.SSE"]
    assert positions["volume"].to_list() == [10.0]
    assert positions["last_price"].to_list() == [9.0]

    fills = pl.read_csv(result["fills_path"])
    assert fills["reason"].to_list() == ["sell_limit_down", "target_volume_zero"]
    assert fills["status"].to_list() == ["SKIPPED", "SKIPPED"]
