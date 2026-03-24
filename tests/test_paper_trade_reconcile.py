from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import polars as pl

from scripts.paper_trade_reconcile import reconcile_paper_trade


def make_local_test_dir(label: str) -> Path:
    """Create a workspace-local directory to avoid Windows temp permission issues."""
    root = Path.cwd() / ".paper_trade_test_runs"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{label}_{uuid4().hex}"
    path.mkdir()
    return path


def write_json(path: Path, payload: dict) -> None:
    """Persist a JSON payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def test_reconcile_treats_blocked_orders_as_constraints_not_mismatches() -> None:
    """Blocked buys/sells should be surfaced in the journal without counting as mismatches."""
    temp_dir = make_local_test_dir("reconcile_constraints")
    paper_root = temp_dir / "paper_trading"
    state_path = paper_root / "state" / "latest_state.json"
    order_plan_path = temp_dir / "2025-01-03_order_plan.csv"
    fills_path = temp_dir / "2025-01-03_fills.csv"
    positions_path = temp_dir / "2025-01-03_positions.csv"
    account_path = temp_dir / "2025-01-03_account.json"

    pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "600000.SH",
                "vt_symbol": "600000.SSE",
                "rank": None,
                "plan_action": "SELL",
                "reference_action": "SELL",
                "target_weight": 0.0,
                "current_volume": 10.0,
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "000001.SZ",
                "vt_symbol": "000001.SZSE",
                "rank": 1,
                "plan_action": "BUY",
                "reference_action": "BUY",
                "target_weight": 0.5,
                "current_volume": 0.0,
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "300001.SZ",
                "vt_symbol": "300001.SZSE",
                "rank": 2,
                "plan_action": "HOLD",
                "reference_action": "HOLD",
                "target_weight": 0.5,
                "current_volume": 10.0,
            },
        ]
    ).write_csv(order_plan_path)

    pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "vt_symbol": "600000.SSE",
                "ts_code": "600000.SH",
                "side": "SELL",
                "status": "SKIPPED",
                "reason": "sell_limit_down",
                "plan_action": "SELL",
                "reference_action": "SELL",
                "rank": None,
                "target_weight": 0.0,
                "requested_volume": 10.0,
                "filled_volume": 0.0,
                "remaining_volume": 10.0,
                "price": 9.0,
                "turnover": 0.0,
                "commission": 0.0,
                "current_volume_before": 10.0,
                "current_volume_after": 10.0,
                "target_volume": 0.0,
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "vt_symbol": "000001.SZSE",
                "ts_code": "000001.SZ",
                "side": "BUY",
                "status": "SKIPPED",
                "reason": "buy_limit_up",
                "plan_action": "BUY",
                "reference_action": "BUY",
                "rank": 1,
                "target_weight": 0.5,
                "requested_volume": 20.0,
                "filled_volume": 0.0,
                "remaining_volume": 20.0,
                "price": 5.0,
                "turnover": 0.0,
                "commission": 0.0,
                "current_volume_before": 0.0,
                "current_volume_after": 0.0,
                "target_volume": 20.0,
            },
        ]
    ).write_csv(fills_path)

    pl.DataFrame(
        [
            {
                "vt_symbol": "600000.SSE",
                "ts_code": "600000.SH",
                "volume": 10.0,
                "avg_price": 10.0,
                "last_price": 9.0,
                "market_value": 90.0,
                "weight": 0.45,
                "last_trade_date": "2025-01-03",
            },
            {
                "vt_symbol": "300001.SZSE",
                "ts_code": "300001.SZ",
                "volume": 10.0,
                "avg_price": 11.0,
                "last_price": 11.0,
                "market_value": 110.0,
                "weight": 0.55,
                "last_trade_date": "2025-01-03",
            },
        ]
    ).write_csv(positions_path)

    write_json(
        account_path,
        {
            "status": "marked_to_market",
            "mark_date": "2025-01-03",
            "cash": 0.0,
            "holding_value": 200.0,
            "total_equity": 200.0,
            "nav": 1.0,
            "daily_pnl": -10.0,
            "missing_price_count": 0,
            "missing_price_symbols": [],
        },
    )

    write_json(
        state_path,
        {
            "schema_version": 1,
            "updated_at": "2025-01-03T16:00:00",
            "as_of_date": "2025-01-03",
            "strategy": {
                "signal_name": "demo_signal",
                "top_n": 2,
                "cash_ratio": 1.0,
                "min_volume": 1,
            },
            "account": {
                "initial_capital": 200.0,
                "cash": 0.0,
                "holding_value": 200.0,
                "total_equity": 200.0,
                "nav": 1.0,
            },
            "positions": [],
            "pending_plan": {
                "execution_date": "2025-01-03",
                "order_plan_path": str(order_plan_path),
                "fills_path": str(fills_path),
                "positions_path": str(positions_path),
                "account_path": str(account_path),
                "execution_summary": {
                    "filled_buy_count": 0,
                    "filled_sell_count": 0,
                    "skipped_buy_count": 1,
                    "skipped_sell_count": 1,
                },
                "mark_to_market_summary": {
                    "missing_price_count": 0,
                    "missing_price_symbols": [],
                },
            },
            "last_files": {},
        },
    )

    result = reconcile_paper_trade(
        paper_root=paper_root,
        signal_name="demo_signal",
        execution_date="2025-01-03",
        state_path=state_path,
        order_plan_path=None,
        fills_path=None,
        positions_path=None,
        account_path=None,
        initial_capital=200,
        top_n=2,
        cash_ratio=1.0,
        min_volume=1,
    )

    summary = result["summary"]
    assert summary["mismatch_count"] == 0
    assert summary["constrained_count"] == 2
    assert summary["blocked_buy_symbols"] == ["000001.SZSE"]
    assert summary["blocked_sell_symbols"] == ["600000.SSE"]

    journal_text = Path(result["journal_path"]).read_text(encoding="utf-8")
    assert "buy_limit_up" in journal_text
    assert "sell_limit_down" in journal_text

    with open(result["state_path"], encoding="utf-8") as f:
        state = json.load(f)
    assert state["pending_plan"]["status"] == "reconciled"


def test_reconcile_flags_missing_target_as_mismatch() -> None:
    """A target symbol missing from the final portfolio without a blocked reason should be flagged."""
    temp_dir = make_local_test_dir("reconcile_mismatch")
    paper_root = temp_dir / "paper_trading"
    state_path = paper_root / "state" / "latest_state.json"
    order_plan_path = temp_dir / "2025-01-03_order_plan.csv"
    fills_path = temp_dir / "2025-01-03_fills.csv"
    positions_path = temp_dir / "2025-01-03_positions.csv"
    account_path = temp_dir / "2025-01-03_account.json"

    pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "000001.SZ",
                "vt_symbol": "000001.SZSE",
                "rank": 1,
                "plan_action": "BUY",
                "reference_action": "BUY",
                "target_weight": 1.0,
                "current_volume": 0.0,
            }
        ]
    ).write_csv(order_plan_path)

    pl.DataFrame(
        {
            "date": [],
            "observation_date": [],
            "vt_symbol": [],
            "ts_code": [],
            "side": [],
            "status": [],
            "reason": [],
            "plan_action": [],
            "reference_action": [],
            "rank": [],
            "target_weight": [],
            "requested_volume": [],
            "filled_volume": [],
            "remaining_volume": [],
            "price": [],
            "turnover": [],
            "commission": [],
            "current_volume_before": [],
            "current_volume_after": [],
            "target_volume": [],
        }
    ).write_csv(fills_path)

    pl.DataFrame(
        {
            "vt_symbol": [],
            "ts_code": [],
            "volume": [],
            "avg_price": [],
            "last_price": [],
            "market_value": [],
            "weight": [],
            "last_trade_date": [],
        }
    ).write_csv(positions_path)

    write_json(
        account_path,
        {
            "status": "marked_to_market",
            "mark_date": "2025-01-03",
            "cash": 100.0,
            "holding_value": 0.0,
            "total_equity": 100.0,
            "nav": 1.0,
            "daily_pnl": 0.0,
            "missing_price_count": 0,
            "missing_price_symbols": [],
        },
    )

    write_json(
        state_path,
        {
            "schema_version": 1,
            "updated_at": "2025-01-03T16:00:00",
            "as_of_date": "2025-01-03",
            "strategy": {
                "signal_name": "demo_signal",
                "top_n": 1,
                "cash_ratio": 1.0,
                "min_volume": 1,
            },
            "account": {
                "initial_capital": 100.0,
                "cash": 100.0,
                "holding_value": 0.0,
                "total_equity": 100.0,
                "nav": 1.0,
            },
            "positions": [],
            "pending_plan": {
                "execution_date": "2025-01-03",
                "order_plan_path": str(order_plan_path),
                "fills_path": str(fills_path),
                "positions_path": str(positions_path),
                "account_path": str(account_path),
                "execution_summary": {
                    "filled_buy_count": 0,
                    "filled_sell_count": 0,
                    "skipped_buy_count": 0,
                    "skipped_sell_count": 0,
                },
                "mark_to_market_summary": {
                    "missing_price_count": 0,
                    "missing_price_symbols": [],
                },
            },
            "last_files": {},
        },
    )

    result = reconcile_paper_trade(
        paper_root=paper_root,
        signal_name="demo_signal",
        execution_date="2025-01-03",
        state_path=state_path,
        order_plan_path=None,
        fills_path=None,
        positions_path=None,
        account_path=None,
        initial_capital=100,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
    )

    summary = result["summary"]
    assert summary["mismatch_count"] == 1
    assert summary["mismatch_symbols"] == ["000001.SZSE"]

    reconcile_df = pl.read_csv(result["reconcile_csv_path"])
    assert reconcile_df["classification"].to_list() == ["mismatch_missing_target"]
