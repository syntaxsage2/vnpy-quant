from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import polars as pl

from scripts.paper_trade_common import build_order_plan, load_state
from scripts.paper_trade_prepare import prepare_paper_trade


def make_local_test_dir(label: str) -> Path:
    """Create a workspace-local directory to avoid Windows temp permission issues."""
    root = Path.cwd() / ".paper_trade_test_runs"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{label}_{uuid4().hex}"
    path.mkdir()
    return path


def test_load_state_initializes_default_payload() -> None:
    """Missing latest_state.json should bootstrap a usable default account state."""
    state_path = make_local_test_dir("load_state") / "latest_state.json"

    state = load_state(
        state_path,
        signal_name="demo_signal",
        initial_capital=1_000_000,
        top_n=30,
        cash_ratio=0.98,
        min_volume=100,
    )

    assert state["schema_version"] == 1
    assert state["strategy"]["signal_name"] == "demo_signal"
    assert state["account"]["cash"] == 1_000_000
    assert state["account"]["total_equity"] == 1_000_000
    assert state["positions"] == []
    assert state["pending_plan"] is None


def test_build_order_plan_compares_actual_positions_with_targets() -> None:
    """Order plan should reflect current paper positions rather than prior research basket."""
    state = {
        "strategy": {
            "signal_name": "demo_signal",
            "top_n": 2,
            "cash_ratio": 0.98,
            "min_volume": 100,
        },
        "account": {
            "initial_capital": 1_000_000,
            "cash": 300_000,
            "holding_value": 700_000,
            "total_equity": 1_000_000,
            "nav": 1.0,
        },
        "positions": [
            {
                "vt_symbol": "600000.SSE",
                "ts_code": "600000.SH",
                "volume": 1000,
                "avg_price": 10.0,
                "last_price": 11.0,
                "market_value": 11_000.0,
                "weight": 0.011,
                "last_trade_date": "2025-01-02",
            },
            {
                "vt_symbol": "000001.SZSE",
                "ts_code": "000001.SZ",
                "volume": 800,
                "avg_price": 8.0,
                "last_price": 9.0,
                "market_value": 7_200.0,
                "weight": 0.0072,
                "last_trade_date": "2025-01-02",
            },
        ],
    }
    target_df = pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "600000.SH",
                "vt_symbol": "600000.SSE",
                "score": 0.9,
                "rank": 1,
                "action": "HOLD",
                "target_weight": 0.5,
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "300001.SZ",
                "vt_symbol": "300001.SZSE",
                "score": 0.8,
                "rank": 2,
                "action": "BUY",
                "target_weight": 0.5,
            },
        ]
    ).with_columns(
        pl.col("date").str.to_date("%Y-%m-%d"),
        pl.col("observation_date").str.to_date("%Y-%m-%d"),
    )

    plan_df, summary = build_order_plan(state, target_df)

    assert plan_df["plan_action"].to_list() == ["SELL", "BUY", "HOLD"]
    assert plan_df["vt_symbol"].to_list() == [
        "000001.SZSE",
        "300001.SZSE",
        "600000.SSE",
    ]

    sell_row = plan_df.filter(pl.col("plan_action") == "SELL").to_dicts()[0]
    hold_row = plan_df.filter(pl.col("plan_action") == "HOLD").to_dicts()[0]
    buy_row = plan_df.filter(pl.col("plan_action") == "BUY").to_dicts()[0]

    assert sell_row["target_weight"] == 0.0
    assert sell_row["current_volume"] == 800.0
    assert hold_row["current_volume"] == 1000.0
    assert hold_row["current_weight"] == 0.011
    assert buy_row["current_volume"] == 0.0
    assert buy_row["target_weight"] == 0.5

    assert summary["execution_date"] == "2025-01-03"
    assert summary["observation_date"] == "2025-01-02"
    assert summary["current_position_count"] == 2
    assert summary["target_count"] == 2
    assert summary["planned_buy_count"] == 1
    assert summary["planned_sell_count"] == 1
    assert summary["planned_hold_count"] == 1


def test_prepare_paper_trade_writes_order_plan_and_pending_state() -> None:
    """Prepare step should persist both order plan CSV and pending state metadata."""
    temp_dir = make_local_test_dir("prepare_trade")
    paper_root = temp_dir / "paper_trading"
    rebalance_csv = temp_dir / "demo_signal_rebalance.csv"

    pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "600000.SH",
                "vt_symbol": "600000.SSE",
                "score": 0.9,
                "rank": 1,
                "prev_score": None,
                "prev_rank": None,
                "action": "BUY",
                "target_weight": 0.5,
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "300001.SZ",
                "vt_symbol": "300001.SZSE",
                "score": 0.8,
                "rank": 2,
                "prev_score": None,
                "prev_rank": None,
                "action": "BUY",
                "target_weight": 0.5,
            },
        ]
    ).write_csv(rebalance_csv)

    result = prepare_paper_trade(
        paper_root=paper_root,
        signal_name="demo_signal",
        rebalance_csv=rebalance_csv,
        execution_date="2025-01-03",
        state_path=None,
        initial_capital=1_000_000,
        top_n=2,
        cash_ratio=0.98,
        min_volume=100,
    )

    order_plan_path = result["order_plan_path"]
    state_path = result["state_path"]

    assert order_plan_path.exists()
    assert state_path.exists()

    order_plan = pl.read_csv(order_plan_path)
    assert order_plan["plan_action"].to_list() == ["BUY", "BUY"]
    assert order_plan["date"].to_list() == ["2025-01-03", "2025-01-03"]

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)

    assert state["pending_plan"]["status"] == "prepared"
    assert state["pending_plan"]["execution_date"] == "2025-01-03"
    assert state["pending_plan"]["planned_buy_count"] == 2
    assert state["last_files"]["latest_order_plan"] == str(order_plan_path)


def test_build_order_plan_ignores_zero_weight_research_sell_rows() -> None:
    """Research-side SELL rows should not become target holdings when paper state is empty."""
    state = {
        "strategy": {
            "signal_name": "demo_signal",
            "top_n": 2,
            "cash_ratio": 0.98,
            "min_volume": 100,
        },
        "account": {
            "initial_capital": 1_000_000,
            "cash": 1_000_000,
            "holding_value": 0,
            "total_equity": 1_000_000,
            "nav": 1.0,
        },
        "positions": [],
    }
    target_df = pl.DataFrame(
        [
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "600000.SH",
                "vt_symbol": "600000.SSE",
                "score": 0.9,
                "rank": 1,
                "action": "BUY",
                "target_weight": 0.5,
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "300001.SZ",
                "vt_symbol": "300001.SZSE",
                "score": 0.8,
                "rank": 2,
                "action": "BUY",
                "target_weight": 0.5,
            },
            {
                "date": "2025-01-03",
                "observation_date": "2025-01-02",
                "ts_code": "000001.SZ",
                "vt_symbol": "000001.SZSE",
                "score": None,
                "rank": None,
                "action": "SELL",
                "target_weight": 0.0,
            },
        ]
    ).with_columns(
        pl.col("date").str.to_date("%Y-%m-%d"),
        pl.col("observation_date").str.to_date("%Y-%m-%d"),
    )

    plan_df, summary = build_order_plan(state, target_df)

    assert plan_df["vt_symbol"].to_list() == ["600000.SSE", "300001.SZSE"]
    assert plan_df["plan_action"].to_list() == ["BUY", "BUY"]
    assert summary["target_count"] == 2
    assert summary["planned_buy_count"] == 2
