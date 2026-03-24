from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import polars as pl

from scripts.paper_trade_execute import execute_paper_trade
from scripts.paper_trade_runner import run_paper_trade_runner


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


def write_stock_snapshot(path: Path, rows: list[dict]) -> None:
    """Write a minimal stock_daily-compatible parquet for tests."""
    pl.DataFrame(rows).with_columns(
        pl.col("trade_date").str.to_date("%Y-%m-%d")
    ).write_parquet(path)


def test_runner_execute_phase_runs_once_and_skips_repeat() -> None:
    """Execute phase should be idempotent for the same trade date."""
    temp_dir = make_local_test_dir("runner_execute")
    paper_root = temp_dir / "paper_trading"
    state_path = paper_root / "state" / "latest_state.json"
    order_plan_path = temp_dir / "2025-01-03_order_plan.csv"
    stock_path = temp_dir / "stock_daily.parquet"
    rebalance_csv = temp_dir / "demo_signal_rebalance.csv"

    write_json(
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
                "initial_capital": 1000.0,
                "cash": 1000.0,
                "holding_value": 0.0,
                "total_equity": 1000.0,
                "nav": 1.0,
            },
            "positions": [],
            "pending_plan": {
                "status": "prepared",
                "execution_date": "2025-01-03",
                "observation_date": "2025-01-02",
                "order_plan_path": str(order_plan_path),
            },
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
                "rank": 1,
                "target_weight": 1.0,
                "plan_action": "BUY",
                "reference_action": "BUY",
            }
        ]
    ).write_csv(order_plan_path)

    pl.DataFrame(
        [
            {
                "date": "2025-01-06",
                "observation_date": "2025-01-03",
                "ts_code": "000001.SZ",
                "vt_symbol": "000001.SZSE",
                "rank": 1,
                "target_weight": 1.0,
                "action": "BUY",
            }
        ]
    ).write_csv(rebalance_csv)

    write_stock_snapshot(
        stock_path,
        [
            {"ts_code": "600000.SH", "trade_date": "2025-01-03", "open": 10.0, "close": 10.5, "up_limit": 11.0, "down_limit": 9.0},
        ],
    )

    first = run_paper_trade_runner(
        paper_root=paper_root,
        state_path=state_path,
        signal_name="demo_signal",
        stock_path=stock_path,
        rebalance_csv=rebalance_csv,
        phase="execute",
        now_value="2025-01-03T09:35:00",
        trade_date="2025-01-03",
        disable_prepare=True,
        initial_capital=1000,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
        buy_commission_rate=0.0,
        sell_commission_rate=0.0,
    )

    assert first["phase"] == "execute"
    assert first["executed_actions"] == 1
    assert first["actions"][0]["action"] == "execute"
    assert first["actions"][0]["status"] == "executed"

    second = run_paper_trade_runner(
        paper_root=paper_root,
        state_path=state_path,
        signal_name="demo_signal",
        stock_path=stock_path,
        rebalance_csv=rebalance_csv,
        phase="execute",
        now_value="2025-01-03T09:40:00",
        trade_date="2025-01-03",
        disable_prepare=True,
        initial_capital=1000,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
        buy_commission_rate=0.0,
        sell_commission_rate=0.0,
    )

    assert second["executed_actions"] == 0
    assert second["actions"][0]["status"] == "skipped"
    assert second["actions"][0]["reason"] == "already_executed_or_not_prepared"


def test_runner_close_phase_marks_reconciles_and_prepares_next_plan() -> None:
    """Close phase should finalize today and prepare the next execution date once."""
    temp_dir = make_local_test_dir("runner_close")
    paper_root = temp_dir / "paper_trading"
    state_path = paper_root / "state" / "latest_state.json"
    order_plan_path = temp_dir / "2025-01-03_order_plan.csv"
    stock_path = temp_dir / "stock_daily.parquet"
    rebalance_csv = temp_dir / "demo_signal_rebalance.csv"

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

    pl.DataFrame(
        [
            {
                "date": "2025-01-06",
                "observation_date": "2025-01-03",
                "ts_code": "000001.SZ",
                "vt_symbol": "000001.SZSE",
                "score": 0.9,
                "rank": 1,
                "prev_score": None,
                "prev_rank": None,
                "action": "BUY",
                "target_weight": 1.0,
            }
        ]
    ).write_csv(rebalance_csv)

    write_stock_snapshot(
        stock_path,
        [
            {"ts_code": "600000.SH", "trade_date": "2025-01-03", "open": 10.0, "close": 11.0, "up_limit": 11.0, "down_limit": 9.0},
            {"ts_code": "000001.SZ", "trade_date": "2025-01-06", "open": 5.0, "close": 5.1, "up_limit": 5.5, "down_limit": 4.5},
        ],
    )

    execute_paper_trade(
        paper_root=paper_root,
        signal_name="demo_signal",
        stock_path=stock_path,
        execution_date="2025-01-03",
        state_path=state_path,
        order_plan_path=order_plan_path,
        initial_capital=1000,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
        buy_commission_rate=0.0,
        sell_commission_rate=0.0,
    )

    first_close = run_paper_trade_runner(
        paper_root=paper_root,
        state_path=state_path,
        signal_name="demo_signal",
        stock_path=stock_path,
        rebalance_csv=rebalance_csv,
        phase="close",
        now_value="2025-01-03T15:30:00",
        trade_date="2025-01-03",
        disable_prepare=False,
        initial_capital=1000,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
        buy_commission_rate=0.0,
        sell_commission_rate=0.0,
    )

    assert [action["status"] for action in first_close["actions"]] == ["executed", "executed", "executed"]
    assert [action["action"] for action in first_close["actions"]] == ["mark_to_market", "reconcile", "prepare"]

    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    assert state["pending_plan"]["status"] == "prepared"
    assert state["pending_plan"]["execution_date"] == "2025-01-06"
    assert "latest_journal" in state["last_files"]

    second_close = run_paper_trade_runner(
        paper_root=paper_root,
        state_path=state_path,
        signal_name="demo_signal",
        stock_path=stock_path,
        rebalance_csv=rebalance_csv,
        phase="close",
        now_value="2025-01-03T15:40:00",
        trade_date="2025-01-03",
        disable_prepare=False,
        initial_capital=1000,
        top_n=1,
        cash_ratio=1.0,
        min_volume=1,
        buy_commission_rate=0.0,
        sell_commission_rate=0.0,
    )

    assert [action["status"] for action in second_close["actions"]] == ["skipped", "skipped", "skipped"]
    assert second_close["actions"][0]["reason"] == "already_marked_or_no_account_state"
    assert second_close["actions"][1]["reason"] == "no_pending_plan_for_trade_date"
    assert second_close["actions"][2]["reason"] == "latest_plan_already_prepared"
