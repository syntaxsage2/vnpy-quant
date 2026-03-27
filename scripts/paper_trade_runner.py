"""
State-driven runner for daily Phase 5 paper-trading operations.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, time
from pathlib import Path
from typing import Any

import polars as pl

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.paper_trade_common import ensure_paper_dirs, load_state
from scripts.paper_trade_config import DEFAULT_STRATEGY, resolve_strategy_config, strategy_choices
from scripts.paper_trade_execute import STOCK_PATH, execute_paper_trade
from scripts.paper_trade_mark_to_market import mark_to_market
from scripts.paper_trade_prepare import prepare_paper_trade
from scripts.paper_trade_reconcile import reconcile_paper_trade


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the appropriate paper-trading step based on current phase and state."
    )
    parser.add_argument(
        "--strategy",
        choices=strategy_choices(),
        default=DEFAULT_STRATEGY,
        help="Named strategy preset for paper_root/signal_name/rebalance_csv defaults.",
    )
    parser.add_argument("--paper-root", type=Path, default=None)
    parser.add_argument("--state-path", type=Path, default=None)
    parser.add_argument("--signal-name", type=str, default=None)
    parser.add_argument("--stock-path", type=Path, default=STOCK_PATH)
    parser.add_argument("--rebalance-csv", type=Path, default=None)
    parser.add_argument(
        "--phase",
        choices=("auto", "execute", "close"),
        default="auto",
        help="Runner phase. 'execute' is for market open; 'close' runs mark/reconcile/prepare.",
    )
    parser.add_argument(
        "--now",
        type=str,
        default="",
        help="Override current timestamp in ISO format for auto phase, e.g. 2026-03-24T15:30:00.",
    )
    parser.add_argument(
        "--trade-date",
        type=str,
        default="",
        help="Explicit trade date in YYYY-MM-DD. Defaults to the date from --now or local now.",
    )
    parser.add_argument(
        "--disable-prepare",
        action="store_true",
        help="Skip the close-phase prepare step even if a new rebalance date is available.",
    )
    parser.add_argument("--initial-capital", type=float, default=1_000_000)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--cash-ratio", type=float, default=0.98)
    parser.add_argument("--min-volume", type=int, default=100)
    parser.add_argument("--buy-commission-rate", type=float, default=0.0015)
    parser.add_argument("--sell-commission-rate", type=float, default=0.0015)
    return parser.parse_args()


def _parse_now(now_value: str) -> datetime:
    """Parse an ISO timestamp or return local now."""
    if now_value:
        return datetime.fromisoformat(now_value)
    return datetime.now()


def _resolve_phase(phase: str, now_dt: datetime) -> str:
    """Resolve runner phase when auto mode is requested."""
    if phase != "auto":
        return phase
    return "execute" if now_dt.time() < time(12, 0) else "close"


def _resolve_trade_date(explicit_trade_date: str, now_dt: datetime) -> str:
    """Resolve the working trade date."""
    if explicit_trade_date:
        return explicit_trade_date
    return now_dt.date().isoformat()


def _load_runner_state(
    *,
    paper_root: Path,
    state_path: Path | None,
    signal_name: str,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
) -> tuple[Path, dict[str, Any]]:
    """Load the latest paper-trading state for runner decisions."""
    paper_dirs = ensure_paper_dirs(paper_root)
    resolved_state_path = state_path or (paper_dirs["state"] / "latest_state.json")
    state = load_state(
        resolved_state_path,
        signal_name=signal_name,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )
    return resolved_state_path, state


def _latest_rebalance_execution_date(rebalance_csv: Path) -> str | None:
    """Read the latest execution date present in the rebalance CSV."""
    if not rebalance_csv.exists():
        return None

    df = pl.read_csv(rebalance_csv, try_parse_dates=True)
    if "date" not in df.columns or df.is_empty():
        return None

    if df["date"].dtype != pl.Date:
        df = df.with_columns(pl.col("date").str.to_date("%Y-%m-%d"))

    latest_date = df["date"].max()
    return latest_date.isoformat() if latest_date is not None else None


def _action_result(
    action: str,
    status: str,
    reason: str = "",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a normalized action result."""
    return {
        "action": action,
        "status": status,
        "reason": reason,
        "details": details or {},
    }


def _run_execute_step(
    *,
    paper_root: Path,
    state_path: Path,
    state: dict[str, Any],
    signal_name: str,
    stock_path: Path,
    trade_date: str,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
    buy_commission_rate: float,
    sell_commission_rate: float,
) -> dict[str, Any]:
    """Run execute if a prepared plan exists for the trade date."""
    pending_plan: dict[str, Any] | None = state.get("pending_plan")
    if not pending_plan:
        return _action_result("execute", "skipped", "no_pending_plan")

    execution_date = str(pending_plan.get("execution_date") or "")
    if execution_date != trade_date:
        return _action_result("execute", "skipped", "pending_plan_not_for_trade_date", {"execution_date": execution_date})

    if pending_plan.get("status") != "prepared":
        return _action_result("execute", "skipped", "already_executed_or_not_prepared", {"pending_status": pending_plan.get("status")})

    result = execute_paper_trade(
        paper_root=paper_root,
        signal_name=signal_name,
        stock_path=stock_path,
        execution_date=trade_date,
        state_path=state_path,
        order_plan_path=None,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
        buy_commission_rate=buy_commission_rate,
        sell_commission_rate=sell_commission_rate,
    )
    return _action_result("execute", "executed", details=result["summary"])


def _should_mark_today(state: dict[str, Any], trade_date: str) -> bool:
    """Decide whether close-phase mark-to-market should run."""
    pending_plan: dict[str, Any] | None = state.get("pending_plan")
    has_account_state = bool(state.get("positions")) or float(dict(state.get("account") or {}).get("total_equity", 0.0) or 0.0) > 0
    if not has_account_state:
        return False

    if pending_plan and str(pending_plan.get("execution_date") or "") == trade_date:
        return pending_plan.get("status") not in {"marked_to_market", "reconciled"}

    return str(state.get("as_of_date") or "") != trade_date


def _run_close_steps(
    *,
    paper_root: Path,
    state_path: Path,
    signal_name: str,
    stock_path: Path,
    rebalance_csv: Path,
    trade_date: str,
    disable_prepare: bool,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
) -> list[dict[str, Any]]:
    """Run close-phase mark, reconcile, and prepare steps."""
    actions: list[dict[str, Any]] = []

    _, state = _load_runner_state(
        paper_root=paper_root,
        state_path=state_path,
        signal_name=signal_name,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )

    if _should_mark_today(state, trade_date):
        mark_result = mark_to_market(
            paper_root=paper_root,
            signal_name=signal_name,
            stock_path=stock_path,
            mark_date=trade_date,
            state_path=state_path,
            initial_capital=initial_capital,
            top_n=top_n,
            cash_ratio=cash_ratio,
            min_volume=min_volume,
        )
        actions.append(_action_result("mark_to_market", "executed", details=mark_result["summary"]))
    else:
        actions.append(_action_result("mark_to_market", "skipped", "already_marked_or_no_account_state"))

    _, state = _load_runner_state(
        paper_root=paper_root,
        state_path=state_path,
        signal_name=signal_name,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )

    pending_plan: dict[str, Any] | None = state.get("pending_plan")
    if pending_plan and str(pending_plan.get("execution_date") or "") == trade_date:
        if pending_plan.get("status") == "marked_to_market":
            reconcile_result = reconcile_paper_trade(
                paper_root=paper_root,
                signal_name=signal_name,
                execution_date=trade_date,
                state_path=state_path,
                order_plan_path=None,
                fills_path=None,
                positions_path=None,
                account_path=None,
                initial_capital=initial_capital,
                top_n=top_n,
                cash_ratio=cash_ratio,
                min_volume=min_volume,
            )
            actions.append(_action_result("reconcile", "executed", details=reconcile_result["summary"]))
        elif pending_plan.get("status") == "reconciled":
            actions.append(_action_result("reconcile", "skipped", "already_reconciled"))
        else:
            actions.append(_action_result("reconcile", "skipped", "pending_plan_not_marked_for_today", {"pending_status": pending_plan.get("status")}))
    else:
        actions.append(_action_result("reconcile", "skipped", "no_pending_plan_for_trade_date"))

    if disable_prepare:
        actions.append(_action_result("prepare", "skipped", "prepare_disabled"))
        return actions

    latest_rebalance_date = _latest_rebalance_execution_date(rebalance_csv)
    if latest_rebalance_date is None:
        actions.append(_action_result("prepare", "skipped", "rebalance_csv_missing_or_empty"))
        return actions

    if latest_rebalance_date <= trade_date:
        actions.append(_action_result("prepare", "skipped", "no_future_rebalance_date", {"latest_rebalance_date": latest_rebalance_date}))
        return actions

    _, state = _load_runner_state(
        paper_root=paper_root,
        state_path=state_path,
        signal_name=signal_name,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )
    pending_plan = state.get("pending_plan") or {}
    if str(pending_plan.get("execution_date") or "") == latest_rebalance_date and pending_plan.get("status") == "prepared":
        actions.append(_action_result("prepare", "skipped", "latest_plan_already_prepared", {"execution_date": latest_rebalance_date}))
        return actions

    prepare_result = prepare_paper_trade(
        paper_root=paper_root,
        signal_name=signal_name,
        rebalance_csv=rebalance_csv,
        execution_date=latest_rebalance_date,
        state_path=state_path,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )
    actions.append(_action_result("prepare", "executed", details=prepare_result["summary"]))
    return actions


def run_paper_trade_runner(
    *,
    paper_root: Path,
    state_path: Path | None,
    signal_name: str,
    stock_path: Path,
    rebalance_csv: Path,
    phase: str,
    now_value: str,
    trade_date: str,
    disable_prepare: bool,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
    buy_commission_rate: float,
    sell_commission_rate: float,
) -> dict[str, Any]:
    """Run the appropriate paper-trading phase based on current time and state."""
    now_dt = _parse_now(now_value)
    resolved_phase = _resolve_phase(phase, now_dt)
    resolved_trade_date = _resolve_trade_date(trade_date, now_dt)

    resolved_state_path, state = _load_runner_state(
        paper_root=paper_root,
        state_path=state_path,
        signal_name=signal_name,
        initial_capital=initial_capital,
        top_n=top_n,
        cash_ratio=cash_ratio,
        min_volume=min_volume,
    )

    if resolved_phase == "execute":
        actions = [
            _run_execute_step(
                paper_root=paper_root,
                state_path=resolved_state_path,
                state=state,
                signal_name=signal_name,
                stock_path=stock_path,
                trade_date=resolved_trade_date,
                initial_capital=initial_capital,
                top_n=top_n,
                cash_ratio=cash_ratio,
                min_volume=min_volume,
                buy_commission_rate=buy_commission_rate,
                sell_commission_rate=sell_commission_rate,
            )
        ]
    else:
        actions = _run_close_steps(
            paper_root=paper_root,
            state_path=resolved_state_path,
            signal_name=signal_name,
            stock_path=stock_path,
            rebalance_csv=rebalance_csv,
            trade_date=resolved_trade_date,
            disable_prepare=disable_prepare,
            initial_capital=initial_capital,
            top_n=top_n,
            cash_ratio=cash_ratio,
            min_volume=min_volume,
        )

    return {
        "phase": resolved_phase,
        "trade_date": resolved_trade_date,
        "now": now_dt.isoformat(timespec="seconds"),
        "actions": actions,
        "executed_actions": sum(1 for action in actions if action["status"] == "executed"),
        "skipped_actions": sum(1 for action in actions if action["status"] == "skipped"),
        "state_path": str(resolved_state_path),
    }


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    strategy_config = resolve_strategy_config(
        args.strategy,
        paper_root=args.paper_root,
        signal_name=args.signal_name,
        rebalance_csv=args.rebalance_csv,
    )
    rebalance_csv = Path(strategy_config["rebalance_csv"])

    result = run_paper_trade_runner(
        paper_root=Path(strategy_config["paper_root"]),
        state_path=args.state_path,
        signal_name=str(strategy_config["signal_name"]),
        stock_path=args.stock_path,
        rebalance_csv=rebalance_csv,
        phase=args.phase,
        now_value=args.now,
        trade_date=args.trade_date,
        disable_prepare=args.disable_prepare,
        initial_capital=args.initial_capital,
        top_n=args.top_n,
        cash_ratio=args.cash_ratio,
        min_volume=args.min_volume,
        buy_commission_rate=args.buy_commission_rate,
        sell_commission_rate=args.sell_commission_rate,
    )

    print(f"[runner] phase: {result['phase']}  trade_date: {result['trade_date']}")
    print(f"[runner] actions: executed={result['executed_actions']} skipped={result['skipped_actions']}")
    for action in result["actions"]:
        if action["status"] == "executed":
            print(f"[runner] {action['action']}: executed")
        else:
            print(f"[runner] {action['action']}: skipped ({action['reason']})")
    print(f"[runner] state: {result['state_path']}")


if __name__ == "__main__":
    main()
