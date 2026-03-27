"""
Prepare the next execution-day paper-trading order plan from current state.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.paper_trade_common import (
    attach_pending_plan,
    build_order_plan,
    ensure_paper_dirs,
    load_rebalance_slice,
    load_state,
    save_state,
)
from scripts.paper_trade_config import DEFAULT_STRATEGY, resolve_strategy_config, strategy_choices


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Build Phase 5 paper-trading order plan from latest state and rebalance CSV."
    )
    parser.add_argument(
        "--strategy",
        choices=strategy_choices(),
        default=DEFAULT_STRATEGY,
        help="Named strategy preset for paper_root/signal_name/rebalance_csv defaults.",
    )
    parser.add_argument(
        "--paper-root",
        type=Path,
        default=None,
        help="Root directory for Phase 5 paper-trading outputs.",
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=None,
        help="Optional explicit latest_state.json path.",
    )
    parser.add_argument(
        "--signal-name",
        type=str,
        default=None,
        help="Signal family name used for rebalance CSV lookup and state metadata.",
    )
    parser.add_argument(
        "--rebalance-csv",
        type=Path,
        default=None,
        help="Optional explicit rebalance CSV path.",
    )
    parser.add_argument(
        "--execution-date",
        type=str,
        default="",
        help="Execution day in YYYY-MM-DD. Defaults to the latest date in the rebalance CSV.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=1_000_000,
        help="Initial paper account capital when latest_state.json does not exist yet.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="Target holdings count stored in state metadata.",
    )
    parser.add_argument(
        "--cash-ratio",
        type=float,
        default=0.98,
        help="Target cash utilization ratio stored in state metadata.",
    )
    parser.add_argument(
        "--min-volume",
        type=int,
        default=100,
        help="Minimum trading unit stored in state metadata.",
    )
    return parser.parse_args()


def prepare_paper_trade(
    *,
    paper_root: Path,
    signal_name: str,
    rebalance_csv: Path,
    execution_date: str,
    state_path: Path | None,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
) -> dict[str, Any]:
    """Prepare a next-day order plan and update latest_state.json."""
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
    target_df = load_rebalance_slice(
        rebalance_csv=rebalance_csv,
        execution_date=execution_date or None,
    )
    plan_df, summary = build_order_plan(state, target_df)

    order_plan_path: Path = paper_dirs["orders"] / f"{summary['execution_date']}_order_plan.csv"
    plan_df.write_csv(order_plan_path)

    next_state = attach_pending_plan(
        state,
        summary=summary,
        order_plan_path=order_plan_path,
        rebalance_csv=rebalance_csv,
    )
    save_state(resolved_state_path, next_state)

    return {
        "state_path": resolved_state_path,
        "order_plan_path": order_plan_path,
        "summary": summary,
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
    rebalance_csv: Path = Path(strategy_config["rebalance_csv"])

    result = prepare_paper_trade(
        paper_root=Path(strategy_config["paper_root"]),
        signal_name=str(strategy_config["signal_name"]),
        rebalance_csv=rebalance_csv,
        execution_date=args.execution_date,
        state_path=args.state_path,
        initial_capital=args.initial_capital,
        top_n=args.top_n,
        cash_ratio=args.cash_ratio,
        min_volume=args.min_volume,
    )

    summary = result["summary"]
    print(f"[prepare] execution date: {summary['execution_date']}")
    print(f"[prepare] observation date: {summary['observation_date']}")
    print(
        "[prepare] plan counts: "
        f"buy={summary['planned_buy_count']} "
        f"sell={summary['planned_sell_count']} "
        f"hold={summary['planned_hold_count']}"
    )
    print(f"[save] order plan: {result['order_plan_path']}")
    print(f"[save] state:      {result['state_path']}")


if __name__ == "__main__":
    main()
