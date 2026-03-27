"""
Reconcile paper-trading plan, fills, end-of-day positions, and account state.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import polars as pl

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.paper_trade_common import (
    ensure_paper_dirs,
    load_order_plan_slice,
    load_state,
    now_iso,
    save_state,
)
from scripts.paper_trade_config import DEFAULT_STRATEGY, resolve_strategy_config, strategy_choices


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Reconcile plan, fills, positions, and account outputs for Phase 5 paper trading."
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
    parser.add_argument("--execution-date", type=str, default="")
    parser.add_argument("--order-plan", type=Path, default=None)
    parser.add_argument("--fills", type=Path, default=None)
    parser.add_argument("--positions", type=Path, default=None)
    parser.add_argument("--account", type=Path, default=None)
    parser.add_argument("--initial-capital", type=float, default=1_000_000)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--cash-ratio", type=float, default=0.98)
    parser.add_argument("--min-volume", type=int, default=100)
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _resolve_execution_date(state: dict[str, Any], explicit_execution_date: str) -> str:
    """Resolve reconcile date from CLI or state metadata."""
    if explicit_execution_date:
        return explicit_execution_date

    pending_plan = state.get("pending_plan")
    if pending_plan and pending_plan.get("execution_date"):
        return str(pending_plan["execution_date"])

    as_of_date = state.get("as_of_date")
    if as_of_date:
        return str(as_of_date)

    raise ValueError("No execution date provided and latest_state.json has no pending plan or as_of_date.")


def _resolve_path(
    explicit_path: Path | None,
    pending_plan: dict[str, Any] | None,
    field_name: str,
    fallback: Path | None = None,
) -> Path:
    """Resolve artifact path from CLI, state.pending_plan, or fallback."""
    if explicit_path is not None:
        return explicit_path
    if pending_plan and pending_plan.get(field_name):
        return Path(str(pending_plan[field_name]))
    if fallback is not None:
        return fallback
    raise ValueError(f"Could not resolve required path for {field_name}.")


def _fill_rows_by_symbol(fills_df: pl.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Group fill rows by vt_symbol."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in fills_df.iter_rows(named=True):
        grouped[row["vt_symbol"]].append(row)
    return grouped


def _normalize_reason_list(rows: list[dict[str, Any]], side: str) -> list[str]:
    """Collect unique non-filled reasons for one symbol and side."""
    reasons = {
        str(row["reason"])
        for row in rows
        if row.get("side") == side and row.get("reason") not in {None, "filled"}
    }
    return sorted(reasons)


def _reason_counts(fills_df: pl.DataFrame, side: str) -> dict[str, int]:
    """Count non-filled reasons for one side across the full fills file."""
    counts: dict[str, int] = {}
    if fills_df.is_empty():
        return counts

    side_df = fills_df.filter(pl.col("side") == side)
    if side_df.is_empty():
        return counts

    for row in side_df.iter_rows(named=True):
        reason = row.get("reason")
        if reason in {None, "filled"}:
            continue
        key = str(reason)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _sum_filled_volume(rows: list[dict[str, Any]], side: str) -> float:
    """Sum filled volume for one symbol and one side."""
    return float(
        sum(float(row.get("filled_volume") or 0.0) for row in rows if row.get("side") == side)
    )


def _classify_plan_row(
    row: dict[str, Any],
    symbol_fills: list[dict[str, Any]],
    end_volume: float,
) -> tuple[str, list[str]]:
    """Classify one planned symbol against actual fills and final positions."""
    target_weight = float(row.get("target_weight", 0.0) or 0.0)
    buy_reasons = _normalize_reason_list(symbol_fills, "BUY")
    sell_reasons = _normalize_reason_list(symbol_fills, "SELL")
    statuses = {str(fill.get("status")) for fill in symbol_fills if fill.get("status") is not None}

    constraint_reasons = sell_reasons + buy_reasons

    if target_weight > 0:
        if end_volume > 0:
            if constraint_reasons or "PARTIAL" in statuses:
                return "constrained_present", constraint_reasons
            return "matched", []

        if buy_reasons:
            return "blocked_buy", buy_reasons
        return "mismatch_missing_target", []

    if end_volume > 0:
        if sell_reasons:
            return "blocked_sell", sell_reasons
        return "mismatch_unexpected_holding", []

    return "matched", []


def _build_journal_markdown(
    *,
    execution_date: str,
    observation_date: str,
    signal_name: str,
    account_summary: dict[str, Any],
    summary: dict[str, Any],
) -> str:
    """Render a concise daily journal in markdown."""
    blocked_buy_symbols = summary["blocked_buy_symbols"]
    blocked_sell_symbols = summary["blocked_sell_symbols"]
    blocked_buy_reasons = summary["blocked_buy_reasons"]
    blocked_sell_reasons = summary["blocked_sell_reasons"]
    missing_price_symbols = summary["missing_price_symbols"]
    unexpected_symbols = summary["unexpected_symbols"]
    mismatch_symbols = summary["mismatch_symbols"]

    lines: list[str] = [
        f"# Paper Trading Journal - {execution_date}",
        "",
        f"- signal_name: `{signal_name}`",
        f"- observation_date: `{observation_date}`",
        f"- execution_date: `{execution_date}`",
        "",
        "## Account",
        "",
        f"- cash: `{account_summary['cash']:.2f}`",
        f"- holding_value: `{account_summary['holding_value']:.2f}`",
        f"- total_equity: `{account_summary['total_equity']:.2f}`",
        f"- nav: `{account_summary['nav']:.6f}`",
        f"- daily_pnl: `{account_summary.get('daily_pnl', 0.0):.2f}`",
        "",
        "## Plan vs Actual",
        "",
        f"- target_symbols: `{summary['target_symbol_count']}`",
        f"- final_positions: `{summary['final_position_count']}`",
        f"- plan_buy: `{summary['buy_plan_count']}`",
        f"- plan_sell: `{summary['sell_plan_count']}`",
        f"- plan_hold: `{summary['hold_plan_count']}`",
        f"- filled_buy: `{summary['filled_buy_count']}`",
        f"- filled_sell: `{summary['filled_sell_count']}`",
        f"- skipped_buy: `{summary['skipped_buy_count']}`",
        f"- skipped_sell: `{summary['skipped_sell_count']}`",
        f"- constrained_symbols: `{summary['constrained_count']}`",
        f"- mismatches: `{summary['mismatch_count']}`",
        "",
        "## Exceptions",
        "",
        f"- blocked_buy_symbols: `{', '.join(blocked_buy_symbols) if blocked_buy_symbols else 'none'}`",
        f"- blocked_buy_reasons: `{json.dumps(blocked_buy_reasons, ensure_ascii=False) if blocked_buy_reasons else 'none'}`",
        f"- blocked_sell_symbols: `{', '.join(blocked_sell_symbols) if blocked_sell_symbols else 'none'}`",
        f"- blocked_sell_reasons: `{json.dumps(blocked_sell_reasons, ensure_ascii=False) if blocked_sell_reasons else 'none'}`",
        f"- missing_price_symbols: `{', '.join(missing_price_symbols) if missing_price_symbols else 'none'}`",
        f"- unexpected_symbols: `{', '.join(unexpected_symbols) if unexpected_symbols else 'none'}`",
        f"- mismatch_symbols: `{', '.join(mismatch_symbols) if mismatch_symbols else 'none'}`",
    ]
    return "\n".join(lines) + "\n"


def reconcile_paper_trade(
    *,
    paper_root: Path,
    signal_name: str,
    execution_date: str,
    state_path: Path | None,
    order_plan_path: Path | None,
    fills_path: Path | None,
    positions_path: Path | None,
    account_path: Path | None,
    initial_capital: float,
    top_n: int,
    cash_ratio: float,
    min_volume: int,
) -> dict[str, Any]:
    """Reconcile plan, execution, and end-of-day portfolio state."""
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
    resolved_execution_date = _resolve_execution_date(state, execution_date)
    pending_plan: dict[str, Any] | None = state.get("pending_plan")

    resolved_order_plan_path = _resolve_path(
        order_plan_path,
        pending_plan,
        "order_plan_path",
    )
    resolved_fills_path = _resolve_path(
        fills_path,
        pending_plan,
        "fills_path",
        fallback=paper_dirs["fills"] / f"{resolved_execution_date}_fills.csv",
    )
    resolved_positions_path = _resolve_path(
        positions_path,
        pending_plan,
        "positions_path",
        fallback=paper_dirs["positions"] / f"{resolved_execution_date}_positions.csv",
    )
    resolved_account_path = _resolve_path(
        account_path,
        pending_plan,
        "account_path",
        fallback=paper_dirs["account"] / f"{resolved_execution_date}_account.json",
    )

    order_plan_df = load_order_plan_slice(
        resolved_order_plan_path,
        execution_date=resolved_execution_date,
    )
    fills_df = pl.read_csv(resolved_fills_path, try_parse_dates=True)
    positions_df = pl.read_csv(resolved_positions_path, try_parse_dates=True)
    account_summary = _load_json(resolved_account_path)

    observation_date = (
        str(order_plan_df["observation_date"][0])
        if "observation_date" in order_plan_df.columns and order_plan_df.height
        else resolved_execution_date
    )

    fills_by_symbol = _fill_rows_by_symbol(fills_df)
    end_positions: dict[str, dict[str, Any]] = {
        row["vt_symbol"]: row
        for row in positions_df.iter_rows(named=True)
    }

    records: list[dict[str, Any]] = []
    blocked_buy_symbols: set[str] = set()
    blocked_sell_symbols: set[str] = set()
    mismatch_symbols: set[str] = set()

    plan_symbols: set[str] = set(order_plan_df["vt_symbol"].to_list())

    for row in order_plan_df.iter_rows(named=True):
        vt_symbol = row["vt_symbol"]
        symbol_fills = fills_by_symbol.get(vt_symbol, [])
        end_position = end_positions.get(vt_symbol)
        end_volume = float(end_position.get("volume", 0.0) or 0.0) if end_position else 0.0

        classification, notes = _classify_plan_row(row, symbol_fills, end_volume)
        if classification == "blocked_buy":
            blocked_buy_symbols.add(vt_symbol)
        elif classification == "blocked_sell":
            blocked_sell_symbols.add(vt_symbol)
        elif classification.startswith("mismatch"):
            mismatch_symbols.add(vt_symbol)

        records.append(
            {
                "date": resolved_execution_date,
                "observation_date": observation_date,
                "vt_symbol": vt_symbol,
                "ts_code": row.get("ts_code"),
                "plan_action": row.get("plan_action"),
                "reference_action": row.get("reference_action"),
                "target_weight": float(row.get("target_weight", 0.0) or 0.0),
                "current_volume": float(row.get("current_volume", 0.0) or 0.0),
                "filled_buy_volume": _sum_filled_volume(symbol_fills, "BUY"),
                "filled_sell_volume": _sum_filled_volume(symbol_fills, "SELL"),
                "buy_reasons": "|".join(_normalize_reason_list(symbol_fills, "BUY")),
                "sell_reasons": "|".join(_normalize_reason_list(symbol_fills, "SELL")),
                "end_volume": end_volume,
                "end_weight": float(end_position.get("weight", 0.0) or 0.0) if end_position else 0.0,
                "classification": classification,
                "notes": "|".join(notes),
            }
        )

    unexpected_symbols: set[str] = set(end_positions).difference(plan_symbols)
    for vt_symbol in sorted(unexpected_symbols):
        end_position = end_positions[vt_symbol]
        mismatch_symbols.add(vt_symbol)
        records.append(
            {
                "date": resolved_execution_date,
                "observation_date": observation_date,
                "vt_symbol": vt_symbol,
                "ts_code": end_position.get("ts_code"),
                "plan_action": "UNPLANNED",
                "reference_action": "",
                "target_weight": 0.0,
                "current_volume": 0.0,
                "filled_buy_volume": 0.0,
                "filled_sell_volume": 0.0,
                "buy_reasons": "",
                "sell_reasons": "",
                "end_volume": float(end_position.get("volume", 0.0) or 0.0),
                "end_weight": float(end_position.get("weight", 0.0) or 0.0),
                "classification": "mismatch_unplanned_symbol",
                "notes": "present_in_positions_without_plan_row",
            }
        )

    reconcile_df = pl.DataFrame(records).sort(["classification", "plan_action", "vt_symbol"])

    target_symbol_count = int(order_plan_df.filter(pl.col("target_weight") > 0).height)
    constrained_count = int(
        sum(
            1
            for row in records
            if row["classification"] in {"blocked_buy", "blocked_sell", "constrained_present"}
        )
    )
    mismatch_count = int(sum(1 for row in records if str(row["classification"]).startswith("mismatch")))

    execution_summary = dict((pending_plan or {}).get("execution_summary") or {})
    mark_to_market_summary = dict((pending_plan or {}).get("mark_to_market_summary") or {})

    summary: dict[str, Any] = {
        "status": "reconciled",
        "signal_name": signal_name,
        "execution_date": resolved_execution_date,
        "observation_date": observation_date,
        "plan_row_count": int(order_plan_df.height),
        "target_symbol_count": target_symbol_count,
        "buy_plan_count": int(order_plan_df.filter(pl.col("plan_action") == "BUY").height),
        "sell_plan_count": int(order_plan_df.filter(pl.col("plan_action") == "SELL").height),
        "hold_plan_count": int(order_plan_df.filter(pl.col("plan_action") == "HOLD").height),
        "filled_buy_count": int(execution_summary.get("filled_buy_count", 0)),
        "filled_sell_count": int(execution_summary.get("filled_sell_count", 0)),
        "skipped_buy_count": int(execution_summary.get("skipped_buy_count", 0)),
        "skipped_sell_count": int(execution_summary.get("skipped_sell_count", 0)),
        "final_position_count": int(positions_df.height),
        "constrained_count": constrained_count,
        "mismatch_count": mismatch_count,
        "blocked_buy_symbols": sorted(blocked_buy_symbols),
        "blocked_sell_symbols": sorted(blocked_sell_symbols),
        "blocked_buy_reasons": _reason_counts(fills_df, "BUY"),
        "blocked_sell_reasons": _reason_counts(fills_df, "SELL"),
        "unexpected_symbols": sorted(unexpected_symbols),
        "mismatch_symbols": sorted(mismatch_symbols),
        "missing_price_count": int(mark_to_market_summary.get("missing_price_count", account_summary.get("missing_price_count", 0))),
        "missing_price_symbols": list(mark_to_market_summary.get("missing_price_symbols", account_summary.get("missing_price_symbols", []))),
        "cash": float(account_summary.get("cash", 0.0) or 0.0),
        "holding_value": float(account_summary.get("holding_value", 0.0) or 0.0),
        "total_equity": float(account_summary.get("total_equity", 0.0) or 0.0),
        "nav": float(account_summary.get("nav", 0.0) or 0.0),
        "daily_pnl": float(account_summary.get("daily_pnl", 0.0) or 0.0),
        "reconciled_at": now_iso(),
        "order_plan_path": str(resolved_order_plan_path),
        "fills_path": str(resolved_fills_path),
        "positions_path": str(resolved_positions_path),
        "account_path": str(resolved_account_path),
    }

    reconcile_json_path: Path = paper_dirs["journal"] / f"{resolved_execution_date}_reconcile.json"
    reconcile_csv_path: Path = paper_dirs["journal"] / f"{resolved_execution_date}_reconcile.csv"
    journal_path: Path = paper_dirs["journal"] / f"{resolved_execution_date}_journal.md"

    reconcile_df.write_csv(reconcile_csv_path)
    with open(reconcile_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(journal_path, "w", encoding="utf-8") as f:
        f.write(
            _build_journal_markdown(
                execution_date=resolved_execution_date,
                observation_date=observation_date,
                signal_name=signal_name,
                account_summary=account_summary,
                summary=summary,
            )
        )

    next_state = deepcopy(state)
    pending_plan = dict(next_state.get("pending_plan") or {})
    if pending_plan and str(pending_plan.get("execution_date")) == resolved_execution_date:
        next_state["pending_plan"] = {
            **pending_plan,
            "status": "reconciled",
            "reconcile_summary": summary,
            "reconcile_json_path": str(reconcile_json_path),
            "reconcile_csv_path": str(reconcile_csv_path),
            "journal_path": str(journal_path),
            "reconciled_at": now_iso(),
        }

    next_state["last_files"] = {
        **dict(next_state.get("last_files") or {}),
        "latest_reconcile_json": str(reconcile_json_path),
        "latest_reconcile_csv": str(reconcile_csv_path),
        "latest_journal": str(journal_path),
    }
    save_state(resolved_state_path, next_state)

    return {
        "state_path": resolved_state_path,
        "reconcile_json_path": reconcile_json_path,
        "reconcile_csv_path": reconcile_csv_path,
        "journal_path": journal_path,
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
    result = reconcile_paper_trade(
        paper_root=Path(strategy_config["paper_root"]),
        signal_name=str(strategy_config["signal_name"]),
        execution_date=args.execution_date,
        state_path=args.state_path,
        order_plan_path=args.order_plan,
        fills_path=args.fills,
        positions_path=args.positions,
        account_path=args.account,
        initial_capital=args.initial_capital,
        top_n=args.top_n,
        cash_ratio=args.cash_ratio,
        min_volume=args.min_volume,
    )

    summary = result["summary"]
    print(f"[reconcile] date: {summary['execution_date']}")
    print(
        "[reconcile] counts: "
        f"constrained={summary['constrained_count']} "
        f"mismatch={summary['mismatch_count']} "
        f"missing_price={summary['missing_price_count']}"
    )
    print(
        "[reconcile] account: "
        f"equity={summary['total_equity']:.2f} "
        f"nav={summary['nav']:.6f} "
        f"daily_pnl={summary['daily_pnl']:.2f}"
    )
    print(f"[save] reconcile json: {result['reconcile_json_path']}")
    print(f"[save] reconcile csv:  {result['reconcile_csv_path']}")
    print(f"[save] journal:        {result['journal_path']}")
    print(f"[save] state:          {result['state_path']}")


if __name__ == "__main__":
    main()
