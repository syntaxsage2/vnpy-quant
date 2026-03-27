"""
Shared strategy-path configuration for paper trading.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


ROOT_DIR: Path = Path(__file__).resolve().parents[1]
PAPER_TRADING_ROOT: Path = ROOT_DIR / "research_lab" / "paper_trading"
ML_OUTPUT_ROOT: Path = ROOT_DIR / "research_lab" / "ml_output_v5"

DEFAULT_STRATEGY: str = "monthly"

STRATEGY_CONFIGS: dict[str, dict[str, Any]] = {
    "monthly": {
        "label": "月频",
        "signal_name": "v5fix_top30_monthly",
        "paper_root": PAPER_TRADING_ROOT / "monthly",
        "result_dir": ML_OUTPUT_ROOT / "current_monthly",
        "rebalance_csv": ML_OUTPUT_ROOT / "current_monthly" / "v5fix_top30_monthly_rebalance.csv",
    },
    "biweekly": {
        "label": "双周",
        "signal_name": "v5fix_top30_biweekly",
        "paper_root": PAPER_TRADING_ROOT / "biweekly",
        "result_dir": ML_OUTPUT_ROOT / "current_biweekly",
        "rebalance_csv": ML_OUTPUT_ROOT / "current_biweekly" / "v5fix_top30_biweekly_rebalance.csv",
    },
}


def strategy_choices(include_both: bool = False) -> tuple[str, ...]:
    """Return CLI strategy choices."""
    choices = tuple(STRATEGY_CONFIGS.keys())
    if include_both:
        return choices + ("both",)
    return choices


def get_strategy_config(strategy: str) -> dict[str, Any]:
    """Return a copy of the configured strategy metadata."""
    if strategy not in STRATEGY_CONFIGS:
        raise KeyError(f"Unknown strategy: {strategy}")
    return dict(STRATEGY_CONFIGS[strategy])


def resolve_strategy_config(
    strategy: str,
    *,
    paper_root: Path | None = None,
    signal_name: str | None = None,
    rebalance_csv: Path | None = None,
) -> dict[str, Any]:
    """Resolve runtime config, allowing explicit overrides on top of defaults."""
    config = get_strategy_config(strategy)
    if paper_root is not None:
        config["paper_root"] = paper_root
    if signal_name is not None:
        config["signal_name"] = signal_name
    if rebalance_csv is not None:
        config["rebalance_csv"] = rebalance_csv
    return config
