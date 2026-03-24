"""
One-click pipeline: factor_pipeline -> signal_generator -> vnpy_backtest -> compare.

Usage:
    python scripts/run_pipeline.py                    # Full v4a pipeline
    python scripts/run_pipeline.py --skip-factors     # Skip factor rebuild (use cache)
    python scripts/run_pipeline.py --steps signal backtest compare   # Run selected steps
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parents[1]
SCRIPTS_DIR: Path = ROOT_DIR / "scripts"


def run_step(name: str, cmd: list[str]) -> bool:
    """Run a pipeline step and return True if successful."""
    print(f"\n{'='*60}")
    print(f"  STEP: {name}")
    print(f"  CMD:  {' '.join(cmd)}")
    print(f"{'='*60}\n")

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(ROOT_DIR))
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\nFAILED: {name} (exit code {result.returncode}, {elapsed:.1f}s)")
        return False

    print(f"\nDONE: {name} ({elapsed:.1f}s)")
    return True


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="One-click pipeline: factors -> signal -> backtest -> compare."
    )
    parser.add_argument(
        "--signal-name",
        type=str,
        default="v5_top30_monthly_v4a",
        help="Signal name for output files.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=30,
        help="Number of holdings per rebalance.",
    )
    parser.add_argument(
        "--freq",
        choices=("monthly", "biweekly"),
        default="monthly",
        help="Rebalance frequency.",
    )
    parser.add_argument(
        "--skip-factors",
        action="store_true",
        help="Skip factor table rebuild (use cached factor_table_v5.parquet).",
    )
    parser.add_argument(
        "--no-t1-shift",
        action="store_true",
        help="Disable T+1 execution shift.",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default="v4a",
        help="Output directory tag for backtest results.",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["signal", "backtest", "compare"],
        default=["signal", "backtest", "compare"],
        help="Which pipeline steps to run.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the pipeline."""
    args = parse_args()
    python = sys.executable
    total_t0 = time.time()
    failed: list[str] = []

    # Step 1: Signal Generation
    if "signal" in args.steps:
        cmd = [
            python, str(SCRIPTS_DIR / "signal_generator.py"),
            "--signal-name", args.signal_name,
            "--freq", args.freq,
            "--top-n", str(args.top_n),
        ]
        if args.no_t1_shift:
            cmd.append("--no-t1-shift")
        if not run_step("Signal Generation", cmd):
            failed.append("signal")
            print("WARNING: Signal generation failed, skipping remaining steps.")
            return

    # Step 2: VnPy Backtest
    if "backtest" in args.steps:
        cmd = [
            python, str(SCRIPTS_DIR / "vnpy_signal_backtest.py"),
            "--signal-name", args.signal_name,
            "--top-n", str(args.top_n),
            "--output-tag", args.output_tag,
        ]
        if not args.no_t1_shift:
            cmd.append("--trade-on-signal-bar")
        if not run_step("VnPy Backtest", cmd):
            failed.append("backtest")

    # Step 3: Compare
    if "compare" in args.steps:
        signal_path = ROOT_DIR / "research_lab" / "signal" / f"{args.signal_name}.parquet"
        cmd = [
            python, str(SCRIPTS_DIR / "compare_research_execution.py"),
            "--signal-path", str(signal_path),
            "--signal-name", args.signal_name,
            "--tag", args.output_tag,
        ]
        if args.signal_name.endswith("_v4a"):
            cmd.extend(["--baseline-signal-name", args.signal_name[:-4]])
        if not run_step("Research vs Execution Compare", cmd):
            failed.append("compare")

    # Summary
    total_elapsed = time.time() - total_t0
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE ({total_elapsed:.1f}s total)")
    if failed:
        print(f"  FAILED STEPS: {', '.join(failed)}")
    else:
        print("  ALL STEPS PASSED")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
