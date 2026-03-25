from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from uuid import uuid4

import pandas as pd
import polars as pl
import pytest

from scripts import tushare_daily_updater as updater


def make_local_test_dir(label: str) -> Path:
    """Create a workspace-local directory to avoid Windows temp permission issues."""
    root = Path.cwd() / ".tushare_updater_test_runs"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{label}_{uuid4().hex}"
    path.mkdir()
    return path


def test_append_to_parquet_rejects_invalid_input_and_preserves_file() -> None:
    """Invalid input should fail closed and leave the existing parquet untouched."""
    tmp_path = make_local_test_dir("schema_drift")
    parquet_path = tmp_path / "index.parquet"
    original = pl.DataFrame(
        {
            "trade_date": [date(2025, 1, 1)],
            "ts_code": ["000852.SH"],
            "con_codes": [["000001.SZ", "000002.SZ"]],
        }
    )
    original.write_parquet(parquet_path)

    bad_new = pl.DataFrame(
        {
            "trade_date": [date(2025, 1, 2)],
            "con_codes": [1],
        }
    )

    with pytest.raises(updater.UpdaterError):
        updater.append_to_parquet(
            parquet_path,
            bad_new,
            date_col="trade_date",
            key_cols=["trade_date", "ts_code"],
        )

    after = pl.read_parquet(parquet_path)
    assert after.to_dicts() == original.to_dicts()


def test_update_stock_daily_fails_closed_when_stk_limit_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A required stock_daily sub-interface failure should abort the update."""
    tmp_path = make_local_test_dir("stock_daily_fail")

    class FakePro:
        def daily(self, **kwargs):
            return pd.DataFrame(
                [
                    {
                        "ts_code": "000001.SZ",
                        "trade_date": "20250102",
                        "open": 10.0,
                        "high": 10.5,
                        "low": 9.8,
                        "close": 10.2,
                        "pct_chg": 2.0,
                        "vol": 1000.0,
                        "amount": 10000.0,
                    }
                ]
            )

        def stk_limit(self, **kwargs):
            raise RuntimeError("rate limit")

    stock_path = tmp_path / "stock_daily.parquet"
    monkeypatch.setattr(updater, "STOCK_DAILY_PATH", stock_path)
    monkeypatch.setattr(updater, "RATE_LIMIT_SLEEP", 0)

    with pytest.raises(updater.UpdaterError):
        updater.update_stock_daily(FakePro(), "20250102")

    assert not stock_path.exists()


def test_main_returns_nonzero_when_validation_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validation failures should propagate to a non-zero CLI exit code."""
    monkeypatch.setattr(
        updater,
        "run_updater",
        lambda **kwargs: (_ for _ in ()).throw(updater.ValidationError("bad validation")),
    )
    monkeypatch.setattr(sys, "argv", ["tushare_daily_updater.py", "--date", "20250102"])

    assert updater.main() == 1


def test_index_weight_fallback_uses_latest_past_snapshot() -> None:
    """Fallback constituents must not read snapshots later than the requested date."""
    tmp_path = make_local_test_dir("index_fallback")
    idx_path = tmp_path / "000852.SH.parquet"
    pl.DataFrame(
        {
            "trade_date": [
                date(2025, 1, 1),
                date(2025, 1, 10),
            ],
            "ts_code": ["000852.SH", "000852.SH"],
            "con_codes": [
                ["000001.SZ", "000002.SZ"],
                ["000003.SZ", "000004.SZ"],
            ],
            "weights": [
                [50.0, 50.0],
                [55.0, 45.0],
            ],
        }
    ).write_parquet(idx_path)

    con_codes, weights, fallback_date = updater._load_latest_valid_index_members(idx_path, "20250105")

    assert con_codes == ["000001.SZ", "000002.SZ"]
    assert weights == [50.0, 50.0]
    assert fallback_date == "2025-01-01"
