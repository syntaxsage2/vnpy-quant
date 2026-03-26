from datetime import date

import polars as pl
import pytest

pytest.importorskip("lightgbm")

from scripts.factor_pipeline_v5 import (
    WIN_10,
    add_analyst_features,
    compute_forward_returns,
    get_backtest_return_config,
)


def test_add_analyst_features_respects_report_dates() -> None:
    df = pl.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 5,
            "date": [date(2025, 7, day) for day in range(1, 6)],
            "_report_count_day": [None, None, 2.0, None, None],
            "_consensus_eps_day": [None, None, 1.5, None, None],
            "_avg_rating_day": [None, None, 4.0, None, None],
        }
    )

    out = add_analyst_features(df, window_size=3).sort("date")

    assert out["analyst_coverage_3m"].to_list() == [0.0, 0.0, 2.0, 2.0, 2.0]
    assert out["consensus_eps_3m"].to_list() == [0.0, 0.0, 1.5, 1.5, 1.5]
    assert out["avg_rating_3m"].to_list() == [0.0, 0.0, 4.0, 4.0, 4.0]


def test_compute_forward_returns_survives_post_filtering() -> None:
    df = pl.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 4,
            "date": [date(2025, 1, day) for day in range(1, 5)],
            "daily_return": [0.10, 0.20, -0.10, 0.05],
        }
    )

    out = compute_forward_returns(df, horizons=(2,))
    first_row = out.filter(pl.col("date") == date(2025, 1, 1))
    expected = (1.20 * 0.90) - 1
    assert first_row["label_fwd_return_2"][0] == pytest.approx(expected)

    filtered = out.filter(pl.col("date") != date(2025, 1, 2))
    filtered_first = filtered.filter(pl.col("date") == date(2025, 1, 1))
    assert filtered_first["label_fwd_return_2"][0] == pytest.approx(expected)


def test_get_backtest_return_config() -> None:
    assert get_backtest_return_config("monthly") == ("label_fwd_return", 20)
    assert get_backtest_return_config("biweekly") == ("label_fwd_return_10", WIN_10)
