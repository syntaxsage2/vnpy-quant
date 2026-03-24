from __future__ import annotations

import json
from datetime import date, datetime

import polars as pl
import pytest

from vnpy.alpha.strategy.backtesting import BacktestingEngine
from vnpy.alpha.strategy.strategies.top_n_signal_strategy import TopNSignalStrategy
from vnpy.trader.constant import Exchange, Interval
from vnpy.trader.object import BarData


class FakeLab:
    """Minimal AlphaLab stub for synthetic backtesting tests."""

    def __init__(self, bars: dict[str, list[BarData]], contract_settings: dict[str, dict]) -> None:
        self._bars = bars
        self._contract_settings = contract_settings

    def load_contract_setttings(self) -> dict:
        return self._contract_settings

    def load_bar_data(
        self,
        vt_symbol: str,
        interval: Interval | str,
        start: datetime,
        end: datetime,
    ) -> list[BarData]:
        if isinstance(interval, str):
            interval = Interval(interval)

        return [
            bar
            for bar in self._bars.get(vt_symbol, [])
            if bar.interval == interval and start <= bar.datetime <= end
        ]


def make_bar(
    vt_symbol: str,
    dt: datetime,
    open_price: float,
    high_price: float | None = None,
    low_price: float | None = None,
    close_price: float | None = None,
) -> BarData:
    """Create a daily bar for synthetic backtesting tests."""
    symbol, exchange_value = vt_symbol.split(".")
    exchange = Exchange(exchange_value)
    high_price = open_price if high_price is None else high_price
    low_price = open_price if low_price is None else low_price
    close_price = open_price if close_price is None else close_price

    return BarData(
        symbol=symbol,
        exchange=exchange,
        datetime=dt,
        interval=Interval.DAILY,
        volume=1_000,
        turnover=close_price * 1_000,
        open_interest=0,
        open_price=open_price,
        high_price=high_price,
        low_price=low_price,
        close_price=close_price,
        gateway_name="TEST",
    )


def make_signal_df(rows: list[dict]) -> pl.DataFrame:
    """Create a vn.py-compatible signal DataFrame."""
    return pl.DataFrame(rows).with_columns(
        pl.col("datetime").cast(pl.Datetime("ns"))
    ).sort(["datetime", "signal"], descending=[False, True])


def prepare_lab(bars: dict[str, list[BarData]]) -> FakeLab:
    """Create an in-memory lab stub with synthetic bar data."""
    contract_settings = {
        vt_symbol: {
            "long_rate": 0.0,
            "short_rate": 0.0,
            "size": 1.0,
            "pricetick": 0.01,
        }
        for vt_symbol in bars
    }
    return FakeLab(bars, json.loads(json.dumps(contract_settings)))


def run_engine(
    lab: FakeLab,
    bars: dict[str, list[BarData]],
    signal_df: pl.DataFrame,
    tradability_table: dict[tuple[date, str], dict[str, float]] | None = None,
    *,
    trade_on_signal_bar: bool,
    execution_price_mode: str,
    capital: int = 100,
    price_add: float = 0.2,
) -> BacktestingEngine:
    """Run a backtest with synthetic daily bars."""
    all_datetimes = [
        bar.datetime
        for symbol_bars in bars.values()
        for bar in symbol_bars
    ]

    engine = BacktestingEngine(lab)
    engine.set_parameters(
        vt_symbols=sorted(bars.keys()),
        interval=Interval.DAILY,
        start=min(all_datetimes),
        end=max(all_datetimes),
        capital=capital,
    )
    engine.add_strategy(
        TopNSignalStrategy,
        {
            "top_n": 1,
            "cash_ratio": 1.0,
            "min_volume": 1,
            "price_add": price_add,
            "tradability_table": tradability_table or {},
            "execution_price_mode": execution_price_mode,
        },
        signal_df,
        trade_on_signal_bar=trade_on_signal_bar,
    )
    engine.load_data()
    engine.run_backtesting()
    return engine


def test_trade_on_signal_bar_executes_at_execution_day_open() -> None:
    """T+1 execution signals should fill on the execution day open, not one bar later."""
    vt_symbol = "600000.SSE"
    bars = {
        vt_symbol: [
            make_bar(vt_symbol, datetime(2025, 1, 1), 10.0),
            make_bar(vt_symbol, datetime(2025, 1, 2), 11.0, high_price=11.5, low_price=10.8, close_price=11.0),
        ]
    }
    lab = prepare_lab(bars)
    signal_df = make_signal_df([
        {"datetime": datetime(2025, 1, 2), "vt_symbol": vt_symbol, "signal": 1.0, "rank": 1}
    ])

    engine = run_engine(
        lab,
        bars,
        signal_df,
        trade_on_signal_bar=True,
        execution_price_mode="open",
    )

    trades = engine.get_all_trades()
    assert len(trades) == 1
    trade = trades[0]
    assert trade.datetime == datetime(2025, 1, 2)
    assert trade.price == pytest.approx(11.0)
    assert trade.volume == 9
    assert engine.strategy.pos_data[vt_symbol] == 9


def test_default_backtest_mode_delays_fill_to_next_bar() -> None:
    """Without same-bar execution, the order should fill on the next available bar."""
    vt_symbol = "600000.SSE"
    bars = {
        vt_symbol: [
            make_bar(vt_symbol, datetime(2025, 1, 1), 10.0),
            make_bar(vt_symbol, datetime(2025, 1, 2), 11.0, high_price=11.5, low_price=10.8, close_price=11.0),
            make_bar(vt_symbol, datetime(2025, 1, 3), 12.0, high_price=12.2, low_price=11.5, close_price=12.0),
        ]
    }
    lab = prepare_lab(bars)
    signal_df = make_signal_df([
        {"datetime": datetime(2025, 1, 2), "vt_symbol": vt_symbol, "signal": 1.0, "rank": 1}
    ])

    engine = run_engine(
        lab,
        bars,
        signal_df,
        trade_on_signal_bar=False,
        execution_price_mode="close",
    )

    trades = engine.get_all_trades()
    assert len(trades) == 1
    trade = trades[0]
    assert trade.datetime == datetime(2025, 1, 3)
    assert trade.price == pytest.approx(12.0)


def test_limit_up_buy_is_skipped() -> None:
    """A limit-up target should not generate a buy fill on the execution day."""
    vt_symbol = "600000.SSE"
    bars = {
        vt_symbol: [
            make_bar(vt_symbol, datetime(2025, 1, 1), 10.0),
            make_bar(vt_symbol, datetime(2025, 1, 2), 11.0, high_price=11.0, low_price=11.0, close_price=11.0),
        ]
    }
    tradability_table = {
        (date(2025, 1, 2), vt_symbol): {"up_limit": 11.0, "down_limit": 9.0, "open": 11.0}
    }
    lab = prepare_lab(bars)
    signal_df = make_signal_df([
        {"datetime": datetime(2025, 1, 2), "vt_symbol": vt_symbol, "signal": 1.0, "rank": 1}
    ])

    engine = run_engine(
        lab,
        bars,
        signal_df,
        tradability_table,
        trade_on_signal_bar=True,
        execution_price_mode="open",
    )

    trades = engine.get_all_trades()
    assert trades == []
    assert engine.cash == 100
    assert engine.strategy.pos_data[vt_symbol] == 0

    diagnostics = engine.strategy.rebalance_diagnostics
    assert len(diagnostics) == 1
    assert diagnostics[0]["buy_limit_up"] == 1
    assert diagnostics[0]["buy_ok"] == 0
    assert diagnostics[0]["actual_holdings"] == 0


def test_limit_down_sell_keeps_position_without_forced_substitution() -> None:
    """A blocked sell should keep the old holding and should not force a replacement buy."""
    old_symbol = "600000.SSE"
    new_symbol = "000001.SZSE"
    bars = {
        old_symbol: [
            make_bar(old_symbol, datetime(2025, 1, 1), 10.0),
            make_bar(old_symbol, datetime(2025, 1, 2), 10.0),
            make_bar(old_symbol, datetime(2025, 1, 3), 9.0, high_price=9.0, low_price=9.0, close_price=9.0),
        ],
        new_symbol: [
            make_bar(new_symbol, datetime(2025, 1, 1), 5.0),
            make_bar(new_symbol, datetime(2025, 1, 2), 5.0),
            make_bar(new_symbol, datetime(2025, 1, 3), 5.0),
        ],
    }
    tradability_table = {
        (date(2025, 1, 3), old_symbol): {"up_limit": 11.0, "down_limit": 9.0, "open": 9.0},
        (date(2025, 1, 3), new_symbol): {"up_limit": 5.5, "down_limit": 4.5, "open": 5.0},
    }
    lab = prepare_lab(bars)
    signal_df = make_signal_df([
        {"datetime": datetime(2025, 1, 2), "vt_symbol": old_symbol, "signal": 1.0, "rank": 1},
        {"datetime": datetime(2025, 1, 3), "vt_symbol": new_symbol, "signal": 1.0, "rank": 1},
    ])

    engine = run_engine(
        lab,
        bars,
        signal_df,
        tradability_table,
        trade_on_signal_bar=True,
        execution_price_mode="open",
        capital=100,
        price_add=0.0,
    )

    trades = engine.get_all_trades()
    assert len(trades) == 1
    assert trades[0].vt_symbol == old_symbol
    assert trades[0].datetime == datetime(2025, 1, 2)

    assert engine.strategy.pos_data[old_symbol] == 10
    assert engine.strategy.pos_data[new_symbol] == 0

    diagnostics = engine.strategy.rebalance_diagnostics
    assert len(diagnostics) == 2
    rebalance = diagnostics[1]
    assert rebalance["sell_limit_down"] == 1
    assert rebalance["sell_ok"] == 0
    assert rebalance["actual_holdings"] == 1
