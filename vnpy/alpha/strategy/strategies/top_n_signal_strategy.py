from __future__ import annotations

import polars as pl
from datetime import date

from vnpy.trader.object import BarData, TradeData
from vnpy.trader.utility import floor_to

from vnpy.alpha.strategy.template import AlphaStrategy


class TopNSignalStrategy(AlphaStrategy):
    """Rebalance only on dates with explicit signal rows.

    Supports real trading constraints:
    - T+1 limit-up/limit-down/suspension filtering
    - Conservative unfilled order handling (no forced substitution)
    - Rebalance diagnostic logging
    """

    top_n: int = 30
    cash_ratio: float = 0.98
    min_volume: int = 100
    price_add: float = 0.02
    tradability_table: dict | None = None
    execution_price_mode: str = "close"

    def on_init(self) -> None:
        """Initialization callback."""
        self.rebalance_count: int = 0
        self.rebalance_diagnostics: list[dict] = []
        self.write_log("TopN signal strategy initialized")

    def on_trade(self, trade: TradeData) -> None:
        """Trade callback."""
        return None

    def _get_tradability(self, vt_symbol: str, dt) -> dict | None:
        """Look up tradability info for (date, vt_symbol).

        Returns dict with up_limit, down_limit, open or None if suspended.
        """
        if not self.tradability_table:
            return None

        d = dt.date() if hasattr(dt, "date") else dt
        return self.tradability_table.get((d, vt_symbol))

    def _is_limit_up(self, vt_symbol: str, bar: BarData, dt) -> bool:
        """Check if stock is at limit-up (cannot buy)."""
        info = self._get_tradability(vt_symbol, dt)
        if info and info["up_limit"] > 0:
            return bar.open_price >= info["up_limit"]
        return False

    def _is_limit_down(self, vt_symbol: str, bar: BarData, dt) -> bool:
        """Check if stock is at limit-down (cannot sell)."""
        info = self._get_tradability(vt_symbol, dt)
        if info and info["down_limit"] > 0:
            return bar.open_price <= info["down_limit"]
        return False

    def _get_reference_price(self, vt_symbol: str, bars: dict[str, BarData]) -> float:
        """Get execution-day reference price for sizing."""
        bar: BarData | None = bars.get(vt_symbol)
        if not bar:
            bar = self.strategy_engine.bars.get(vt_symbol)
        if not bar:
            return 0.0
        if self.execution_price_mode == "open":
            return bar.open_price
        return bar.close_price

    def on_bars(self, bars: dict[str, BarData]) -> None:
        """Only rebalance when the current datetime has signal rows.

        Implements execution spec:
        - Check T+1 tradability before buying/selling
        - Limit-up: cannot buy -> keep cash
        - Limit-down: cannot sell -> keep holding
        - Suspended: same as above
        - No forced substitution
        """
        signal_df: pl.DataFrame = self.get_signal()
        if signal_df.is_empty():
            return

        dt = self.strategy_engine.datetime

        ranked: pl.DataFrame = signal_df.sort("signal", descending=True).head(self.top_n)
        target_symbols: set[str] = set(ranked["vt_symbol"].to_list())
        current_symbols: set[str] = {
            vt_symbol for vt_symbol, pos in self.pos_data.items() if pos
        }

        # --- Diagnostic counters ---
        diag: dict = {
            "date": str(dt),
            "target_count": len(target_symbols),
            "sell_ok": 0,
            "sell_limit_down": 0,
            "sell_suspended": 0,
            "buy_ok": 0,
            "buy_limit_up": 0,
            "buy_suspended": 0,
            "hold_existing": 0,
        }

        # --- Step 1: Process sells (current holdings NOT in target) ---
        locked_symbols: set[str] = set()
        target_volumes: dict[str, float] = {}
        for vt_symbol in current_symbols.difference(target_symbols):
            current_pos: float = self.get_pos(vt_symbol)
            bar: BarData | None = bars.get(vt_symbol)
            if not bar:
                # Suspended -> cannot sell, keep holding
                diag["sell_suspended"] += 1
                locked_symbols.add(vt_symbol)
                self.set_target(vt_symbol, current_pos)
                target_volumes[vt_symbol] = current_pos
                continue
            if self._is_limit_down(vt_symbol, bar, dt):
                # Limit-down -> cannot sell, keep holding
                diag["sell_limit_down"] += 1
                locked_symbols.add(vt_symbol)
                self.set_target(vt_symbol, current_pos)
                target_volumes[vt_symbol] = current_pos
                continue
            # Can sell -> set target to 0
            self.set_target(vt_symbol, 0)
            target_volumes[vt_symbol] = 0.0
            diag["sell_ok"] += 1

        # --- Step 2: Collect target rows that can participate in rebalance ---
        allocation_rows: list[dict] = []
        for row in ranked.iter_rows(named=True):
            vt_symbol: str = row["vt_symbol"]
            current_pos: float = self.get_pos(vt_symbol)

            if vt_symbol in current_symbols:
                # Already holding -> rebalance on execution day if there is a live bar
                diag["hold_existing"] += 1
                bar = bars.get(vt_symbol)
                if not bar:
                    locked_symbols.add(vt_symbol)
                    self.set_target(vt_symbol, current_pos)
                    target_volumes[vt_symbol] = current_pos
                    continue
                allocation_rows.append(row)
                continue

            bar = bars.get(vt_symbol)
            if not bar:
                # Suspended -> cannot buy
                diag["buy_suspended"] += 1
                continue
            if self._is_limit_up(vt_symbol, bar, dt):
                # Limit-up -> cannot buy
                diag["buy_limit_up"] += 1
                continue

            # Can buy
            diag["buy_ok"] += 1
            allocation_rows.append(row)

        # --- Step 3: Keep blocked positions unchanged; allocate remaining capital equally ---
        locked_value: float = 0.0
        for vt_symbol in locked_symbols:
            current_pos = self.get_pos(vt_symbol)
            reference_price = self._get_reference_price(vt_symbol, bars)
            if current_pos > 0 and reference_price > 0:
                locked_value += current_pos * reference_price

        allocation_count: int = len(allocation_rows)
        target_value: float = 0.0
        if allocation_count > 0:
            allocatable_value: float = max(
                self.get_portfolio_value() * self.cash_ratio - locked_value,
                0.0
            )
            target_value = allocatable_value / allocation_count

            for row in allocation_rows:
                vt_symbol = row["vt_symbol"]
                bar = bars.get(vt_symbol)
                current_pos = self.get_pos(vt_symbol)
                reference_price = self._get_reference_price(vt_symbol, bars)
                if not bar or reference_price <= 0:
                    self.set_target(vt_symbol, current_pos)
                    target_volumes[vt_symbol] = current_pos
                    continue

                volume: float = floor_to(target_value / reference_price, self.min_volume)

                # Existing holdings may still be directionally blocked on execution day.
                if current_pos > 0:
                    if volume > current_pos and self._is_limit_up(vt_symbol, bar, dt):
                        self.set_target(vt_symbol, current_pos)
                        target_volumes[vt_symbol] = current_pos
                        continue
                    if volume < current_pos and self._is_limit_down(vt_symbol, bar, dt):
                        self.set_target(vt_symbol, current_pos)
                        target_volumes[vt_symbol] = current_pos
                        continue

                self.set_target(vt_symbol, volume)
                target_volumes[vt_symbol] = volume

        # --- Step 4: Record diagnostics ---
        projected_holdings: int = sum(1 for volume in target_volumes.values() if volume > 0)
        diag["actual_holdings"] = projected_holdings
        diag["cash_ratio_est"] = round(1.0 - projected_holdings / max(self.top_n, 1), 4)
        self.rebalance_diagnostics.append(diag)

        self.rebalance_count += 1
        self.execute_trading(
            bars,
            price_add=self.price_add,
            price_mode=self.execution_price_mode,
        )
        self.write_log(
            f"Rebalanced on {dt} | targets={diag['target_count']} "
            f"holdings={diag['actual_holdings']} "
            f"buy_ok={diag['buy_ok']} limit_up={diag['buy_limit_up']} "
            f"sell_ok={diag['sell_ok']} limit_down={diag['sell_limit_down']} "
            f"suspended_buy={diag['buy_suspended']} suspended_sell={diag['sell_suspended']}"
        )
