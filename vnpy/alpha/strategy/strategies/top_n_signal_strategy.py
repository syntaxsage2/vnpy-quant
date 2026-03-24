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
        forced_hold_symbols: set[str] = set()
        for vt_symbol in current_symbols.difference(target_symbols):
            bar: BarData | None = bars.get(vt_symbol)
            if not bar:
                # Suspended -> cannot sell, keep holding
                diag["sell_suspended"] += 1
                forced_hold_symbols.add(vt_symbol)
                continue
            if self._is_limit_down(vt_symbol, bar, dt):
                # Limit-down -> cannot sell, keep holding
                diag["sell_limit_down"] += 1
                forced_hold_symbols.add(vt_symbol)
                continue
            # Can sell -> set target to 0
            self.set_target(vt_symbol, 0)
            diag["sell_ok"] += 1

        # --- Step 2: Process buys (target symbols) ---
        buyable_rows: list[dict] = []
        for row in ranked.iter_rows(named=True):
            vt_symbol: str = row["vt_symbol"]

            if vt_symbol in current_symbols:
                # Already holding -> keep (will rebalance weight)
                diag["hold_existing"] += 1
                buyable_rows.append(row)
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
            buyable_rows.append(row)

        # --- Step 3: Equal-weight allocation across buyable + forced-hold ---
        # Total allocation targets = buyable from signal + forced-hold from failed sells
        total_positions = len(buyable_rows) + len(forced_hold_symbols)

        if total_positions > 0:
            target_value: float = self.get_portfolio_value() * self.cash_ratio / total_positions

            # Allocate to buyable signal targets
            for row in buyable_rows:
                vt_symbol = row["vt_symbol"]
                bar = bars.get(vt_symbol)
                if not bar or bar.close_price <= 0:
                    continue
                volume: float = floor_to(target_value / bar.close_price, self.min_volume)
                self.set_target(vt_symbol, volume)

            # Allocate to forced-hold positions (keep proportional)
            for vt_symbol in forced_hold_symbols:
                bar = bars.get(vt_symbol)
                if not bar or bar.close_price <= 0:
                    # Still suspended, keep current position as-is
                    continue
                volume = floor_to(target_value / bar.close_price, self.min_volume)
                self.set_target(vt_symbol, volume)

        # --- Step 4: Record diagnostics ---
        diag["actual_holdings"] = total_positions
        diag["cash_ratio_est"] = round(1.0 - total_positions / max(self.top_n, 1), 4)
        self.rebalance_diagnostics.append(diag)

        self.rebalance_count += 1
        self.execute_trading(bars, price_add=self.price_add)
        self.write_log(
            f"Rebalanced on {dt} | targets={diag['target_count']} "
            f"holdings={diag['actual_holdings']} "
            f"buy_ok={diag['buy_ok']} limit_up={diag['buy_limit_up']} "
            f"sell_ok={diag['sell_ok']} limit_down={diag['sell_limit_down']} "
            f"suspended_buy={diag['buy_suspended']} suspended_sell={diag['sell_suspended']}"
        )
