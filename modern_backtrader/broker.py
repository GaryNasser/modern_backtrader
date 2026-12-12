"""Portfolio accounting and order execution.

``Broker`` reads prices from a :class:`~modern_backtrader.data_feeds.DataFeeds`
instance and never owns a clock of its own.  ``Portfolio`` contains the pure
accounting logic and is also usable on its own.
"""

from __future__ import annotations

import copy
import logging
from collections import defaultdict
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd

from modern_backtrader.data_feeds import DataFeeds, NoBarError


log = logging.getLogger(__name__)


def _validate_rate(value: float, name: str) -> float:
    value = float(value)
    if not 0 <= value < 1:
        raise ValueError(f"{name} must be in [0, 1), got {value!r}")
    return value


class Portfolio:
    def __init__(
        self,
        initial_cash: float = 100_000,
        short_leverage: float = 2.0,
        lot_size: int = 100,
    ) -> None:
        if lot_size < 1:
            raise ValueError("lot_size must be >= 1")
        self.cash = float(initial_cash)
        self.short_leverage = float(short_leverage)
        self.lot_size = int(lot_size)
        # holdings: {symbol: {'quantity': int, 'avg_cost': float}}
        self.holdings: dict[str, dict[str, float]] = defaultdict(dict)

    @property
    def symbols(self) -> list[str]:
        return list(self.holdings.keys())

    def _transact(
        self,
        symbol: str,
        delta: float,
        adjusted_price: float,
        commission: float,
    ) -> dict[str, float]:
        """Apply a signed quantity change and return the fill summary."""

        if delta == 0:
            return {"price": adjusted_price, "quantity": 0.0}
        old = self.holdings.get(symbol, {"quantity": 0, "avg_cost": 0.0})
        old_q = old["quantity"]
        old_cost = old["avg_cost"]
        abs_delta = abs(delta)
        turnover = adjusted_price * abs_delta
        fees = commission * turnover

        if delta > 0:
            self.cash -= turnover + fees
        else:
            self.cash += turnover - fees
        new_q = old_q + delta

        if old_q == 0:
            if delta > 0:
                new_cost = (turnover + fees) / abs_delta
            else:
                new_cost = (turnover - fees) / abs_delta
        elif new_q == 0:
            del self.holdings[symbol]
            return {"price": adjusted_price, "quantity": abs_delta}
        elif old_q * new_q < 0:
            if new_q > 0:
                new_cost = adjusted_price * (1 + commission)
            else:
                new_cost = adjusted_price * (1 - commission)
        elif abs(new_q) > abs(old_q):
            if new_q > 0:
                prev_total_cost = old_cost * old_q
                new_cost = (prev_total_cost + turnover + fees) / new_q
            else:
                prev_total_value = old_cost * abs(old_q)
                new_cost = (prev_total_value + (turnover - fees)) / abs(new_q)
        else:
            new_cost = old_cost

        self.holdings[symbol]["avg_cost"] = new_cost
        self.holdings[symbol]["quantity"] = new_q

        return {"price": adjusted_price, "quantity": abs_delta}

    def buy(
        self,
        symbols: str | list[str],
        prices: Mapping[str, float],
        weights: Mapping[str, float] | None = None,
        commission: float = 0.0003,
        slippage: float = 0.003,
    ) -> dict[str, dict]:
        if isinstance(symbols, str):
            symbols = [symbols]
        symbols = list(symbols)
        if not symbols:
            return {}

        missing = [symbol for symbol in symbols if symbol not in prices]
        if missing:
            raise KeyError(f"No price provided for {missing}")

        if weights is None:
            weights = {symbol: 1 / len(symbols) for symbol in symbols}
        else:
            weights = dict(weights)
            if set(weights) != set(symbols):
                raise ValueError("weights must have exactly the same keys as symbols")
            if any(not np.isfinite(weight) or weight < 0 for weight in weights.values()):
                raise ValueError("weights must be finite and non-negative")
            if sum(weights.values()) > 1 + 1e-9:
                raise ValueError(
                    f"weights must sum to at most 1, got {sum(weights.values()):.6f}"
                )

        cur_cash = self.cash
        logs: dict[str, dict] = {}
        for symbol in symbols:
            budget = cur_cash * weights[symbol]
            adjusted_price = prices[symbol] * (1 + slippage)
            cost_per_share = adjusted_price * (1 + commission)
            target_quantity = int(budget / cost_per_share / self.lot_size) * self.lot_size

            if target_quantity == 0:
                log.info(
                    "Insufficient funds to trade %s: allocated %.2f, lot cost %.2f",
                    symbol,
                    budget,
                    cost_per_share * self.lot_size,
                )
                continue

            logs[symbol] = self._transact(symbol, target_quantity, adjusted_price, commission)

        return logs

    def sell(
        self,
        symbols: str | list[str],
        prices: Mapping[str, float],
        quantities: Mapping[str, int] | None = None,
        commission: float = 0.0008,
        slippage: float = 0.003,
    ) -> dict[str, dict]:
        if isinstance(symbols, str):
            symbols = [symbols]
        symbols = list(symbols)
        logs: dict[str, dict] = {}

        def get_net_value() -> float:
            return self.cash + sum(
                position["quantity"] * prices[symbol]
                for symbol, position in self.holdings.items()
            )

        def get_short_value() -> float:
            return sum(
                -position["quantity"] * prices[symbol]
                for symbol, position in self.holdings.items()
                if position["quantity"] < 0
            )

        auto_short_symbols: list[str] = []
        if quantities is None:
            auto_short_symbols = [
                symbol
                for symbol in symbols
                if self.holdings.get(symbol, {}).get("quantity", 0) <= 0
            ]

        for symbol in symbols:
            position = self.holdings.get(symbol, {"quantity": 0, "avg_cost": 0.0})
            old_q = position["quantity"]
            adjusted_price = prices[symbol] * (1 - slippage)

            if quantities is not None:
                qty = quantities.get(symbol, 0)
                if qty == 0:
                    continue
            else:
                if old_q > 0:
                    qty = old_q
                else:
                    if not auto_short_symbols:
                        continue
                    remaining = get_net_value() * self.short_leverage - get_short_value()
                    if remaining <= 0:
                        continue
                    quota = remaining / len(auto_short_symbols)
                    qty = int(quota / adjusted_price / self.lot_size) * self.lot_size
                    if qty <= 0:
                        continue

            new_q = old_q - qty
            if new_q < 0:
                before_short = get_short_value()
                if old_q < 0:
                    before_short += old_q * prices[symbol]
                after_short = before_short + (-new_q) * adjusted_price

                max_short = get_net_value() * self.short_leverage
                if after_short > max_short:
                    continue

            logs[symbol] = self._transact(symbol, -qty, adjusted_price, commission)

        return logs

    def close(
        self,
        prices: Mapping[str, float],
        commission: float = 0.0003,
        slippage: float = 0.003,
        *,
        sell_commission: float = 0.0008,
    ) -> dict[str, dict]:
        logs: dict[str, dict] = {}
        for symbol, position in list(self.holdings.items()):
            if symbol not in prices:
                continue
            qty = position["quantity"]
            if qty == 0:
                continue
            if qty > 0:
                adjusted_price = prices[symbol] * (1 - slippage)
                fee = sell_commission
            else:
                adjusted_price = prices[symbol] * (1 + slippage)
                fee = commission
            result = self._transact(symbol, -qty, adjusted_price, fee)
            if result:
                logs[symbol] = result
        return logs

    def nav(self, prices: Mapping[str, float]) -> float:
        """Net liquidation value at the given prices."""

        value = float(self.cash)
        for symbol, position in self.holdings.items():
            if symbol not in prices:
                raise KeyError(f"No price provided for holding {symbol!r}")
            price = float(prices[symbol])
            if not np.isfinite(price):
                raise ValueError(f"Non-finite price for {symbol!r}")
            value += position["quantity"] * price
        return value

    def rebalance(
        self,
        targets: Mapping[str, float],
        prices: Mapping[str, float],
        *,
        commission: float = 0.0003,
        sell_commission: float = 0.0008,
        slippage: float = 0.003,
        band: float = 0.0,
    ) -> dict[str, dict]:
        """Move the named symbols towards target NAV weights (long only)."""

        if band < 0:
            raise ValueError("band must be non-negative")
        targets = dict(targets)
        if not targets:
            return {}
        if any(not np.isfinite(weight) or weight < 0 or weight > 1 for weight in targets.values()):
            raise ValueError("target weights must be finite and in [0, 1]")
        if sum(targets.values()) > 1 + 1e-9:
            raise ValueError("target weights must sum to at most 1")

        nav = self.nav(prices)
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError(f"Cannot rebalance with NAV {nav!r}")

        orders: dict[str, float] = {}
        for symbol, weight in targets.items():
            price = float(prices[symbol])
            if not np.isfinite(price) or price <= 0:
                raise ValueError(f"Invalid price for {symbol!r}: {price!r}")
            target_quantity = int((nav * weight) / price / self.lot_size) * self.lot_size
            current = self.holdings.get(symbol, {}).get("quantity", 0)
            delta = target_quantity - current
            if band and current:
                current_weight = current * price / nav
                if abs(weight - current_weight) < band:
                    continue
            if delta == 0:
                continue
            orders[symbol] = delta

        logs: dict[str, dict] = {}
        for symbol, delta in orders.items():
            if delta >= 0:
                continue
            adjusted_price = prices[symbol] * (1 - slippage)
            result = self._transact(symbol, delta, adjusted_price, sell_commission)
            result["side"] = "sell"
            logs[symbol] = result

        for symbol, delta in orders.items():
            if delta <= 0:
                continue
            adjusted_price = prices[symbol] * (1 + slippage)
            cost_per_share = adjusted_price * (1 + commission)
            affordable = int(self.cash / cost_per_share / self.lot_size) * self.lot_size
            quantity = min(delta, affordable)
            if quantity <= 0:
                continue
            result = self._transact(symbol, quantity, adjusted_price, commission)
            result["side"] = "buy"
            logs[symbol] = result

        return logs

    def __repr__(self) -> str:
        if not self.holdings:
            return f"Portfolio(cash={self.cash})"
        return f"Portfolio(cash={self.cash}, holdings={dict(self.holdings)})"


class Broker:
    """Execute orders against the current bar of a :class:`DataFeeds` clock."""

    _TRADE_COLUMNS = ["date", "symbol", "at", "side", "price", "quantity"]

    def __init__(
        self,
        feeds: DataFeeds,
        *,
        initial_cash: float = 100_000,
        short_leverage: float = 1.0,
        lot_size: int = 100,
        commission: float = 0.0003,
        sell_commission: float = 0.0008,
        slippage: float = 0.003,
    ) -> None:
        if not isinstance(feeds, DataFeeds):
            raise TypeError("Broker requires a DataFeeds instance")
        self.feeds = feeds
        self.initial_cash = float(initial_cash)
        self.short_leverage = float(short_leverage)
        self.lot_size = int(lot_size)
        self.commission = _validate_rate(commission, "commission")
        self.sell_commission = _validate_rate(sell_commission, "sell_commission")
        self.slippage = _validate_rate(slippage, "slippage")
        self.portfolio: Portfolio
        self.performance: pd.DataFrame | None
        self.trade_log: pd.DataFrame
        self.portfolio_log: pd.DataFrame
        self.reset()

    # -- state -----------------------------------------------------------
    def reset(self) -> None:
        self.portfolio = Portfolio(self.initial_cash, self.short_leverage, self.lot_size)
        self.performance = None
        self.trade_log = pd.DataFrame(columns=self._TRADE_COLUMNS)
        self.portfolio_log = pd.DataFrame(columns=["date", "position"])

    def _resolve_rate(
        self, value: float | None, fallback: float, name: str
    ) -> float:
        return _validate_rate(fallback if value is None else value, name)

    # -- pricing ---------------------------------------------------------
    def _exact_prices(self, symbols: list[str], at: str) -> dict[str, float]:
        prices: dict[str, float] = {}
        for symbol in symbols:
            try:
                prices[symbol] = self.feeds.price(symbol, at=at, missing="raise")
            except NoBarError:
                log.warning("Skipping %s at %s: no %s bar", symbol, self.feeds.now, at)
        return prices

    def _valuation_prices(self, symbols: list[str], at: str = "open") -> dict[str, float]:
        prices: dict[str, float] = {}
        for symbol in symbols:
            try:
                prices[symbol] = self.feeds.price(symbol, at=at, missing="raise")
            except NoBarError:
                price = self.feeds.price(symbol, "close", missing="ffill")
                if pd.isna(price):
                    raise ValueError(f"Cannot value {symbol!r}: no close price available")
                prices[symbol] = price
        return prices

    # -- order entry -----------------------------------------------------
    def buy(
        self,
        symbols: str | list[str],
        at: Literal["open", "close"] = "open",
        weights: Mapping[str, float] | None = None,
        *,
        commission: float | None = None,
        slippage: float | None = None,
    ) -> dict[str, dict]:
        commission = self._resolve_rate(commission, self.commission, "commission")
        slippage = self._resolve_rate(slippage, self.slippage, "slippage")
        names = [symbols] if isinstance(symbols, str) else list(symbols)
        prices = self._exact_prices(names, at)
        if not prices:
            return {}
        traded = [name for name in names if name in prices]
        effective_weights = None
        if weights is not None:
            effective_weights = {name: weights[name] for name in traded if name in weights}
            if set(effective_weights) != set(traded):
                missing = sorted(set(traded) - set(effective_weights))
                raise ValueError(f"weights missing for symbols {missing}")
        logs = self.portfolio.buy(
            traded, prices, effective_weights, commission=commission, slippage=slippage
        )
        if logs:
            self._record_trades(at, logs, default_side="buy")
            self._record_portfolio()
        return logs

    def sell(
        self,
        symbols: str | list[str],
        at: Literal["open", "close"] = "open",
        quantities: Mapping[str, int] | None = None,
        *,
        commission: float | None = None,
        slippage: float | None = None,
    ) -> dict[str, dict]:
        commission = self._resolve_rate(commission, self.sell_commission, "commission")
        slippage = self._resolve_rate(slippage, self.slippage, "slippage")
        names = [symbols] if isinstance(symbols, str) else list(symbols)
        exact = self._exact_prices(names, at)
        if not exact:
            return {}
        holdings = list(self.portfolio.holdings)
        prices = self._valuation_prices(holdings, at)
        prices.update(exact)
        traded = [name for name in names if name in exact]
        logs = self.portfolio.sell(
            traded, prices, quantities, commission=commission, slippage=slippage
        )
        if logs:
            self._record_trades(at, logs, default_side="sell")
            self._record_portfolio()
        return logs

    def close(
        self,
        at: Literal["open", "close"] = "open",
        *,
        commission: float | None = None,
        sell_commission: float | None = None,
        slippage: float | None = None,
    ) -> dict[str, dict]:
        commission = self._resolve_rate(commission, self.commission, "commission")
        sell_commission = self._resolve_rate(
            sell_commission, self.sell_commission, "sell_commission"
        )
        slippage = self._resolve_rate(slippage, self.slippage, "slippage")
        symbol_list = list(self.portfolio.holdings)
        if not symbol_list:
            return {}
        prices = self._exact_prices(symbol_list, at)
        if not prices:
            return {}
        logs = self.portfolio.close(
            prices,
            commission=commission,
            slippage=slippage,
            sell_commission=sell_commission,
        )
        if logs:
            self._record_trades(at, logs, default_side="close")
            self._record_portfolio()
        return logs

    def rebalance(
        self,
        targets: Mapping[str, float],
        at: Literal["open", "close"] = "open",
        *,
        commission: float | None = None,
        sell_commission: float | None = None,
        slippage: float | None = None,
        band: float = 0.0,
    ) -> dict[str, dict]:
        commission = self._resolve_rate(commission, self.commission, "commission")
        sell_commission = self._resolve_rate(
            sell_commission, self.sell_commission, "sell_commission"
        )
        slippage = self._resolve_rate(slippage, self.slippage, "slippage")
        targets = dict(targets)
        if not targets:
            return {}
        exact = self._exact_prices(list(targets), at)
        targets = {symbol: weight for symbol, weight in targets.items() if symbol in exact}
        if not targets:
            return {}
        prices = self._valuation_prices(list(self.portfolio.holdings), at)
        prices.update(exact)
        logs = self.portfolio.rebalance(
            targets,
            prices,
            commission=commission,
            sell_commission=sell_commission,
            slippage=slippage,
            band=band,
        )
        if logs:
            self._record_trades(at, logs, default_side="buy")
            self._record_portfolio()
        return logs

    # -- logging ---------------------------------------------------------
    def _record_trades(
        self,
        at: str,
        logs: Mapping[str, Mapping[str, Any]],
        default_side: str,
    ) -> None:
        rows = []
        for symbol, result in logs.items():
            rows.append(
                {
                    "date": self.feeds.now,
                    "symbol": symbol,
                    "at": at,
                    "side": result.get("side", default_side),
                    "price": result["price"],
                    "quantity": result["quantity"],
                }
            )
        records = pd.DataFrame(rows, columns=self._TRADE_COLUMNS)
        self.trade_log = pd.concat([self.trade_log, records], ignore_index=True)

    def _record_portfolio(self) -> None:
        record = pd.DataFrame(
            {"date": [self.feeds.now], "position": [copy.deepcopy(self.portfolio)]}
        )
        self.portfolio_log = pd.concat([self.portfolio_log, record], ignore_index=True)

    # -- performance -----------------------------------------------------
    def analyse_performance(self) -> pd.DataFrame:
        dates = self.feeds.trading_dates
        perf = pd.DataFrame(index=dates)
        perf.index.name = "date"

        positions: list[Portfolio | None] = [None] * len(dates)
        if len(self.portfolio_log):
            ledger = self.portfolio_log.copy()
            ledger["session"] = pd.to_datetime(ledger["date"]).dt.normalize()
            ledger = ledger.drop_duplicates("session", keep="last").set_index("session")
            aligned = ledger["position"].reindex(dates).tolist()
            positions = aligned

        initial = Portfolio(self.initial_cash, self.short_leverage, self.lot_size)
        current: Portfolio | None = None
        resolved: list[Portfolio] = []
        for position in positions:
            if isinstance(position, Portfolio):
                current = position
            resolved.append(current if current is not None else initial)

        navs: list[float] = []
        for date, position in zip(dates, resolved):
            value = position.cash
            for symbol, holding in position.holdings.items():
                price = self.feeds.price(symbol, "close", date=date, missing="session")
                if pd.isna(price):
                    raise ValueError(
                        f"Cannot value holding {symbol!r} on {date}: no close price"
                    )
                value += holding["quantity"] * price
            navs.append(value)

        perf["position"] = resolved
        perf["nav"] = navs
        self.performance = perf
        return perf
