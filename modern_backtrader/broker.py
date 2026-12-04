import copy
import logging
from datetime import datetime
import pandas as pd
from typing import Literal
from collections import defaultdict
from modern_backtrader.util import get_exchange_calender_index
from modern_backtrader.data_feeds import DataFeeds


class Portfolio:
    def __init__(self, initial_cash=100000, short_leverage=2.0):
        self.cash = initial_cash
        self.short_leverage = short_leverage
        # holding: {symbol: {'quantity': int, 'avg_cost': float}}
        self.holdings = defaultdict(dict)

    @property
    def symbols(self):
        return list(self.holdings.keys())

    def _transact(self, symbol, delta, adjusted_price, commission):
        """
        Execute an internal transaction for a given symbol, updating cash and holdings.

        This method adjusts the portfolio's cash balance and the position for the
        specified symbol based on the signed quantity delta and the adjusted execution
        price. It is designed for internal use by trading logic and returns a summary
        dictionary that can be used for logging. When the resulting position becomes
        zero, the holding entry is removed from the portfolio.

        :param symbol: The ticker symbol of the instrument being traded.
        :type symbol: str
        :param delta: The signed change in quantity. Positive values represent buys,
            negative values represent sells.
        :type delta: int
        :param adjusted_price: The execution price per share after adjustments.
        :type adjusted_price: float
        :param commission: The commission rate applied to the transaction turnover.
        :type commission: float
        :return: A dictionary containing the execution price and the absolute traded
            quantity, e.g. ``{'price': float, 'quantity': int}``.
        :rtype: dict
        """
        old = self.holdings.get(symbol, {'quantity': 0, 'avg_cost': 0.0})
        old_q = old['quantity']
        old_cost = old['avg_cost']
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
            return {'price': adjusted_price, 'quantity': abs_delta}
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

        self.holdings[symbol]['avg_cost'] = new_cost
        self.holdings[symbol]['quantity'] = new_q

        return {'price': adjusted_price, 'quantity': abs_delta}

    def buy(self, symbols: str | list[str], prices: dict[str, float], weights: dict[str, float] = None,
            commission=0.0003, slippage=0.003):
        if isinstance(symbols, str):
            symbols = [symbols]

        if weights is None:
            weights = {}
            default_weight = 1 / (len(symbols))
            for symbol in symbols:
                weights[symbol] = default_weight
        else:
            total = sum(weights.values())
            if total > 1:
                weights = {
                    symbol: weight / total
                    for symbol, weight in weights.items()
                }

        if len(symbols) != len(weights):
            raise ValueError(
                f"The number of symbols ({len(symbols)}) must equal the number of weights ({len(weights)})"
            )

        cur_cash = self.cash
        logs = defaultdict(dict)
        for symbol in symbols:
            budget = cur_cash * weights[symbol]
            adjusted_price = prices[symbol] * (1 + slippage)
            cost_per_share = adjusted_price * (1 + commission)
            target_quantity = int(budget / cost_per_share / 100) * 100

            if target_quantity == 0:
                logging.info(
                    f"Insufficient funds to trade {symbol}: "
                    f"allocated capital {budget:.2f}, "
                    f"adjusted price {adjusted_price:.2f}, "
                    f"minimum lot cost (100 shares) {cost_per_share * 100:.2f}"
                )
                continue

            logs[symbol] = self._transact(symbol, target_quantity, adjusted_price, commission)

        return logs

    def sell(self, symbols, prices, quantities=None,
             commission=0.0008, slippage=0.003):
        if isinstance(symbols, str):
            symbols = [symbols]

        logs = defaultdict(dict)

        def get_net_value():
            return self.cash + sum(
                p['quantity'] * prices[sym]
                for sym, p in self.holdings.items()
            )

        def get_short_value():
            return sum(
                -p['quantity'] * prices[sym]
                for sym, p in self.holdings.items()
                if p['quantity'] < 0
            )

        auto_short_symbols = []
        if quantities is None:
            auto_short_symbols = [
                s for s in symbols
                if self.holdings.get(s, {}).get('quantity', 0) <= 0
            ]

        for symbol in symbols:
            pos = self.holdings.get(symbol, {'quantity': 0, 'avg_cost': 0.0})
            old_q = pos['quantity']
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
                    qty = int(quota / adjusted_price / 100) * 100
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

    def close(self, prices, commission=0.0003, slippage=0.003):
        logs = defaultdict(dict)
        for symbol, pos in list(self.holdings.items()):
            qty = pos['quantity']
            if qty == 0:
                continue

            if qty > 0:
                delta = -qty
                adjusted_price = prices[symbol] * (1 - slippage)
            else:
                delta = -qty
                adjusted_price = prices[symbol] * (1 + slippage)

            result = self._transact(symbol, delta, adjusted_price, commission)
            if result:
                logs[symbol] = result

        return logs if logs else None

    def __repr__(self):
        if len(self.holdings) == 0:
            return f"Portfolio(cash={self.cash})"
        else:
            return f"Portfolio(cash={self.cash}, holdings={dict(self.holdings)})"

class Broker:
    def __init__(
            self,
            data: pd.DataFrame,
            backtest_start: str | datetime = None,
            backtest_end: str | datetime = None,
            step = 1,
            initial_cash = 100000,
            short_leverage=1,
            use_iterator = True
    ):
        self.data = data
        self.step = step
        self.data_start = data.index.min()
        self.data_end = data.index.max()

        self.backtest_start = backtest_start
        self.backtest_end = backtest_end

        offset = step if use_iterator else 0
        self.offset = offset
        self.start_idx = self.data.index.searchsorted(self.backtest_start) - offset
        self.end_idx = self.data.index.searchsorted(self.backtest_end, side='right') -step

        self.cursor = self.start_idx

        self.portfolio = Portfolio(initial_cash, short_leverage)
        self.performance = None
        self.trade_log = None
        self.portfolio_log = None

        self.reset_log()

    @property
    def backtest_start(self):
        return self._backtest_start

    @backtest_start.setter
    def backtest_start(self, start):
        start = self.data_start if start is None else pd.to_datetime(start)
        if start < self.data_start:
            self._backtest_start = self.data_start
        else:
            self._backtest_start = start

    @property
    def backtest_end(self):
        return self._backtest_end

    @backtest_end.setter
    def backtest_end(self, end):
        end = self.data_end if end is None else pd.to_datetime(end)
        if end > self.data_end:
            self._backtest_end = self.data_end
        else:
            self._backtest_end = end

    @classmethod
    def from_datafeeds(cls, feeds: DataFeeds, step=1, initial_cash=100000, short_leverage=1):
        data = feeds.data
        start = feeds.backtest_start
        end = feeds.backtest_end
        broker = cls(data, start, end, step=step, initial_cash=initial_cash, short_leverage=short_leverage)
        feeds.register(broker)
        return broker

    @property
    def cur_date(self):
        return self.data.index[self.cursor]

    def on_next(self, feeds: DataFeeds):
        self.cursor = feeds.cursor

    def reset_cursor(self):
        self.cursor = self.start_idx

    def reset_log(self):
        self.trade_log = pd.DataFrame(columns=['date', 'symbol', 'at', 'side', 'price', 'amount'])
        self.portfolio_log = pd.DataFrame(columns=['date', 'position'])
        date = self.backtest_start + pd.Timedelta(days=self.offset)
        self._record_portfolio(date)

    def reset_perf(self):
        self.performance = None

    def next(self, step: int = None):
        pos = self.cursor
        if pos < self.end_idx:
            step = self.step if step is None else step
            self.cursor = self.cursor + step
            logging.info(f"Cursor moved to {self.cursor} (date: {self.data.index[self.cursor]})")
            return True
        else:
            self.reset_cursor()
            self.analyse_performance()
            logging.debug(f"Cursor reached end of backtest period. Cursor has been reset to {self.cursor}")
            return False

    def _get_price(self, symbol, at, date: datetime = None):
        df = self.data.copy()
        date = self.cur_date if date is None else date
        return df[(df['ts_code'] == symbol) & (df.index == date)][at].iloc[0]

    def _get_prices(self, symbols, at):
        prices = {}

        for symbol in symbols:
            prices[symbol] = self._get_price(symbol, at)

        return prices

    def buy(
            self,
            symbols: str | list[str],
            at: Literal['open', 'close'] = 'open',
            weights: dict[str, float] = None
    ):
        if isinstance(symbols, str):
            symbols = [symbols]

        prices = self._get_prices(symbols, at)

        logs = self.portfolio.buy(symbols, prices, weights)
        if logs:
            self._record_trade(at, 'buy', logs)
            self._record_portfolio()

    def sell(
            self,
            symbols: str | list[str],
            at: Literal['open', 'close'] = 'open',
            quantities: dict[str, int] = None
    ):
        if isinstance(symbols, str):
            symbols = [symbols]
        all_symbols = list(set(symbols + self.portfolio.symbols))

        prices = self._get_prices(all_symbols, at)

        logs = self.portfolio.sell(symbols, prices, quantities)
        if logs is not None:
            self._record_trade(at, 'sell', logs)
            self._record_portfolio()

    def close(self, at: Literal['open', 'close'] = 'open'):
        if not self.portfolio.holdings:
            return

        symbols = list(self.portfolio.holdings.keys())
        prices = self._get_prices(symbols, at)

        logs = self.portfolio.close(prices)
        if logs:
            self._record_trade(at, 'close', logs)
            self._record_portfolio()

    def _record_trade(
            self,
            at: Literal['open', 'close'],
            side: Literal['buy', 'sell', 'close'],
            logs: dict
    ):
        symbols = logs.keys()
        records = pd.DataFrame({
            'date': [self.cur_date] * len(symbols),
            'symbol': symbols,
            'at': [at] * len(symbols),
            'side': side,
            'price': [logs[symbol]['price'] for symbol in symbols],
            'amount': [logs[symbol]['quantity'] for symbol in symbols]
        })
        self.trade_log = pd.concat([self.trade_log, records], ignore_index=True)

    def _record_portfolio(self, date: datetime = None):
        record = pd.DataFrame({
            'date': [self.cur_date if date is None else date],
            'position': [copy.deepcopy(self.portfolio)]
        })

        self.portfolio_log = pd.concat([self.portfolio_log, record], ignore_index=True)

    def analyse_performance(self):
        _df = self.portfolio_log.copy()
        _df = _df.drop_duplicates(subset='date', keep='last')
        _df = _df.set_index('date', drop=True)

        start = self.backtest_start + pd.Timedelta(days=self.offset)
        full_index = get_exchange_calender_index(start, self.backtest_end)
        perf = _df.reindex(full_index)

        perf[['position']] = perf[['position']].ffill()

        for idx in full_index:
            cur_portfolio = perf.loc[idx, 'position']
            nav = cur_portfolio.cash
            for symbol in cur_portfolio.holdings:
                price = self._get_price(symbol, 'close', idx)
                volume = cur_portfolio.holdings[symbol]['quantity']
                nav = nav + price * volume

            perf.loc[idx, 'nav'] = nav

        self.performance = perf