import copy
import logging
from datetime import datetime
import pandas as pd
from typing import Literal
from collections import defaultdict
from modern_backtrader.util import get_exchange_calender_index
from modern_backtrader.data_feeds import DataFeeds


class Portfolio:
    def __init__(self, initial_cash=100000):
        self.cash = initial_cash
        # holding: {symbol: {'quantity': int, 'avg_cost': float}}
        self.holdings = defaultdict(dict)

    @property
    def symbols(self):
        return list(self.holdings.keys())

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

            turnover = adjusted_price * target_quantity
            fees = turnover * commission
            total = turnover + fees

            prev_quantity = self.holdings.get(symbol, {}).get('quantity', 0)
            prev_avg_cost = self.holdings.get(symbol, {}).get('avg_cost', 0)

            cur_quantity = prev_quantity + target_quantity
            cur_avg_cost = (prev_avg_cost * prev_quantity + total) / cur_quantity

            self.cash = self.cash - total
            self.holdings[symbol]['avg_cost'] = cur_avg_cost
            self.holdings[symbol]['quantity'] = cur_quantity

            logs[symbol]['price'] = adjusted_price
            logs[symbol]['quantity'] = target_quantity

        return logs

    def sell(self, symbols: str | list[str], prices: dict[str, float], quantities: dict[str, int] = None,
             commission=0.0008, slippage=0.003):
        if isinstance(symbols, str):
            symbols = [symbols]

        holding_symbols = [symbol for symbol in symbols if symbol in self.holdings]
        missing_symbols = list(set(symbols) - set(holding_symbols))

        if missing_symbols:
            logging.warning(
                f"Warning: No existing positions found for the following symbols: {missing_symbols}."
            )

        if not holding_symbols:
            return None

        target_quantities = {}
        if quantities is None:
            for symbol in holding_symbols:
                target_quantities[symbol] = self.holdings[symbol]['quantity']
        else:
            for symbol in holding_symbols:
                target_quantities[symbol] = min(quantities[symbol], self.holdings[symbol]['quantity'])

        logs = defaultdict(dict)
        for symbol in holding_symbols:
            adjusted_price = prices[symbol] * (1 - slippage)
            gross_proceeds = adjusted_price * target_quantities[symbol]
            fees = gross_proceeds * commission

            self.cash = self.cash + gross_proceeds - fees
            self.holdings[symbol]['quantity'] = self.holdings[symbol]['quantity'] - target_quantities[symbol]

            if self.holdings[symbol]['quantity'] == 0:
                del self.holdings[symbol]

            logs[symbol]['price'] = adjusted_price
            logs[symbol]['quantity'] = target_quantities[symbol]

        return logs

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

        self.portfolio = Portfolio(initial_cash)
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
    def from_datafeeds(cls, feeds: DataFeeds, step=1, initial_cash=100000):
        data = feeds.data
        start = feeds.backtest_start
        end = feeds.backtest_end
        broker = cls(data, start, end, step=step, initial_cash=initial_cash)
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

    def buy(
            self,
            symbols: str | list[str],
            at: Literal['open', 'pre_close'] = 'open',
            weights: dict[str, float] = None
    ):
        if isinstance(symbols, str):
            symbols = [symbols]

        prices = {}
        for symbol in symbols:
            prices[symbol] = self._get_price(symbol, at)

        logs = self.portfolio.buy(symbols, prices, weights)
        if logs:
            self._record_trade(at, 'buy', logs)
            self._record_portfolio()

    def sell(
            self,
            symbols: str | list[str],
            at: Literal['open', 'pre_close'] = 'open',
            quantities: dict[str, int] = None
    ):
        if isinstance(symbols, str):
            symbols = [symbols]

        prices = {}
        for symbol in symbols:
            prices[symbol] = self._get_price(symbol, at)

        logs = self.portfolio.sell(symbols, prices, quantities)
        if logs is not None:
            self._record_trade(at, 'sell', logs)
            self._record_portfolio()

    def _record_trade(
            self,
            at: Literal['open', 'pre_close'],
            side: Literal['buy', 'sell'],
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