import logging
from typing import Literal, Callable, List
from datetime import datetime
import pandas as pd

logging.basicConfig(level=logging.DEBUG)

class DataFeeds:
    def __init__(
            self,
            data: pd.DataFrame,
            step: int = 1,
            backtest_start: str | datetime = None,
            backtest_end: str | datetime = None,
            use_iterator = True,
    ):
        self.data = data
        self.step = step

        self.data_start = data.index.min()
        self.data_end = data.index.max()

        self.backtest_start = backtest_start
        self.backtest_end = backtest_end


        logging.debug(f"Cursor position: {self.cursor}")

        offset = step if use_iterator else 0
        self.start_idx = self.data.index.searchsorted(self.backtest_start) - offset
        self.end_idx = self.data.index.searchsorted(self.backtest_end, side='right') - step

        self.cursor = self.start_idx

        self._observers: List[Callable] = []

    def _notify(self):
        for observer in self._observers:
            observer.on_next(self)

    def next(self, step: int = None):
        pos = self.cursor
        if pos < self.end_idx:
            step = self.step if step is None else step
            self.cursor = pos + step
            self._notify()
            logging.debug(f"Cursor moved to {self.cursor} (date: {self.data.index[self.cursor]})")
            return True
        else:
            self.reset_cursor()
            logging.debug(f"Cursor reached end of backtest period. Cursor has been reset to {self.cursor}")
            return False

    @property
    def cur_date(self):
        return self.data.index[self.cursor]

    @property
    def data_index(self):
        return self.data.index

    @property
    def backtest_start(self):
        return self._backtest_start

    @backtest_start.setter
    def backtest_start(self, start):
        start = self.data_start if start is None else pd.to_datetime(start)
        if start < self.data_start:
            self._backtest_start = self.data_start
            self.start_idx = 0
        else:
            self._backtest_start = start
            self.start_idx = self.data.index.searchsorted(start)

        self.reset_cursor()

    @property
    def backtest_end(self):
        return self._backtest_end

    @backtest_end.setter
    def backtest_end(self, end):
        end = self.data_end if end is None else pd.to_datetime(end)
        if end > self.data_end:
            self._backtest_end = self.data_end
            self.end_idx = len(self.data)
        else:
            self._backtest_end = end
            self.end_idx = self.data.index.searchsorted(end)

    def register(self, observer: Callable):
        self._observers.append(observer)

    def unregister(self, observer: Callable):
        if observer in self._observers:
            self._observers.remove(observer)

    def reset_cursor(self):
        self.cursor = self.start_idx

    def get(self, column, start_date=None, end_date=None):
        start_date = self.backtest_start if start_date is None else start_date
        end_date = self.backtest_end if end_date is None else end_date
        return self.data.loc[start_date:end_date, column]

    def get_last(
            self,
            n,
            freq: Literal["day", "week", "month", "year"],
            include_current = False,
    ):
        current_time = self.cur_date
        offset = 0 if include_current else 1
        _df = None

        if freq == "day":
            start_idx = self.cursor - n + 1 - offset
            end_idx = self.cursor - offset
            if start_idx >= 0:
                _df = self.data[start_idx:end_idx + 1]
        elif freq == 'week':
            current_monday = current_time - pd.Timedelta(days=current_time.weekday())
            last_monday = current_monday - pd.DateOffset(weeks=1)
            target_monday = last_monday - pd.DateOffset(weeks=n - 1)
            end_time = last_monday + pd.Timedelta(days=6)
            _df = self.data.loc[target_monday:end_time]
        elif freq == 'month':
            current_month_start = current_time.replace(day=1)
            last_month_start = current_month_start - pd.DateOffset(months=1)
            target_month_start = last_month_start - pd.DateOffset(months=n - 1)
            end_time = current_month_start - pd.Timedelta(days=1)
            _df = self.data.loc[target_month_start:end_time]
        elif freq == 'year':
            current_year_start = current_time.replace(month=1, day=1)
            last_year_start = current_year_start - pd.DateOffset(years=1)
            target_year_start = last_year_start - pd.DateOffset(years=n - 1)
            end_time = current_year_start - pd.Timedelta(days=1)
            _df = self.data.loc[target_year_start:end_time]

        return _df