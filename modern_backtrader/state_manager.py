from pathlib import Path
from datetime import datetime
import pandas as pd
from modern_backtrader.data_feeds import DataFeeds


class StateManager:
    def __init__(
            self,
            data_start: str | datetime,
            data_end: str | datetime,
            backtest_start: str | datetime,
            backtest_end:str | datetime,
            cursor_pos: int = 0,
    ):
        start = pd.to_datetime(data_start)
        end = pd.to_datetime(data_end)

        self.data_start = start
        self.data_end = end

        self._state = None
        self.generate_state()

        self.cursor = cursor_pos
        self.backtest_start = backtest_start
        self.backtest_end = backtest_end

    def generate_state(self, index=None):
        if index is None:
            dates = pd.date_range(self.data_start, self.data_end)
            self._state = pd.DataFrame(index=dates)
        else:
            self._state = pd.DataFrame(index=index)

    def reset(self):
        if self._state is not None:
            self._state = pd.DataFrame(index=self._state.index)

    @classmethod
    def from_df(cls, df: pd.DataFrame):
        data_start = df.index.min()
        data_end = df.index.max()
        manager = cls(data_start, data_end)
        manager.generate_state(df.index)
        return manager

    @classmethod
    def from_datafeeds(cls, datafeeds):
        data_start = datafeeds.data_start
        data_end = datafeeds.data_end
        cursor = datafeeds.cursor
        start = datafeeds.backtest_start
        end = datafeeds.backtest_end
        manager = cls(data_start, data_end, start, end, cursor)
        manager.generate_state(datafeeds.data_index)
        datafeeds.register(manager)
        return manager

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

    def on_next(self, feeds: DataFeeds):
        self.cursor = feeds.cursor

    @property
    def cur_date(self):
        return self._state.index[self.cursor]

    def __setitem__(self, column, value):
        self._state.loc[self.cur_date, column] = value

    def __getitem__(self, column):
        return self._state.loc[self.cur_date, column]

    def get_last_n_day(self, n, column, include_current=False):
        offset = 0 if include_current else 1
        start_idx = max(0, self.cursor - n + 1 - offset)
        end_idx = self.cursor - offset

        start_date = max(self._state.index[start_idx], self.backtest_start)
        end_date = self._state.index[end_idx]

        return self._state.loc[start_date:end_date, column]

    def get(self, column, start_date=None, end_date=None):
        start_date = self.backtest_start if start_date is None else start_date
        end_date = self.backtest_end if end_date is None else end_date
        return self._state.loc[start_date:end_date, column]

    def load_from_csv(self, column: str | list, path):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"{path} not found")

        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index)

        if isinstance(column, str):
            columns = [column]
        else:
            columns = column

        if self._state is None:
            self._state = pd.DataFrame(index=df.index)

        for col in columns:
            self._state[col] = df[col]