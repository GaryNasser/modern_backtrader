"""Per-symbol / per-timeframe strategy state.

State frames share the feed clock.  Values are written at ``feeds.now`` and
reads forward-fill the latest write, which makes sparse (for example daily)
updates usable inside a minute loop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from modern_backtrader.data_feeds import DataFeeds


class StateView:
    def __init__(
        self,
        manager: "StateManager",
        key: tuple[str | None, str | None],
        symbol: str | None,
        timeframe: str | None,
    ) -> None:
        self.manager = manager
        self.key = key
        self.symbol = symbol
        self.timeframe = timeframe
        self._frame = pd.DataFrame(index=manager.feeds.clock)

    @property
    def now(self) -> pd.Timestamp:
        return self.manager.feeds.now

    def __setitem__(self, column: str, value: Any) -> None:
        self._frame.loc[self.now, column] = value

    def __getitem__(self, column: str) -> Any:
        if column not in self._frame.columns:
            raise KeyError(column)
        series = self._frame[column].loc[: self.now].dropna()
        return series.iloc[-1] if len(series) else np.nan

    def last(
        self,
        n: int,
        column: str,
        include_current: bool = False,
    ) -> pd.Series:
        if not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError("n must be a non-negative integer")
        if column not in self._frame.columns:
            raise KeyError(column)
        series = self._frame[column].loc[: self.now]
        if not include_current:
            series = series.iloc[:-1]
        series = series.ffill()
        if n == 0:
            return series.iloc[:0]
        return series.iloc[-int(n) :]

    def history(
        self,
        column: str,
        start: Any = None,
        end: Any = None,
    ) -> pd.Series:
        if column not in self._frame.columns:
            raise KeyError(column)
        feeds = self.manager.feeds
        start_ts = feeds._coerce_ts(start, feeds.backtest_start)
        end_ts = feeds._coerce_ts(end, feeds.backtest_end)
        return self._frame[column].loc[start_ts:end_ts]

    def reset(self) -> None:
        self._frame = pd.DataFrame(index=self.manager.feeds.clock)

    def load_from_csv(self, column: str | list[str], path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
        columns = [column] if isinstance(column, str) else list(column)
        frame = pd.read_csv(path, index_col=0)
        frame.index = pd.to_datetime(frame.index)
        for name in columns:
            self._frame[name] = frame[name]

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"StateView(symbol={self.symbol!r}, timeframe={self.timeframe!r})"


class StateManager:
    """Scoped state storage keyed by ``(symbol, timeframe)``."""

    def __init__(self, feeds: DataFeeds) -> None:
        if not isinstance(feeds, DataFeeds):
            raise TypeError("StateManager requires a DataFeeds instance")
        self.feeds = feeds
        self._views: dict[tuple[str | None, str | None], StateView] = {}
        self._global = self.view()

    def view(
        self,
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> StateView:
        if symbol is not None:
            name = str(symbol)
            feed = self.feeds.feed(name, timeframe)
            key = (name, feed.timeframe.name)
            return self._get_view(key, name, feed.timeframe.name)

        if timeframe is not None:
            tf = self.feeds._resolve_timeframe(timeframe)
            key = (None, tf.name)
            return self._get_view(key, None, tf.name)
        return self._get_view((None, None), None, None)

    def _get_view(
        self,
        key: tuple[str | None, str | None],
        symbol: str | None,
        timeframe: str | None,
    ) -> StateView:
        if key not in self._views:
            self._views[key] = StateView(self, key, symbol, timeframe)
        return self._views[key]

    # -- global namespace convenience ------------------------------------
    def __setitem__(self, column: str, value: Any) -> None:
        self._global[column] = value

    def __getitem__(self, column: str) -> Any:
        return self._global[column]

    def last(self, n: int, column: str, include_current: bool = False) -> pd.Series:
        return self._global.last(n, column, include_current=include_current)

    def history(self, column: str, start: Any = None, end: Any = None) -> pd.Series:
        return self._global.history(column, start=start, end=end)

    def reset(self) -> None:
        for view in self._views.values():
            view.reset()

    def load_from_csv(self, column: str | list[str], path: str | Path) -> None:
        self._global.load_from_csv(column, path)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"StateManager(views={list(self._views)})"
