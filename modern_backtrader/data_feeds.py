"""Unified multi-symbol, multi-timeframe data feed.

``DataFeeds`` owns the backtest clock.  A :class:`Feed` is a single
``(symbol, timeframe)`` view derived from the base timeframe; higher timeframes
are resampled on demand.  Signal reads use :meth:`DataFeeds.bars` /
:meth:`Feed.bars` (completed bars only by default), while :meth:`history` gives
the full range for research and plotting.
"""

from __future__ import annotations

import logging
from types import MappingProxyType
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from modern_backtrader.data_sources import DataSourceError
from modern_backtrader.timeframes import (
    A_SHARE_SESSIONS,
    Timeframe,
    agg_map,
    filter_completed,
    filter_sessions,
    parse_sessions,
    period_labels,
    resample_frame,
)


log = logging.getLogger(__name__)


class NoBarError(KeyError):
    """Raised when an exact bar is required but is not available."""

    def __init__(self, symbol: str, date: pd.Timestamp | None, message: str | None = None):
        self.symbol = symbol
        self.date = date
        if message is None:
            message = f"No bar for {symbol!r} at {date}"
        super().__init__(message)


def _as_symbol_list(symbols: str | Iterable[str] | None) -> list[str] | None:
    if symbols is None:
        return None
    if isinstance(symbols, str):
        return [symbols]
    return [str(symbol) for symbol in symbols]


class Feed:
    """A read-only view of one symbol at one timeframe."""

    def __init__(self, feeds: "DataFeeds", symbol: str, timeframe: Timeframe):
        self.feeds = feeds
        self.symbol = symbol
        self.timeframe = timeframe
        self._cache: dict[str, pd.DataFrame] = {}

    # -- state -----------------------------------------------------------
    @property
    def now(self) -> pd.Timestamp:
        return self.feeds.now

    @property
    def last_date(self) -> pd.Timestamp | None:
        raw = self._raw
        available = raw.index[raw.index <= self.feeds.now]
        return available[-1] if len(available) else None

    @property
    def has_current_bar(self) -> bool:
        return self.feeds.now in self._raw.index

    @property
    def _raw(self) -> pd.DataFrame:
        return self.feeds.frames[self.symbol]

    # -- bars ------------------------------------------------------------
    def _full_frame(self) -> pd.DataFrame:
        base = self.feeds.base_timeframe
        if self.timeframe.name == base.name:
            return self._raw
        cached = self._cache.get(self.timeframe.name)
        if cached is None:
            agg = agg_map(self._raw.columns, self.feeds.agg)
            cached = resample_frame(
                self._raw, base, self.timeframe, self.feeds.sessions, agg
            )
            self._cache[self.timeframe.name] = cached
        return cached

    def _bars_frame(self, include_current: bool, now: pd.Timestamp) -> pd.DataFrame:
        if include_current:
            sliced = self._raw.loc[self._raw.index <= now]
            if self.timeframe.name == self.feeds.base_timeframe.name:
                return sliced
            agg = agg_map(self._raw.columns, self.feeds.agg)
            return resample_frame(
                sliced,
                self.feeds.base_timeframe,
                self.timeframe,
                self.feeds.sessions,
                agg,
            )
        return filter_completed(self._full_frame(), self.timeframe, now)

    def bars(self, n: int | None = None, include_current: bool = False) -> pd.DataFrame:
        """Return the last ``n`` completed bars at this feed's timeframe."""

        if n is not None:
            if not isinstance(n, (int, np.integer)) or n < 0:
                raise ValueError("n must be a non-negative integer or None")
        frame = self._bars_frame(include_current, self.feeds.now)
        if n is None:
            return frame
        if n == 0:
            return frame.iloc[:0]
        return frame.iloc[-int(n) :]

    def history(
        self,
        field: str | None = None,
        start: Any = None,
        end: Any = None,
    ) -> pd.DataFrame | pd.Series:
        """Return full bars in ``[start, end]`` without completion filtering."""

        frame = self._full_frame()
        start_ts = self.feeds._coerce_ts(start, self.feeds.backtest_start)
        end_ts = self.feeds._coerce_ts(end, self.feeds.backtest_end)
        if not self.timeframe.is_intraday:
            start_ts = start_ts.normalize()
            end_ts = end_ts.normalize()
        sliced = frame.loc[start_ts:end_ts]
        if field is None:
            return sliced
        if field not in sliced.columns:
            raise KeyError(f"{self.symbol!r} has no column {field!r}")
        return sliced[field]

    def price(
        self,
        at: str = "close",
        date: Any = None,
        missing: Literal["raise", "ffill", "session"] = "raise",
    ) -> float:
        return self.feeds.price(self.symbol, at=at, date=date, missing=missing)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Feed({self.symbol!r}, {self.timeframe.name!r})"


class DataFeeds:
    """A universe of symbols and the single clock that drives a backtest."""

    def __init__(
        self,
        data: pd.DataFrame | Mapping[str, pd.DataFrame],
        *,
        symbol: str | None = None,
        timeframe: str | Timeframe = "day",
        backtest_start: Any = None,
        backtest_end: Any = None,
        step: int = 1,
        align: Literal["union", "intersection"] = "union",
        sessions: Sequence[tuple[str, str]] | None = A_SHARE_SESSIONS,
        agg: Mapping[str, str] | None = None,
    ) -> None:
        if align not in ("union", "intersection"):
            raise ValueError("align must be 'union' or 'intersection'")
        if not isinstance(step, (int, np.integer)) or step < 1:
            raise ValueError("step must be a positive integer")

        self.base_timeframe = Timeframe.parse(timeframe)
        self.sessions = parse_sessions(sessions)
        self.align = align
        self.step = int(step)
        self.agg = dict(agg or {})
        self._tz = None

        raw_frames = self._normalise_input(data, symbol)
        self._frames: dict[str, pd.DataFrame] = {}
        for name, frame in raw_frames.items():
            self._frames[name] = self._prepare_frame(frame, name)

        indexes = [frame.index for frame in self._frames.values()]
        clock = indexes[0]
        for index in indexes[1:]:
            clock = clock.union(index) if align == "union" else clock.intersection(index)
        clock = pd.DatetimeIndex(clock).sort_values()
        if len(clock) == 0:
            raise ValueError("The frames have no timestamps in common (align='intersection')")
        self._clock = clock

        self._data_start = clock[0]
        self._data_end = clock[-1]
        start = self._coerce_ts(backtest_start, self._data_start)
        end = self._coerce_ts(backtest_end, self._data_end)
        start = min(max(start, self._data_start), self._data_end)
        end = min(max(end, self._data_start), self._data_end)
        if start > end:
            raise ValueError(f"backtest_start {start} is after backtest_end {end}")
        self._backtest_start = start
        self._backtest_end = end

        self._start_idx = int(clock.searchsorted(start))
        self._end_idx = int(clock.searchsorted(end, side="right")) - 1
        self._has_window = self._start_idx <= self._end_idx
        self._views: dict[tuple[str, str], Feed] = {}
        self._cursor = self._start_idx - 1
        self._started = False

    # -- construction helpers -------------------------------------------
    def _normalise_input(
        self,
        data: pd.DataFrame | Mapping[str, pd.DataFrame],
        symbol: str | None,
    ) -> dict[str, pd.DataFrame]:
        if isinstance(data, Mapping):
            if symbol is not None:
                raise ValueError("symbol must not be passed together with a mapping")
            frames = {str(key): value for key, value in data.items()}
            if not frames:
                raise ValueError("data mapping must not be empty")
            return frames

        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a DataFrame or a mapping of symbols to DataFrames")
        if data.empty:
            raise ValueError("data must not be empty")

        if symbol is None:
            for column in ("ts_code", "symbol"):
                if column not in data.columns:
                    continue
                values = data[column].dropna().unique()
                if len(values) == 1:
                    symbol = str(values[0])
                    break
                if len(values) > 1:
                    raise ValueError(
                        f"Column {column!r} contains multiple symbols; pass explicit "
                        "`symbol=` or use DataFeeds.from_long()."
                    )
        if symbol is None:
            raise ValueError(
                "A symbol is required for a single DataFrame. Pass `symbol=` or use "
                "DataFeeds.from_long()."
            )
        return {str(symbol): data}

    def _prepare_frame(self, frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"data for {symbol!r} must be a DataFrame")
        if frame.empty:
            raise ValueError(f"data for {symbol!r} is empty")
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise TypeError(f"data for {symbol!r} must have a DatetimeIndex")
        if not frame.columns.is_unique:
            raise ValueError(f"data for {symbol!r} has duplicate columns")
        if frame.index.has_duplicates:
            raise ValueError(f"data for {symbol!r} has duplicate timestamps")
        if not frame.index.is_monotonic_increasing:
            frame = frame.sort_index()
        tz = frame.index.tz
        if self._tz is None:
            self._tz = tz
        elif tz != self._tz:
            raise ValueError(
                f"data for {symbol!r} has timezone {tz!r}, expected {self._tz!r}"
            )
        if self.base_timeframe.is_intraday and self.sessions is not None:
            filtered = filter_sessions(frame, self.sessions)
            dropped = len(frame) - len(filtered)
            if dropped:
                log.warning(
                    "Dropped %s out-of-session bars for %s (sessions=%s)",
                    dropped,
                    symbol,
                    [(s.start.strftime("%H:%M"), s.end.strftime("%H:%M")) for s in self.sessions],
                )
            if filtered.empty:
                raise ValueError(f"data for {symbol!r} has no bars inside the sessions")
            frame = filtered
        return frame

    @classmethod
    def from_long(
        cls,
        df: pd.DataFrame,
        *,
        symbol_col: str = "ts_code",
        **kwargs: Any,
    ) -> "DataFeeds":
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a DataFrame")
        if symbol_col not in df.columns:
            raise ValueError(f"Column {symbol_col!r} not found in the long frame")
        frames = {
            str(symbol): part.drop(columns=[symbol_col])
            for symbol, part in df.groupby(symbol_col, sort=False)
        }
        return cls(frames, **kwargs)

    @classmethod
    def from_source(
        cls,
        source: Any,
        symbols: str | Iterable[str],
        *,
        timeframe: str | Timeframe = "1min",
        start: Any = None,
        end: Any = None,
        backtest_start: Any = None,
        backtest_end: Any = None,
        skip_missing: bool = False,
        **kwargs: Any,
    ) -> "DataFeeds":
        if start is None or end is None:
            raise ValueError("from_source() requires explicit start and end")
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        if end_ts < start_ts:
            raise ValueError(f"end {end_ts} is before start {start_ts}")
        tf = Timeframe.parse(timeframe)
        names = [symbols] if isinstance(symbols, str) else [str(item) for item in symbols]
        if not names:
            raise ValueError("symbols must not be empty")

        frames: dict[str, pd.DataFrame] = {}
        for name in names:
            frame = source.fetch(name, tf, start_ts, end_ts)
            if frame is None or len(frame) == 0:
                message = f"No data returned for {name!r} between {start_ts} and {end_ts}"
                if skip_missing:
                    log.warning(message)
                    continue
                raise DataSourceError(message)
            frames[name] = frame
        if not frames:
            raise DataSourceError("No data returned for any requested symbol")

        return cls(
            frames,
            timeframe=tf,
            backtest_start=backtest_start,
            backtest_end=backtest_end,
            **kwargs,
        )

    # -- clock -----------------------------------------------------------
    @property
    def frames(self) -> Mapping[str, pd.DataFrame]:
        return MappingProxyType(self._frames)

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(self._frames.keys())

    @property
    def clock(self) -> pd.DatetimeIndex:
        return self._clock

    @property
    def data_start(self) -> pd.Timestamp:
        return self._data_start

    @property
    def data_end(self) -> pd.Timestamp:
        return self._data_end

    @property
    def backtest_start(self) -> pd.Timestamp:
        return self._backtest_start

    @property
    def backtest_end(self) -> pd.Timestamp:
        return self._backtest_end

    @property
    def trading_dates(self) -> pd.DatetimeIndex:
        window = self._clock[
            (self._clock >= self._backtest_start) & (self._clock <= self._backtest_end)
        ]
        dates = pd.DatetimeIndex(window.normalize().unique()).sort_values()
        dates.name = "date"
        return dates

    @property
    def now(self) -> pd.Timestamp:
        if not self._has_window:
            raise RuntimeError("The backtest window contains no bars")
        if not self._started or self._cursor < 0 or self._cursor >= len(self._clock):
            raise RuntimeError("No current bar; call feeds.next() first")
        return self._clock[self._cursor]

    def next(self, step: int | None = None) -> bool:
        step_size = self.step if step is None else int(step)
        if step_size < 1:
            raise ValueError("step must be a positive integer")
        if not self._has_window:
            return False
        if not self._started:
            self._started = True
            self._cursor = self._start_idx
            return True
        if self._cursor >= self._end_idx:
            return False
        self._cursor = min(self._cursor + step_size, self._end_idx)
        return True

    def reset(self) -> None:
        self._cursor = self._start_idx - 1
        self._started = False

    # -- access ----------------------------------------------------------
    def feed(self, symbol: str, timeframe: str | Timeframe | None = None) -> Feed:
        name = str(symbol)
        if name not in self._frames:
            raise KeyError(f"Unknown symbol {name!r}; known symbols: {list(self._frames)}")
        tf = self.base_timeframe if timeframe is None else Timeframe.parse(timeframe)
        self._validate_timeframe(tf)
        key = (name, tf.name)
        if key not in self._views:
            self._views[key] = Feed(self, name, tf)
        return self._views[key]

    def __getitem__(self, key: str | tuple[str, str]) -> Feed:
        if isinstance(key, tuple):
            if len(key) != 2:
                raise TypeError("feed keys must be a symbol or a (symbol, timeframe) pair")
            return self.feed(key[0], key[1])
        return self.feed(key)

    def _resolve_timeframe(self, timeframe: str | Timeframe | None) -> Timeframe:
        tf = self.base_timeframe if timeframe is None else Timeframe.parse(timeframe)
        self._validate_timeframe(tf)
        return tf

    def _validate_timeframe(self, tf: Timeframe) -> None:
        if not tf.fit_from(self.base_timeframe):
            raise ValueError(
                f"Timeframe {tf.name!r} cannot be derived from base {self.base_timeframe.name!r}"
            )
        if tf.is_intraday and self.sessions is not None:
            longest = max(session.length_minutes for session in self.sessions)
            if tf.minutes > longest:
                raise ValueError(
                    f"Timeframe {tf.name!r} is longer than the longest session ({longest}min)"
                )

    def _coerce_ts(self, value: Any, default: pd.Timestamp) -> pd.Timestamp:
        if value is None:
            return default
        timestamp = pd.Timestamp(pd.to_datetime(value))
        tz = self._tz
        if tz is not None:
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize(tz)
            else:
                timestamp = timestamp.tz_convert(tz)
        elif timestamp.tzinfo is not None:
            raise ValueError(
                "Timestamp is timezone-aware but the data is naive. Pass naive "
                "timestamps or convert them to the data timezone explicitly."
            )
        return timestamp

    def _selected_symbols(self, symbols: str | Iterable[str] | None) -> list[str]:
        names = _as_symbol_list(symbols)
        if names is None:
            return list(self._frames)
        for name in names:
            if name not in self._frames:
                raise KeyError(f"Unknown symbol {name!r}; known symbols: {list(self._frames)}")
        return names

    def _target_labels(
        self,
        timeframe: Timeframe,
        now: pd.Timestamp,
        include_current: bool,
    ) -> pd.DatetimeIndex:
        labels = period_labels(self._clock[self._clock <= now], timeframe, self.sessions)
        if not include_current:
            cut = now if timeframe.is_intraday else now.normalize()
            labels = labels[labels < cut]
        return labels

    # -- reads -----------------------------------------------------------
    def bars(
        self,
        n: int | None = None,
        timeframe: str | Timeframe | None = None,
        *,
        field: str | None = None,
        symbols: str | Iterable[str] | None = None,
        include_current: bool = False,
    ) -> pd.DataFrame:
        tf = self._resolve_timeframe(timeframe)
        names = self._selected_symbols(symbols)
        if n is not None and (not isinstance(n, (int, np.integer)) or n < 0):
            raise ValueError("n must be a non-negative integer or None")
        now = self.now
        labels = self._target_labels(tf, now, include_current)
        if n is not None:
            labels = labels[-int(n) :] if n else labels[:0]

        frames = {name: self.feed(name, tf.name)._bars_frame(include_current, now) for name in names}
        return self._combine(frames, labels, field, tf)

    def history(
        self,
        field: str | None = None,
        timeframe: str | Timeframe | None = None,
        *,
        start: Any = None,
        end: Any = None,
        symbols: str | Iterable[str] | None = None,
    ) -> pd.DataFrame:
        tf = self._resolve_timeframe(timeframe)
        names = self._selected_symbols(symbols)
        start_ts = self._coerce_ts(start, self.backtest_start)
        end_ts = self._coerce_ts(end, self.backtest_end)
        if start_ts > end_ts:
            raise ValueError(f"start {start_ts} is after end {end_ts}")

        frames: dict[str, pd.DataFrame] = {}
        for name in names:
            frames[name] = self.feed(name, tf.name).history(None, start_ts, end_ts)
        labels = self._union_index(frames)
        return self._combine(frames, labels, field, tf)

    @staticmethod
    def _union_index(frames: Mapping[str, pd.DataFrame]) -> pd.DatetimeIndex:
        labels: pd.DatetimeIndex | None = None
        for frame in frames.values():
            labels = frame.index if labels is None else labels.union(frame.index)
        if labels is None:
            return pd.DatetimeIndex([])
        labels = pd.DatetimeIndex(labels).sort_values()
        labels.name = "date"
        return labels

    def _combine(
        self,
        frames: Mapping[str, pd.DataFrame],
        labels: pd.DatetimeIndex,
        field: str | None,
        timeframe: Timeframe,
    ) -> pd.DataFrame:
        index_name = "datetime" if timeframe.is_intraday else "date"
        if field is not None:
            columns: dict[str, pd.Series] = {}
            for name, frame in frames.items():
                if field in frame.columns:
                    columns[name] = frame[field].reindex(labels)
                else:
                    columns[name] = pd.Series(np.nan, index=labels, dtype=float)
            result = pd.DataFrame(columns, index=labels)
            result.index.name = index_name
            return result

        fields: list[str] = []
        for frame in frames.values():
            for column in frame.columns:
                if column not in fields:
                    fields.append(column)
        blocks: dict[str, pd.DataFrame] = {}
        for column in fields:
            series: dict[str, pd.Series] = {}
            for name, frame in frames.items():
                if column in frame.columns:
                    series[name] = frame[column].reindex(labels)
                else:
                    series[name] = pd.Series(np.nan, index=labels, dtype=float)
            blocks[column] = pd.DataFrame(series, index=labels)
        if not blocks:
            result = pd.DataFrame(index=labels)
            result.columns = pd.MultiIndex.from_arrays([[], []], names=["field", "symbol"])
        else:
            result = pd.concat(blocks, axis=1)
            result.columns.names = ["field", "symbol"]
        result.index.name = index_name
        return result

    # -- prices ----------------------------------------------------------
    def price(
        self,
        symbol: str,
        at: str = "close",
        date: Any = None,
        missing: Literal["raise", "ffill", "session"] = "raise",
    ) -> float:
        frame = self.frames[str(symbol)]
        if at not in frame.columns:
            raise KeyError(f"{symbol!r} has no price column {at!r}")
        timestamp = self.now if date is None else self._coerce_ts(date, self._data_start)
        if missing not in ("raise", "ffill", "session"):
            raise ValueError("missing must be 'raise', 'ffill' or 'session'")

        if missing == "raise":
            if timestamp not in frame.index:
                raise NoBarError(str(symbol), timestamp)
            value = frame.at[timestamp, at]
            if pd.isna(value):
                raise NoBarError(str(symbol), timestamp)
            return float(value)

        if missing == "ffill":
            available = frame.loc[frame.index <= timestamp, at].dropna()
            return float(available.iloc[-1]) if len(available) else float("nan")

        session_dates = frame.index.normalize()
        mask = session_dates <= timestamp.normalize()
        available = frame.loc[mask, at].dropna()
        return float(available.iloc[-1]) if len(available) else float("nan")

    def has_bar(self, symbol: str, date: Any = None) -> bool:
        frame = self.frames[str(symbol)]
        timestamp = self.now if date is None else self._coerce_ts(date, self._data_start)
        return timestamp in frame.index

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"DataFeeds(symbols={self.symbols!r}, base={self.base_timeframe.name!r}, "
            f"window={self.backtest_start}..{self.backtest_end})"
        )
