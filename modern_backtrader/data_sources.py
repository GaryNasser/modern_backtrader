"""Optional data-source adapters.

The core package never imports a vendor SDK.  A data source is any object with
``fetch(symbol, timeframe, start, end) -> DataFrame``.  The bundled
:class:`TushareSource` supports historical minute bars for stocks, ETFs, indices
and futures through ``tushare.pro_bar``; :class:`CachedSource` adds a small
on-disk cache around any source.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import pickle
import re
import time
from typing import Any, Callable, Protocol, runtime_checkable

import pandas as pd

from modern_backtrader.timeframes import Timeframe


log = logging.getLogger(__name__)

_STANDARD_COLUMNS = ("open", "high", "low", "close", "volume", "amount")
_TUSHARE_FREQS = {"1min", "5min", "15min", "30min", "60min"}


class DataSourceError(RuntimeError):
    """Raised when a data source cannot provide the requested bars."""


@runtime_checkable
class DataSource(Protocol):
    name: str

    def fetch(
        self,
        symbol: str,
        timeframe: "Timeframe | str",
        start: pd.Timestamp | None,
        end: pd.Timestamp | None,
    ) -> pd.DataFrame: ...


def normalize_minute_frame(
    df: pd.DataFrame | None,
    *,
    symbol: str | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Normalise a vendor minute frame to the framework contract.

    The returned frame has a DatetimeIndex of *bar end* timestamps and lower-case
    columns.  ``vol`` is renamed to ``volume`` and a redundant ``ts_code`` column
    is dropped.
    """

    if df is None or len(df) == 0:
        empty = pd.DataFrame(columns=list(_STANDARD_COLUMNS))
        empty.index = pd.DatetimeIndex([], name="datetime")
        return empty

    frame = df.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "trade_time" in frame.columns:
        frame["trade_time"] = pd.to_datetime(frame["trade_time"])
        frame = frame.set_index("trade_time")
    elif "time" in frame.columns:
        frame["time"] = pd.to_datetime(frame["time"])
        frame = frame.set_index("time")
    else:
        frame.index = pd.to_datetime(frame.index)
    if "vol" in frame.columns:
        if "volume" in frame.columns:
            frame = frame.drop(columns=["vol"])
        else:
            frame = frame.rename(columns={"vol": "volume"})
    frame = frame.drop(columns=[column for column in ("ts_code", "symbol") if column in frame.columns])

    for column in _STANDARD_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.index.name = "datetime"

    if start is not None:
        frame = frame.loc[frame.index >= pd.Timestamp(start)]
    if end is not None:
        frame = frame.loc[frame.index <= pd.Timestamp(end)]

    ordered = [column for column in _STANDARD_COLUMNS if column in frame.columns]
    ordered.extend(column for column in frame.columns if column not in ordered)
    return frame.loc[:, ordered]


def _tushare_timestamp(value: pd.Timestamp) -> pd.Timestamp:
    """Tushare expects Beijing wall-clock timestamps; accept aware inputs."""

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("Asia/Shanghai").tz_localize(None)
    return timestamp


def _format_ts(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


class TushareSource:
    """Historical minute bars via ``tushare.pro_bar``.

    Tushare limits a single request to 8000 rows, so the requested range is
    fetched in chunks and recursively split when a response hits the cap.  A
    custom ``bar_reader`` can be injected for tests or for another endpoint with
    the same keyword interface.
    """

    def __init__(
        self,
        *,
        token: str | None = None,
        pro: Any = None,
        asset: str = "E",
        chunk_days: int = 30,
        max_bars: int = 8000,
        min_interval: float = 0.25,
        retries: int = 3,
        backoff: float = 1.0,
        bar_reader: Callable[..., pd.DataFrame] | None = None,
    ) -> None:
        if chunk_days < 1:
            raise ValueError("chunk_days must be >= 1")
        if max_bars < 1:
            raise ValueError("max_bars must be >= 1")
        if retries < 1:
            raise ValueError("retries must be >= 1")
        self.token = token
        self._pro = pro
        self.asset = asset
        self.chunk_days = chunk_days
        self.max_bars = max_bars
        self.min_interval = max(0.0, float(min_interval))
        self.retries = retries
        self.backoff = max(0.0, float(backoff))
        self._bar_reader = bar_reader
        self._last_request = 0.0
        self.name = f"tushare:{asset}"

    # -- vendor plumbing -------------------------------------------------
    def _reader(self) -> Callable[..., pd.DataFrame]:
        if self._bar_reader is not None:
            return self._bar_reader
        try:
            import tushare as ts  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise DataSourceError(
                "tushare is required for TushareSource; install it with "
                "`pip install modern_backtrader[tushare]`."
            ) from exc
        if self._pro is None:
            self._pro = ts.pro_api(self.token) if self.token else ts.pro_api()
        return ts.pro_bar

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_request
        remaining = self.min_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_request = time.monotonic()

    def _request(
        self,
        symbol: str,
        freq: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DataFrame:
        reader = self._reader()
        kwargs = {
            "ts_code": symbol,
            "asset": self.asset,
            "freq": freq,
            "start_date": _format_ts(start),
            "end_date": _format_ts(end),
        }
        if self._pro is not None:
            kwargs["api"] = self._pro
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            self._throttle()
            try:
                data = reader(**kwargs)
                if data is None:
                    return normalize_minute_frame(None, symbol=symbol)
                return normalize_minute_frame(data, symbol=symbol, start=start, end=end)
            except Exception as exc:  # noqa: BLE001 - vendor errors are opaque
                last_error = exc
                log.warning(
                    "tushare request failed (%s/%s, attempt %s/%s): %s",
                    symbol,
                    freq,
                    attempt,
                    self.retries,
                    exc,
                )
                if attempt < self.retries:
                    time.sleep(self.backoff * (2 ** (attempt - 1)))
        raise DataSourceError(
            f"TushareSource failed for {symbol} {freq} {start}..{end}: {last_error}"
        ) from last_error

    def _fetch_range(
        self,
        symbol: str,
        freq: str,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DataFrame:
        frame = self._request(symbol, freq, start, end)
        if len(frame) < self.max_bars:
            return frame
        if end - start <= pd.Timedelta(days=1):
            raise DataSourceError(
                f"TushareSource returned {len(frame)} rows for {symbol} within a single "
                "day; cannot page any further."
            )
        midpoint = start + (end - start) / 2
        left = self._fetch_range(symbol, freq, start, midpoint)
        right = self._fetch_range(
            symbol, freq, midpoint + pd.Timedelta(seconds=1), end
        )
        return _concat_frames([left, right], start=start, end=end)

    # -- public API ------------------------------------------------------
    def fetch(
        self,
        symbol: str,
        timeframe: "Timeframe | str",
        start: pd.Timestamp | None,
        end: pd.Timestamp | None,
    ) -> pd.DataFrame:
        tf = Timeframe.parse(timeframe)
        if tf.name not in _TUSHARE_FREQS:
            raise DataSourceError(
                f"TushareSource only supports intraday minute timeframes "
                f"{sorted(_TUSHARE_FREQS)}, got {tf.name}"
            )
        if start is None or end is None:
            raise ValueError("TushareSource.fetch requires explicit start and end")
        start_ts = _tushare_timestamp(start)
        end_ts = _tushare_timestamp(end)
        if end_ts < start_ts:
            raise ValueError(f"end {end_ts} is before start {start_ts}")

        frames: list[pd.DataFrame] = []
        cursor = start_ts
        while cursor <= end_ts:
            chunk_end = min(
                cursor + pd.Timedelta(days=self.chunk_days) - pd.Timedelta(seconds=1),
                end_ts,
            )
            log.debug(
                "fetching %s %s %s..%s", symbol, tf.name, cursor, chunk_end
            )
            frames.append(self._fetch_range(symbol, tf.name, cursor, chunk_end))
            cursor = chunk_end + pd.Timedelta(seconds=1)

        return _concat_frames(frames, start=start_ts, end=end_ts)


def _concat_frames(
    frames: list[pd.DataFrame],
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    frames = [frame for frame in frames if frame is not None and len(frame) > 0]
    if not frames:
        empty = normalize_minute_frame(None)
        return empty

    merged = pd.concat(frames, axis=0)
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    merged.index.name = "datetime"
    if start is not None:
        merged = merged.loc[merged.index >= pd.Timestamp(start)]
    if end is not None:
        merged = merged.loc[merged.index <= pd.Timestamp(end)]
    return merged


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _sanitize(value: str) -> str:
    cleaned = _SAFE_RE.sub("_", str(value)).strip("._-")
    return cleaned or "value"


class CachedSource:
    """Cache another source's frames on disk as pickle files.

    The cache key is ``(source.name, symbol, timeframe, start, end)``.  Writes
    are atomic; corrupt cache entries are deleted and refetched.  Only cache data
    from trusted local sources (pickle is not safe for untrusted files).
    """

    def __init__(
        self,
        source: DataSource,
        cache_dir: str | os.PathLike[str],
        *,
        prefix: str | None = None,
    ) -> None:
        self.source = source
        self.cache_dir = Path(cache_dir)
        self.prefix = prefix or getattr(source, "name", type(source).__name__)
        self.name = f"cached:{self.prefix}"

    def _path(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: pd.Timestamp | None,
        end: pd.Timestamp | None,
    ) -> Path:
        start_key = pd.Timestamp(start).strftime("%Y%m%dT%H%M%S") if start is not None else "none"
        end_key = pd.Timestamp(end).strftime("%Y%m%dT%H%M%S") if end is not None else "none"
        directory = (
            self.cache_dir
            / _sanitize(self.prefix)
            / _sanitize(symbol)
            / _sanitize(timeframe.name)
        )
        return directory / f"{start_key}_{end_key}.pkl"

    def fetch(
        self,
        symbol: str,
        timeframe: "Timeframe | str",
        start: pd.Timestamp | None,
        end: pd.Timestamp | None,
    ) -> pd.DataFrame:
        tf = Timeframe.parse(timeframe)
        start_ts = pd.Timestamp(start) if start is not None else None
        end_ts = pd.Timestamp(end) if end is not None else None
        path = self._path(symbol, tf, start_ts, end_ts)

        if path.exists():
            try:
                with path.open("rb") as handle:
                    cached = pickle.load(handle)
                if isinstance(cached, pd.DataFrame):
                    return cached
                log.warning("Ignoring non-DataFrame cache entry %s", path)
                path.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001 - corrupt cache
                log.warning("Ignoring unreadable cache entry %s: %s", path, exc)
                path.unlink(missing_ok=True)

        frame = self.source.fetch(symbol, tf, start_ts, end_ts)
        temporary: Path | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + f".tmp{os.getpid()}")
            with temporary.open("wb") as handle:
                pickle.dump(frame, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, path)
        except Exception as exc:  # noqa: BLE001 - cache must never break a backtest
            log.warning("Could not write cache entry %s: %s", path, exc)
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return frame
