from __future__ import annotations

import pickle

import pandas as pd
import pytest

from modern_backtrader.data_sources import (
    CachedSource,
    DataSourceError,
    TushareSource,
    normalize_minute_frame,
)
from modern_backtrader.timeframes import Timeframe


def _minute_frame(start: str, periods: int) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq="1min")
    return pd.DataFrame(
        {
            "trade_time": index,
            "open": 10.0,
            "high": 10.1,
            "low": 9.9,
            "close": 10.05,
            "vol": 100.0,
            "amount": 1000.0,
            "ts_code": "000001.SZ",
        }
    )


class TestNormalise:
    def test_normalise_tushare_frame(self):
        raw = _minute_frame("2024-01-02 09:30:00", 3)
        raw = pd.concat([raw.iloc[[2, 0]], raw])
        frame = normalize_minute_frame(raw)
        assert isinstance(frame.index, pd.DatetimeIndex)
        assert frame.index.name == "datetime"
        assert "volume" in frame.columns
        assert "vol" not in frame.columns
        assert "ts_code" not in frame.columns
        assert frame.index.is_monotonic_increasing
        assert frame.index.is_unique

    def test_normalise_none(self):
        frame = normalize_minute_frame(None)
        assert frame.empty
        assert isinstance(frame.index, pd.DatetimeIndex)
        assert "close" in frame.columns


class _RangeReader:
    """Return every minute inside the requested range."""

    def __init__(self):
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        start = pd.Timestamp(kwargs["start_date"])
        end = pd.Timestamp(kwargs["end_date"])
        index = pd.date_range(start, end, freq="1min")
        return pd.DataFrame(
            {
                "trade_time": index,
                "open": 10.0,
                "high": 10.1,
                "low": 9.9,
                "close": 10.05,
                "vol": 100.0,
                "amount": 1000.0,
                "ts_code": kwargs["ts_code"],
            }
        )


class TestTushareSource:
    def test_fetch_and_normalise(self):
        reader = _RangeReader()
        source = TushareSource(
            bar_reader=reader,
            asset="FD",
            chunk_days=5,
            max_bars=8000,
            min_interval=0,
            retries=1,
        )
        frame = source.fetch("510300.SH", "1min", "2024-01-02 09:30:00", "2024-01-02 09:35:00")
        assert not frame.empty
        assert "volume" in frame.columns
        assert frame.index[0] == pd.Timestamp("2024-01-02 09:30:00")
        assert frame.index[-1] == pd.Timestamp("2024-01-02 09:35:00")

    def test_adaptive_paging(self):
        reader = _RangeReader()
        source = TushareSource(
            bar_reader=reader,
            chunk_days=30,
            max_bars=8000,
            min_interval=0,
            retries=1,
        )
        frame = source.fetch("510300.SH", "1min", "2024-01-01", "2024-01-10 23:59:59")
        assert reader.calls > 1
        assert len(frame) > 8000
        assert frame.index.is_unique
        assert frame.index.is_monotonic_increasing

    def test_retry(self):
        reader = _RangeReader()
        calls = {"count": 0}

        def flaky(**kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("temporary failure")
            return reader(**kwargs)

        source = TushareSource(
            bar_reader=flaky,
            chunk_days=5,
            max_bars=8000,
            min_interval=0,
            retries=2,
            backoff=0,
        )
        frame = source.fetch("510300.SH", "5min", "2024-01-02 09:30:00", "2024-01-02 09:35:00")
        assert not frame.empty
        assert calls["count"] == 2

    def test_retry_exhausted(self):
        def failing(**kwargs):
            raise RuntimeError("permission denied")

        source = TushareSource(
            bar_reader=failing,
            min_interval=0,
            retries=2,
            backoff=0,
        )
        with pytest.raises(DataSourceError):
            source.fetch("510300.SH", "1min", "2024-01-02 09:30:00", "2024-01-02 09:35:00")

    def test_rejects_daily(self):
        source = TushareSource(bar_reader=_RangeReader(), min_interval=0)
        with pytest.raises(DataSourceError):
            source.fetch("510300.SH", "day", "2024-01-02", "2024-01-03")

    def test_requires_range(self):
        source = TushareSource(bar_reader=_RangeReader(), min_interval=0)
        with pytest.raises(ValueError):
            source.fetch("510300.SH", "1min", None, None)

    def test_empty_result(self):
        def empty(**kwargs):
            return pd.DataFrame()

        source = TushareSource(bar_reader=empty, min_interval=0)
        frame = source.fetch("510300.SH", "1min", "2024-01-02 09:30:00", "2024-01-02 09:35:00")
        assert frame.empty


class TestSourceIntegration:
    def test_tushare_source_feeds_minute_derivation(self, minute_frames):
        from modern_backtrader import DataFeeds

        raw = minute_frames["AAA"].reset_index().rename(columns={"index": "trade_time"})

        def reader(**kwargs):
            return raw

        source = TushareSource(
            bar_reader=reader,
            asset="FD",
            chunk_days=5,
            min_interval=0,
        )
        feeds = DataFeeds.from_source(
            source,
            ["AAA"],
            timeframe="1min",
            start="2024-01-02 09:30:00",
            end="2024-01-02 15:00:00",
        )
        while feeds.next() and feeds.now < pd.Timestamp("2024-01-02 09:36:00"):
            pass
        five = feeds["AAA", "5min"].bars()
        assert list(five.index) == [pd.Timestamp("2024-01-02 09:35:00")]
        daily = feeds["AAA", "day"].bars()
        assert len(daily) == 0


class _CountingSource:
    name = "counting"

    def __init__(self):
        self.calls = 0

    def fetch(self, symbol, timeframe, start, end):
        self.calls += 1
        assert Timeframe.parse(timeframe).name == "1min"
        return normalize_minute_frame(_minute_frame("2024-01-02 09:30:00", 5))


class TestCachedSource:
    def test_cache_hit(self, tmp_path):
        source = _CountingSource()
        cached = CachedSource(source, tmp_path / "cache")
        first = cached.fetch("510300.SH", "1min", "2024-01-02 09:30:00", "2024-01-02 09:35:00")
        second = cached.fetch("510300.SH", "1min", "2024-01-02 09:30:00", "2024-01-02 09:35:00")
        assert source.calls == 1
        pd.testing.assert_frame_equal(first, second)
        assert list((tmp_path / "cache").rglob("*.pkl"))

    def test_corrupt_cache_refetches(self, tmp_path):
        source = _CountingSource()
        cached = CachedSource(source, tmp_path / "cache")
        cached.fetch("510300.SH", "1min", "2024-01-02 09:30:00", "2024-01-02 09:35:00")
        cache_file = next((tmp_path / "cache").rglob("*.pkl"))
        cache_file.write_bytes(b"not-a-pickle")
        cached.fetch("510300.SH", "1min", "2024-01-02 09:30:00", "2024-01-02 09:35:00")
        assert source.calls == 2
        with cache_file.open("rb") as handle:
            assert isinstance(pickle.load(handle), pd.DataFrame)
