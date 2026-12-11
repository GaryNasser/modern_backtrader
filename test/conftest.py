from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modern_backtrader import DataFeeds


def _make_daily(seed: int, base: float, dates: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0002, 0.008, len(dates))
    close = base * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0, 0.002, len(dates)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, len(dates))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, len(dates))))
    volume = rng.integers(100_000, 1_000_000, len(dates)).astype(float)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": volume * close,
        },
        index=dates,
    )


def _session_index(day: str) -> pd.DatetimeIndex:
    start = pd.Timestamp(day)
    auction = [start + pd.Timedelta(hours=9, minutes=30)]
    morning = list(
        pd.date_range(
            start + pd.Timedelta(hours=9, minutes=31),
            start + pd.Timedelta(hours=11, minutes=30),
            freq="1min",
        )
    )
    afternoon = list(
        pd.date_range(
            start + pd.Timedelta(hours=13, minutes=1),
            start + pd.Timedelta(hours=15),
            freq="1min",
        )
    )
    return pd.DatetimeIndex(auction + morning + afternoon)


def _make_minute(seed: int, base: float, days: list[str]) -> pd.DataFrame:
    index = pd.DatetimeIndex(
        [timestamp for day in days for timestamp in _session_index(day)]
    )
    rng = np.random.default_rng(seed)
    close = base + np.cumsum(rng.normal(0, 0.01, len(index)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.005, len(index)))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.005, len(index)))
    volume = rng.integers(100, 1000, len(index)).astype(float)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "amount": volume * close,
        },
        index=index,
    )


@pytest.fixture(scope="session")
def daily_dates() -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=120)


@pytest.fixture(scope="session")
def daily_frames(daily_dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    return {
        "AAA": _make_daily(1, 10.0, daily_dates),
        "BBB": _make_daily(2, 20.0, daily_dates),
    }


@pytest.fixture()
def daily_feeds(daily_frames: dict[str, pd.DataFrame]) -> DataFeeds:
    dates = daily_frames["AAA"].index
    return DataFeeds(
        daily_frames,
        backtest_start=dates[10],
        backtest_end=dates[-11],
    )


@pytest.fixture(scope="session")
def minute_frames() -> dict[str, pd.DataFrame]:
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    return {
        "AAA": _make_minute(3, 10.0, days),
        "BBB": _make_minute(4, 20.0, days),
    }


@pytest.fixture()
def minute_feeds(minute_frames: dict[str, pd.DataFrame]) -> DataFeeds:
    return DataFeeds(
        minute_frames,
        timeframe="1min",
        backtest_start="2024-01-02 09:30:00",
        backtest_end="2024-01-04 15:00:00",
        sessions=(("09:30", "11:30"), ("13:00", "15:00")),
    )


def advance_to(feeds: DataFeeds, target) -> pd.Timestamp:
    target_ts = pd.Timestamp(target)
    while feeds.next():
        if feeds.now >= target_ts:
            return feeds.now
    raise AssertionError(f"Reached end of feed before {target_ts}")
