from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modern_backtrader import DataFeeds, DataSourceError, NoBarError
from test.conftest import advance_to


class TestConstruction:
    def test_single_frame_infers_symbol_from_ts_code(self, daily_frames, daily_dates):
        frame = daily_frames["AAA"].copy()
        frame["ts_code"] = "AAA"
        feeds = DataFeeds(
            frame,
            backtest_start=daily_dates[10],
            backtest_end=daily_dates[30],
        )
        assert feeds.symbols == ("AAA",)

    def test_single_frame_requires_symbol(self, daily_frames, daily_dates):
        with pytest.raises(ValueError):
            DataFeeds(daily_frames["AAA"], backtest_start=daily_dates[10])

    def test_mapping_and_symbol_conflict(self, daily_frames):
        with pytest.raises(ValueError):
            DataFeeds(daily_frames, symbol="AAA")

    def test_empty_mapping(self):
        with pytest.raises(ValueError):
            DataFeeds({})

    def test_duplicate_timestamps(self, daily_frames, daily_dates):
        frame = pd.concat([daily_frames["AAA"], daily_frames["AAA"].iloc[[0]]])
        with pytest.raises(ValueError):
            DataFeeds({"AAA": frame}, backtest_start=daily_dates[10])

    def test_from_long(self, daily_frames, daily_dates):
        long = pd.concat(
            [frame.assign(ts_code=symbol) for symbol, frame in daily_frames.items()]
        ).sort_index()
        feeds = DataFeeds.from_long(
            long,
            backtest_start=daily_dates[10],
            backtest_end=daily_dates[30],
        )
        assert feeds.symbols == ("AAA", "BBB")
        assert len(feeds.clock) == len(daily_dates)

    def test_union_and_intersection(self, daily_frames, daily_dates):
        frames = {key: value.copy() for key, value in daily_frames.items()}
        frames["BBB"] = frames["BBB"].drop(daily_dates[15])
        union = DataFeeds(frames, backtest_start=daily_dates[10], backtest_end=daily_dates[30])
        inter = DataFeeds(
            frames,
            align="intersection",
            backtest_start=daily_dates[10],
            backtest_end=daily_dates[30],
        )
        assert daily_dates[15] in union.clock
        assert daily_dates[15] not in inter.clock

    def test_invalid_window(self, daily_frames, daily_dates):
        with pytest.raises(ValueError):
            DataFeeds(
                daily_frames,
                backtest_start=daily_dates[30],
                backtest_end=daily_dates[10],
            )


class TestTimezones:
    def test_aware_data_with_naive_window(self, daily_frames, daily_dates):
        frames = {
            symbol: frame.tz_localize("Asia/Shanghai")
            for symbol, frame in daily_frames.items()
        }
        feeds = DataFeeds(
            frames,
            backtest_start=daily_dates[10],
            backtest_end=daily_dates[20],
        )
        assert feeds.next() is True
        assert str(feeds.now.tz) == "Asia/Shanghai"
        assert feeds.trading_dates.tz is not None

    def test_aware_window_with_naive_data_raises(self, daily_frames, daily_dates):
        with pytest.raises(ValueError):
            DataFeeds(
                daily_frames,
                backtest_start=pd.Timestamp(daily_dates[10], tz="UTC"),
                backtest_end=pd.Timestamp(daily_dates[20], tz="UTC"),
            )


class TestBars:
    def test_default_excludes_current(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[20])
        bars = daily_feeds["AAA"].bars(5)
        assert list(bars.index) == list(daily_dates[15:20])
        with_current = daily_feeds["AAA"].bars(5, include_current=True)
        assert list(with_current.index) == list(daily_dates[16:21])

    def test_cross_section_field_and_panel(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[20])
        close = daily_feeds.bars(5, "day", field="close")
        assert list(close.columns) == ["AAA", "BBB"]
        assert len(close) == 5
        assert close.index[-1] == daily_dates[19]

        panel = daily_feeds.bars(5, "day")
        assert panel.columns.names == ["field", "symbol"]
        assert ("close", "AAA") in panel.columns
        assert ("volume", "BBB") in panel.columns

    def test_weekly_bars_and_alignment(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[30])
        weekly = daily_feeds["AAA", "week"].bars()
        assert len(weekly) > 0
        assert all(label.weekday() == 4 for label in weekly.index)
        cross = daily_feeds.bars(3, "week", field="close")
        assert len(cross) == 3
        assert cross.index[-1] == weekly.index[-1]

    def test_minute_and_derived_timeframes(self, minute_feeds):
        advance_to(minute_feeds, "2024-01-02 09:36:00")
        five = minute_feeds["AAA", "5min"].bars()
        assert list(five.index) == [pd.Timestamp("2024-01-02 09:35:00")]
        current = minute_feeds["AAA", "5min"].bars(include_current=True)
        assert current.index[-1] == pd.Timestamp("2024-01-02 09:40:00")
        daily = minute_feeds["AAA", "day"].bars()
        assert len(daily) == 0
        cross = minute_feeds.bars(1, "5min", field="close")
        assert cross.index[-1] == pd.Timestamp("2024-01-02 09:35:00")

    def test_no_lookahead(self, daily_frames, daily_dates):
        now = daily_dates[30]
        full = DataFeeds(
            daily_frames,
            backtest_start=daily_dates[10],
            backtest_end=daily_dates[-11],
        )
        truncated = DataFeeds(
            {symbol: frame.loc[:now] for symbol, frame in daily_frames.items()},
            backtest_start=daily_dates[10],
            backtest_end=now,
        )
        advance_to(full, now)
        advance_to(truncated, now)

        pd.testing.assert_frame_equal(full["AAA"].bars(20), truncated["AAA"].bars(20))
        pd.testing.assert_frame_equal(
            full.bars(5, "week", field="close"),
            truncated.bars(5, "week", field="close"),
        )
        pd.testing.assert_frame_equal(
            full["AAA"].bars(1, include_current=True),
            truncated["AAA"].bars(1, include_current=True),
        )

    def test_history_includes_window(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[20])
        history = daily_feeds.history("close")
        assert history.index[-1] == daily_dates[-11]
        assert history.index[0] == daily_dates[10]
        assert daily_feeds["AAA"].history("close").index[-1] == daily_dates[-11]

    def test_missing_symbol_is_nan_in_cross_section(self, daily_frames, daily_dates):
        frames = {key: value.copy() for key, value in daily_frames.items()}
        frames["BBB"] = frames["BBB"].drop(daily_dates[15])
        feeds = DataFeeds(frames, backtest_start=daily_dates[10], backtest_end=daily_dates[30])
        advance_to(feeds, daily_dates[20])
        close = feeds.bars(10, "day", field="close")
        assert np.isnan(close.loc[daily_dates[15], "BBB"])
        assert np.isfinite(close.loc[daily_dates[15], "AAA"])

    def test_unknown_symbol(self, daily_feeds):
        with pytest.raises(KeyError):
            daily_feeds["NOPE"]

    def test_finer_timeframe_rejected(self, daily_feeds):
        with pytest.raises(ValueError):
            daily_feeds["AAA", "5min"]


class TestPrices:
    def test_exact_and_ffill(self, daily_feeds, daily_dates, daily_frames):
        advance_to(daily_feeds, daily_dates[20])
        close = daily_frames["AAA"].loc[daily_dates[20], "close"]
        assert daily_feeds.price("AAA", "close") == pytest.approx(close)
        later = daily_dates[20] + pd.Timedelta(hours=12)
        assert daily_feeds.price("AAA", "close", date=later, missing="ffill") == pytest.approx(close)
        with pytest.raises(NoBarError):
            daily_feeds.price("AAA", "close", date=later)

    def test_session_price(self, minute_feeds):
        close = minute_feeds["AAA"].history("close").loc["2024-01-04 15:00:00"]
        assert minute_feeds.price(
            "AAA", "close", date="2024-01-04 23:00:00", missing="session"
        ) == pytest.approx(close)

    def test_has_bar(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[20])
        assert daily_feeds.has_bar("AAA")
        assert not daily_feeds.has_bar("AAA", daily_dates[20] + pd.Timedelta(hours=12))


class TestClock:
    def test_first_next_and_reset(self, daily_feeds, daily_dates):
        assert daily_feeds.next() is True
        assert daily_feeds.now == daily_dates[10]
        daily_feeds.next()
        daily_feeds.reset()
        assert daily_feeds.next() is True
        assert daily_feeds.now == daily_dates[10]

    def test_no_auto_reset_at_end(self, daily_feeds):
        while daily_feeds.next():
            pass
        last = daily_feeds.now
        assert daily_feeds.next() is False
        assert daily_feeds.now == last

    def test_step(self, daily_frames, daily_dates):
        feeds = DataFeeds(
            daily_frames,
            step=2,
            backtest_start=daily_dates[10],
            backtest_end=daily_dates[30],
        )
        assert feeds.next() is True
        assert feeds.now == daily_dates[10]
        assert feeds.next() is True
        assert feeds.now == daily_dates[12]

    def test_now_requires_next(self, daily_feeds):
        with pytest.raises(RuntimeError):
            _ = daily_feeds.now

    def test_trading_dates(self, minute_feeds):
        expected = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="date")
        pd.testing.assert_index_equal(minute_feeds.trading_dates, expected)

    def test_empty_window(self, daily_frames, daily_dates):
        feeds = DataFeeds(
            daily_frames,
            backtest_start="2024-01-06",
            backtest_end="2024-01-07",
        )
        assert feeds.next() is False
        with pytest.raises(RuntimeError):
            _ = feeds.now


class TestFromSource:
    def test_from_source(self, daily_frames, daily_dates):
        class Source:
            name = "fake"

            def __init__(self):
                self.calls = []

            def fetch(self, symbol, timeframe, start, end):
                self.calls.append((symbol, str(timeframe), start, end))
                return daily_frames[symbol].loc[start:end]

        source = Source()
        feeds = DataFeeds.from_source(
            source,
            ["AAA", "BBB"],
            timeframe="day",
            start=daily_dates[0],
            end=daily_dates[50],
            backtest_start=daily_dates[10],
            backtest_end=daily_dates[40],
        )
        assert len(source.calls) == 2
        assert feeds.symbols == ("AAA", "BBB")
        assert feeds.backtest_start == daily_dates[10]
        assert feeds.backtest_end == daily_dates[40]

    def test_from_source_skip_missing(self, daily_frames, daily_dates):
        class Source:
            name = "fake"

            def fetch(self, symbol, timeframe, start, end):
                if symbol == "BBB":
                    return daily_frames["BBB"].iloc[:0]
                return daily_frames[symbol].loc[start:end]

        with pytest.raises(DataSourceError):
            DataFeeds.from_source(
                Source(),
                ["AAA", "BBB"],
                timeframe="day",
                start=daily_dates[0],
                end=daily_dates[50],
            )
        feeds = DataFeeds.from_source(
            Source(),
            ["AAA", "BBB"],
            timeframe="day",
            start=daily_dates[0],
            end=daily_dates[50],
            skip_missing=True,
        )
        assert feeds.symbols == ("AAA",)

    def test_from_source_requires_range(self, daily_frames):
        class Source:
            name = "fake"

            def fetch(self, symbol, timeframe, start, end):
                return daily_frames[symbol]

        with pytest.raises(ValueError):
            DataFeeds.from_source(Source(), ["AAA"])
