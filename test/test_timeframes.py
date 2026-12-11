from __future__ import annotations

import pandas as pd
import pytest

from modern_backtrader.timeframes import (
    A_SHARE_SESSIONS,
    Timeframe,
    agg_map,
    filter_completed,
    parse_sessions,
    period_labels,
    resample_frame,
)
from test.conftest import _session_index


class TestTimeframeParsing:
    @pytest.mark.parametrize(
        ("value", "name"),
        [
            ("1m", "1min"),
            ("1min", "1min"),
            ("5m", "5min"),
            ("15min", "15min"),
            ("60min", "60min"),
            ("1h", "60min"),
            ("day", "day"),
            ("1d", "day"),
            ("D", "day"),
            ("week", "week"),
            ("1w", "week"),
            ("month", "month"),
            ("1M", "month"),
            ("mo", "month"),
            ("year", "year"),
            ("1y", "year"),
        ],
    )
    def test_aliases(self, value, name):
        assert Timeframe.parse(value).name == name

    def test_month_versus_minute(self):
        assert Timeframe.parse("1M").is_intraday is False
        assert Timeframe.parse("1m").minutes == 1

    def test_unknown_timeframe(self):
        with pytest.raises(ValueError):
            Timeframe.parse("fortnight")

    def test_fit_from(self):
        minute = Timeframe.parse("1min")
        assert Timeframe.parse("5min").fit_from(minute)
        assert Timeframe.parse("day").fit_from(minute)
        assert not Timeframe.parse("5min").fit_from(Timeframe.parse("day"))


class TestSessions:
    def test_default_sessions(self):
        sessions = parse_sessions(A_SHARE_SESSIONS)
        assert len(sessions) == 2
        assert sessions[0].length_minutes == 120
        assert sessions[1].length_minutes == 120

    def test_overlap_rejected(self):
        with pytest.raises(ValueError):
            parse_sessions((("09:30", "11:30"), ("11:00", "15:00")))

    def test_invalid_time(self):
        with pytest.raises(ValueError):
            parse_sessions((("9:3", "11:30"),))

    def test_empty_sessions(self):
        with pytest.raises(ValueError):
            parse_sessions(())


class TestIntradayResampling:
    def test_a_share_bucket_counts(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        base = Timeframe.parse("1min")

        five = resample_frame(df, base, Timeframe.parse("5min"), sessions, agg)
        thirty = resample_frame(df, base, Timeframe.parse("30min"), sessions, agg)
        sixty = resample_frame(df, base, Timeframe.parse("60min"), sessions, agg)

        assert len(five) == 3 * 48
        assert len(thirty) == 3 * 8
        assert len(sixty) == 3 * 4
        day_labels = [label.strftime("%H:%M") for label in five.loc["2024-01-02"].index]
        assert day_labels[0] == "09:35"
        assert day_labels[23] == "11:30"
        assert day_labels[24] == "13:05"
        assert day_labels[-1] == "15:00"
        assert "11:35" not in day_labels
        assert "13:00" not in day_labels

    def test_first_bucket_folds_auction(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        five = resample_frame(df, Timeframe.parse("1min"), Timeframe.parse("5min"), sessions, agg)
        first = five.iloc[0]

        window = df.loc["2024-01-02 09:30:00":"2024-01-02 09:35:00"]
        assert first["open"] == pytest.approx(window["open"].iloc[0])
        assert first["close"] == pytest.approx(window["close"].iloc[-1])
        assert first["high"] == pytest.approx(window["high"].max())
        assert first["low"] == pytest.approx(window["low"].min())
        assert first["volume"] == pytest.approx(window["volume"].sum())
        assert five.index[0] == pd.Timestamp("2024-01-02 09:35:00")

    def test_no_lunch_break_bar(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        thirty = resample_frame(df, Timeframe.parse("1min"), Timeframe.parse("30min"), sessions, agg)
        labels = thirty.loc["2024-01-02"].index
        assert pd.Timestamp("2024-01-02 11:30:00") in labels
        assert pd.Timestamp("2024-01-02 13:30:00") in labels
        assert not any(
            pd.Timestamp("2024-01-02 11:30:00") < label < pd.Timestamp("2024-01-02 13:30:00")
            for label in labels
        )

    def test_sixty_minute_labels(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        sixty = resample_frame(df, Timeframe.parse("1min"), Timeframe.parse("60min"), sessions, agg)
        labels = [label.strftime("%H:%M") for label in sixty.loc["2024-01-02"].index]
        assert labels == ["10:30", "11:30", "14:00", "15:00"]

    def test_daily_and_weekly(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        daily = resample_frame(df, Timeframe.parse("1min"), Timeframe.parse("day"), sessions, agg)
        weekly = resample_frame(df, Timeframe.parse("1min"), Timeframe.parse("week"), sessions, agg)

        assert len(daily) == 3
        assert daily.index[0] == pd.Timestamp("2024-01-02")
        day = df.loc["2024-01-02"]
        assert daily.iloc[0]["open"] == pytest.approx(day["open"].iloc[0])
        assert daily.iloc[0]["close"] == pytest.approx(day["close"].iloc[-1])
        assert daily.iloc[0]["volume"] == pytest.approx(day["volume"].sum())
        assert len(weekly) == 1
        assert weekly.index[0] == pd.Timestamp("2024-01-05")

    def test_rejects_non_multiple(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        with pytest.raises(ValueError):
            resample_frame(df, Timeframe.parse("5min"), Timeframe.parse("7min"), sessions, agg)

    def test_rejects_too_long(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        with pytest.raises(ValueError):
            resample_frame(df, Timeframe.parse("1min"), Timeframe.parse("240min"), sessions, agg)


class TestCompletion:
    def test_completed_before_now(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        five = resample_frame(df, Timeframe.parse("1min"), Timeframe.parse("5min"), sessions, agg)

        at_935 = filter_completed(five, Timeframe.parse("5min"), pd.Timestamp("2024-01-02 09:35:00"))
        at_936 = filter_completed(five, Timeframe.parse("5min"), pd.Timestamp("2024-01-02 09:36:00"))
        assert len(at_935) == 0
        assert at_936.index[-1] == pd.Timestamp("2024-01-02 09:35:00")

    def test_daily_session_boundary(self, minute_frames):
        df = minute_frames["AAA"]
        sessions = parse_sessions(A_SHARE_SESSIONS)
        agg = agg_map(df.columns)
        daily = resample_frame(df, Timeframe.parse("1min"), Timeframe.parse("day"), sessions, agg)

        before = filter_completed(daily, Timeframe.parse("day"), pd.Timestamp("2024-01-03 10:00:00"))
        after = filter_completed(daily, Timeframe.parse("day"), pd.Timestamp("2024-01-04 00:30:00"))
        assert before.index[-1] == pd.Timestamp("2024-01-02")
        assert after.index[-1] == pd.Timestamp("2024-01-03")

    def test_period_labels(self, minute_frames):
        clock = pd.DatetimeIndex([t for day in ["2024-01-02", "2024-01-03"] for t in _session_index(day)])
        labels = period_labels(clock, Timeframe.parse("week"), parse_sessions(A_SHARE_SESSIONS))
        assert labels.tolist() == [pd.Timestamp("2024-01-05")]
