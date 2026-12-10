from __future__ import annotations

import pandas as pd
import pytest

from modern_backtrader import StateManager
from test.conftest import advance_to


class TestState:
    def test_requires_feeds(self):
        with pytest.raises(TypeError):
            StateManager(None)

    def test_global_state_ffill_and_history(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        state = StateManager(daily_feeds)
        state["sma"] = 1.5
        assert state["sma"] == 1.5

        advance_to(daily_feeds, daily_dates[20])
        assert state["sma"] == 1.5
        last = state.last(3, "sma")
        assert len(last) == 3
        assert (last == 1.5).all()
        history = state.history("sma")
        assert history.loc[daily_dates[10]] == 1.5
        assert pd.isna(history.loc[daily_dates[11]])

    def test_views_are_isolated(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        state = StateManager(daily_feeds)
        state.view("AAA")["signal"] = 1
        state.view("BBB")["signal"] = 2
        state.view("AAA", "week")["signal"] = 3

        assert state.view("AAA")["signal"] == 1
        assert state.view("BBB")["signal"] == 2
        assert state.view("AAA", "week")["signal"] == 3
        with pytest.raises(KeyError):
            state["signal"]

    def test_last_include_current(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        state = StateManager(daily_feeds)
        state["x"] = 1.0
        advance_to(daily_feeds, daily_dates[12])
        state["x"] = 2.0

        without = state.last(1, "x")
        with_current = state.last(1, "x", include_current=True)
        assert without.iloc[0] == 1.0
        assert with_current.iloc[0] == 2.0

    def test_reset(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        state = StateManager(daily_feeds)
        state["x"] = 1.0
        state.view("AAA")["y"] = 2.0
        state.reset()
        with pytest.raises(KeyError):
            state["x"]
        with pytest.raises(KeyError):
            state.view("AAA")["y"]

    def test_minute_ffill(self, minute_feeds):
        advance_to(minute_feeds, "2024-01-02 09:31:00")
        state = StateManager(minute_feeds)
        state.view("AAA")["vwap"] = 10.0
        advance_to(minute_feeds, "2024-01-02 09:40:00")
        assert state.view("AAA")["vwap"] == 10.0
        assert len(state.view("AAA").last(3, "vwap")) == 3

    def test_load_from_csv(self, daily_feeds, daily_dates, tmp_path):
        advance_to(daily_feeds, daily_dates[10])
        state = StateManager(daily_feeds)
        path = tmp_path / "state.csv"
        pd.DataFrame(
            {"custom": [5.0, 6.0]},
            index=pd.DatetimeIndex([daily_dates[10], daily_dates[11]]),
        ).to_csv(path)
        state.load_from_csv("custom", path)
        assert state["custom"] == 5.0
        advance_to(daily_feeds, daily_dates[11])
        assert state["custom"] == 6.0
