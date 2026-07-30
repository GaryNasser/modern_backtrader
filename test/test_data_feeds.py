from datetime import timedelta
import numpy as np
import pandas as pd
from modern_backtrader.data_feeds import DataFeeds
from test.conftest import PERIODS, SAMPLE_START


class TestDataFeeds:
    def test_backtest_date(self, sample_data):
        invalid_start = pd.to_datetime(SAMPLE_START) - timedelta(days=10)
        invalid_end = pd.to_datetime(SAMPLE_START) + timedelta(days=2 * PERIODS)
        datafeeds = DataFeeds(data=sample_data, backtest_start=invalid_start, backtest_end=invalid_end)
        assert datafeeds.backtest_start == sample_data.index.min()
        assert datafeeds.backtest_end == sample_data.index.max()

    def test_cursor_normal(self, sample_data):
        delta = np.random.randint(0, PERIODS)
        backtest_start = pd.to_datetime(SAMPLE_START) + timedelta(days=delta)
        datafeeds = DataFeeds(data=sample_data, backtest_start=backtest_start)
        assert datafeeds.cursor == delta

    def test_next(self, sample_data):
        datafeeds = DataFeeds(data=sample_data)
        assert datafeeds.cursor == 0

        for i in range(1, PERIODS):
            assert datafeeds.next() == True
            assert datafeeds.cursor == i

        assert datafeeds.next() == False

        datafeeds.reset_cursor()
        assert datafeeds.cursor == 0

        pos = 0
        for i in range(10):
            step = np.random.randint(1, PERIODS // 20)
            pos += step
            datafeeds.next(step=step)
            assert datafeeds.cursor == pos

    def test_get_last(self, sample_data):
        datafeeds = DataFeeds(data=sample_data)

        for i in range(10):
            assert datafeeds.get_last(10, freq='day', auto_next=True) is None

        assert datafeeds.get_last(10, freq='day') is not None
        assert len(datafeeds.get_last(10, freq='day')) == 10

        start = pd.to_datetime(SAMPLE_START) + timedelta(days=20)
        datafeeds.backtest_start = start

        df_1 = datafeeds.get_last(10, freq='day')

        assert len(df_1) == 10
        assert df_1.index.max() == start - timedelta(days=1)
        assert df_1.index.min() == start - timedelta(days=10)

        df_2 = datafeeds.get_last(10, freq='day', include_current=True)
        assert len(df_2) == 10
        assert df_2.index.max() == start
        assert df_2.index.min() == start - timedelta(days=9)

        start = pd.to_datetime(SAMPLE_START) + pd.DateOffset(years=1)
        datafeeds.backtest_start = start

        expected_start_1 = start - pd.DateOffset(years=1)
        expected_end = start - pd.DateOffset(days=1)

        df_3 = datafeeds.get_last(1, 'year')
        assert df_3.index.min() == expected_start_1
        assert df_3.index.max() == expected_end

        expected_start_2 = start - pd.DateOffset(months=1)

        df_4 = datafeeds.get_last(1, 'month')
        assert df_4.index.min() == expected_start_2
        assert df_4.index.max() == expected_end

        start_monday = start - pd.Timedelta(days=start.weekday())
        last_monday = start_monday - pd.DateOffset(weeks=1)
        last_sunday = last_monday + pd.Timedelta(days=6)

        expected_start_3 = last_monday
        expected_end_week = last_sunday

        df_5 = datafeeds.get_last(1, 'week')
        assert df_5.index.min() == expected_start_3
        assert df_5.index.max() == expected_end_week