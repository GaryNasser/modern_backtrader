import os
from dotenv import load_dotenv
import pytest
import pandas as pd
import tushare as ts
from modern_backtrader.data_feeds import DataFeeds

BACKTEST_START = '2020-01-01'
BACKTEST_END = '2025-12-31'

load_dotenv()
pro = ts.pro_api(os.getenv('TUSHARE_PRO_API'))

@pytest.fixture
def sample_data():
    df = pro.fund_daily(
        ts_code='510300.SH',
        start_date='20150101',
        end_date='20260101',
        fields=[
            'ts_code',
            'trade_date',
            'pre_close',
            'open',
            'high',
            'low',
            'close',
            'change',
            'pct_chg',
            'vol',
            'amount'
        ]
    )

    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df.set_index('trade_date', drop=True)
    df = df.sort_index()

    return df

@pytest.fixture
def sample_datafeeds(sample_data):
    datafeeds = DataFeeds(sample_data)

    return datafeeds