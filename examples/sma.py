import os
from dotenv import load_dotenv
import tushare as ts
import pandas as pd
from modern_backtrader.data_feeds import DataFeeds
from modern_backtrader.state_manager import StateManager
from modern_backtrader.broker import Broker
import matplotlib.pyplot as plt

load_dotenv()
pro = ts.pro_api(os.getenv('TUSHARE_PRO_API'))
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

feeds = DataFeeds(df, backtest_start='2020-01-01', backtest_end='2025-01-01')
state = StateManager.from_datafeeds(feeds)
broker = Broker.from_datafeeds(feeds)

while feeds.next():
    closes_5d = feeds.get_last(5, 'day', include_current=True)
    closes_20d = feeds.get_last(20, 'day', include_current=True)
    state['sma_5'] = closes_5d['close'].mean()
    state['sma_20'] = closes_20d['close'].mean()

closes = feeds.get('close')
sma_5 = state.get('sma_5')
sma_20 = state.get('sma_20')
plt.figure(figsize=(12, 6))
plt.plot(closes)
plt.plot(sma_5)
plt.plot(sma_20)
plt.show()

while feeds.next():
    closes_5d = feeds.get_last(5, 'day')['close'].mean()
    closes_20d = feeds.get_last(20, 'day')['close'].mean()

    if closes_5d < closes_20d:
        broker.buy('510300.SH', at='open')
    elif closes_5d > closes_20d:
        broker.sell('510300.SH', at='open')

broker.analyse_performance()
nav = broker.performance[['nav']]
plt.figure(figsize=(12, 6))
plt.plot(nav)
plt.show()
