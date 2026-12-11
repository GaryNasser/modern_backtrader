"""Single-symbol 5/20 SMA crossover.

Requires a Tushare token for the daily data download.  The backtest itself only
needs the resulting DataFrame.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from modern_backtrader import Broker, DataFeeds, StateManager


def load_data(ts_code: str) -> pd.DataFrame:
    token = os.getenv("TUSHARE_TOKEN") or os.getenv("TUSHARE_PRO_API")
    if not token:
        raise SystemExit("Set TUSHARE_TOKEN (or TUSHARE_PRO_API) to run this example")

    import tushare as ts

    pro = ts.pro_api(token)
    frame = pro.fund_daily(
        ts_code=ts_code,
        start_date="20150101",
        end_date="20260101",
        fields=[
            "ts_code",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "vol",
            "amount",
        ],
    )
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    return frame.set_index("trade_date").sort_index()


def main() -> None:
    symbol = "510300.SH"
    prices = load_data(symbol)

    feeds = DataFeeds(
        prices,
        symbol=symbol,
        backtest_start="2020-01-01",
        backtest_end="2025-01-01",
    )
    state = StateManager(feeds)
    broker = Broker(feeds)

    while feeds.next():
        closes = feeds[symbol].bars(20)["close"]
        fast = closes.tail(5).mean()
        slow = closes.mean()
        state["sma_5"] = fast
        state["sma_20"] = slow

        if fast > slow:
            broker.buy(symbol, at="open")
        elif fast < slow:
            broker.sell(symbol, at="open")

    broker.analyse_performance()

    close = feeds.history("close")[symbol]
    plt.figure(figsize=(12, 6))
    plt.plot(close, label="close")
    plt.plot(state.history("sma_5"), label="SMA 5")
    plt.plot(state.history("sma_20"), label="SMA 20")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(broker.performance[["nav"]].tail())
    print(broker.trade_log.tail())


if __name__ == "__main__":
    main()
