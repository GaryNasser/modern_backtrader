"""Multi-symbol portfolio with a weekly momentum signal and NAV rebalancing.

Requires a Tushare token to download the daily ETF data.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from modern_backtrader import Broker, DataFeeds


SYMBOLS = ["510300.SH", "510500.SH"]


def load_data(symbol: str) -> pd.DataFrame:
    token = os.getenv("TUSHARE_TOKEN") or os.getenv("TUSHARE_PRO_API")
    if not token:
        raise SystemExit("Set TUSHARE_TOKEN (or TUSHARE_PRO_API) to run this example")

    import tushare as ts

    pro = ts.pro_api(token)
    frame = pro.fund_daily(
        ts_code=symbol,
        start_date="20150101",
        end_date="20260101",
        fields=["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount"],
    )
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    return frame.set_index("trade_date").sort_index()


def main() -> None:
    frames = {symbol: load_data(symbol) for symbol in SYMBOLS}
    feeds = DataFeeds(
        frames,
        backtest_start="2020-01-01",
        backtest_end="2025-01-01",
    )
    broker = Broker(feeds)

    while feeds.next():
        # Rebalance once a week (Monday) using the last completed weekly closes.
        if feeds.now.weekday() != 0:
            continue

        weekly = feeds.bars(30, "week", field="close")
        if len(weekly) < 5:
            continue
        momentum = weekly.pct_change(4).iloc[-1]
        winners = [symbol for symbol in feeds.symbols if momentum[symbol] > 0]

        weight = 1 / len(winners) if winners else 0.0
        targets = {symbol: weight for symbol in winners}
        # Explicit 0 closes positions in symbols that lost the signal.
        for symbol in feeds.symbols:
            targets.setdefault(symbol, 0.0)
        broker.rebalance(targets, at="open")

    broker.analyse_performance()
    print(broker.performance[["nav"]].tail())
    print(broker.trade_log.tail())

    plt.figure(figsize=(12, 6))
    plt.plot(broker.performance["nav"], label="NAV")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
