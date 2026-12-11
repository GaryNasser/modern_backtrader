"""Intraday ETF backtest with cached Tushare minute bars.

Historical minute data requires a Tushare token and the separate "A-share
historical minute" permission.  The first run downloads monthly chunks; later
runs reuse the local cache.
"""

import os

from modern_backtrader import Broker, DataFeeds
from modern_backtrader.data_sources import CachedSource, TushareSource


def main() -> None:
    token = os.getenv("TUSHARE_TOKEN") or os.getenv("TUSHARE_PRO_API")
    if not token:
        raise SystemExit("Set TUSHARE_TOKEN (or TUSHARE_PRO_API) to run this example")

    source = CachedSource(
        TushareSource(token=token, asset="FD"),  # ETF / fund
        cache_dir=".cache/tushare-minute",
    )
    feeds = DataFeeds.from_source(
        source,
        ["510300.SH"],
        timeframe="1min",
        start="2024-01-01 09:00:00",
        end="2024-06-28 15:30:00",
        backtest_start="2024-03-01",
        backtest_end="2024-06-28",
    )
    broker = Broker(feeds, initial_cash=100_000)

    while feeds.next():
        five = feeds["510300.SH", "5min"].bars(20)
        if len(five) < 20:
            continue
        fast = five["close"].tail(5).mean()
        slow = five["close"].mean()

        if fast > slow:
            broker.buy("510300.SH", at="open")
        elif fast < slow:
            broker.sell("510300.SH", at="open")

    broker.analyse_performance()
    print(broker.performance[["nav"]].tail())
    print(broker.trade_log.tail())


if __name__ == "__main__":
    main()
