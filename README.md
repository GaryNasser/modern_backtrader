# Modern Backtrader

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

A lightweight, event-driven backtesting framework for rapid strategy iteration in Python. Existing backtesting frameworks are too bloated for the kind of fast experimentation that research demands, so this one stays small: data feeds, a broker, and a state cache — nothing else in the way.

Version 1.0 adds a single-clock multi-symbol / multi-timeframe API and historical minute-bar acquisition. It includes deliberate breaking changes; see [Upgrading from 0.x](#upgrading-from-0x).

## Installation

Requires Python 3.10+.

Install directly from GitHub:

```bash
pip install git+https://github.com/GaryNasser/modern_backtrader.git
```

Or pin the v1.0.0 release:

```bash
pip install "git+https://github.com/GaryNasser/modern_backtrader.git@v1.0.0"
```

Prebuilt wheels and source distributions are also attached to each [release](https://github.com/GaryNasser/modern_backtrader/releases).

For development, clone the repository and install in editable mode:

```bash
git clone https://github.com/GaryNasser/modern_backtrader.git
cd modern_backtrader
pip install -e .
```

Optional extras (from a clone):

```bash
pip install -e ".[tushare]"   # TushareSource
pip install -e ".[test]"      # pytest
```

## Quick Start

A 5/20-bar moving-average crossover on one instrument. `DataFeeds` owns the clock; `Broker` and `StateManager` only read it.

```python
import pandas as pd
from modern_backtrader import Broker, DataFeeds, StateManager

prices = (
    pd.read_csv("prices.csv", parse_dates=["trade_date"])
    .set_index("trade_date")
    .sort_index()
)

feeds = DataFeeds(
    prices,
    symbol="510300.SH",
    backtest_start="2020-01-01",
    backtest_end="2024-12-31",
)
state = StateManager(feeds)
broker = Broker(feeds, initial_cash=100_000)

while feeds.next():
    close = feeds["510300.SH"].bars(20)["close"]
    fast, slow = close.tail(5).mean(), close.mean()
    state["sma_5"] = fast
    state["sma_20"] = slow

    if fast > slow:
        broker.buy("510300.SH", at="open")
    elif fast < slow:
        broker.sell("510300.SH", at="open")

broker.analyse_performance()
print(broker.performance[["nav"]].tail())
print(broker.trade_log.tail())
```

`Feed.bars()` returns **completed** bars by default (the current bar is excluded) so strategies do not accidentally use a bar that is not finished. Pass `include_current=True` for end-of-bar decisions.

## Multi-Symbol

Pass a mapping of symbol to OHLCV frame. All symbols share one clock and one read API.

```python
from modern_backtrader import Broker, DataFeeds

# load(symbol) -> OHLCV DataFrame with a DatetimeIndex
frames = {
    "510300.SH": load("510300.SH"),
    "510050.SH": load("510050.SH"),
}

feeds = DataFeeds(
    frames,
    backtest_start="2020-01-01",
    backtest_end="2024-12-31",
    align="union",          # or "intersection"
)
broker = Broker(feeds)

while feeds.next():
    # Cross-section: one row per timestamp, one column per symbol.
    weekly_close = feeds.bars(20, "week", field="close")
    momentum = weekly_close.pct_change(4).iloc[-1]

    # Unlisted symbols keep their current position; send explicit zeros to close.
    targets = {
        symbol: (0.5 if momentum[symbol] > 0 else 0.0)
        for symbol in feeds.symbols
    }
    broker.rebalance(targets, at="open")

broker.analyse_performance()
```

- `feeds.bars(n, timeframe, field=...)` returns a cross-section (`index` = period labels, `columns` = symbols).
- Without `field`, the columns are a `MultiIndex(field, symbol)`.
- `feeds[symbol]` / `feeds[symbol, "week"]` return a single-symbol view with flat columns.
- `broker.rebalance()` targets NAV weights, sells before buys, and leaves unlisted symbols unchanged.

`align="union"` keeps every timestamp present in any symbol (missing values become `NaN`); `"intersection"` keeps only timestamps shared by all symbols.

## Multi-Timeframe

Timeframes are derived from the base timeframe. The base must be the finest one.

```python
while feeds.next():
    daily = feeds["510300.SH", "day"].bars(20)
    weekly = feeds["510300.SH", "week"].bars(10)
    monthly = feeds["510300.SH", "month"].bars(6)
```

Canonical timeframes:

| Input | Canonical | Notes |
|---|---|---|
| `1min`, `1m`, `5min`, `5m`, `15min`, `30min`, `60min`, `1h` | `1min` … `60min` | lowercase `m` = minutes |
| `day`, `1d`, `D` | `day` | |
| `week`, `1w`, `W` | `week` | Friday close (W-FRI) |
| `month`, `1M`, `mo`, `ME` | `month` | month end; uppercase `M` = month |
| `year`, `1y`, `Y`, `YE` | `year` | year end |

Completeness rules:

- Daily and higher periods compare **session dates**; a weekly bar becomes available only after the week has closed.
- Intraday periods compare timestamps and are **session aware**: A-share bars never cross the lunch break. The default sessions are `09:30–11:30` and `13:00–15:00`; override with `sessions=` or pass `sessions=None` for a continuous 24h market.
- The 09:30 opening-auction bar is folded into the first intraday bucket.
- Intraday target periods must be an integer multiple of the base period (for example, a 1-minute base can produce 5/15/30/60-minute bars).

`Feed.history()` and `DataFeeds.history()` return the full requested range without completion filtering — use them for research and plotting, not for signals.

## Minute Data Acquisition

`DataSource` is a tiny protocol; the bundled `TushareSource` uses `tushare.pro_bar` historical minute data (stocks, ETFs, indices, futures) with paging, rate limiting and retries. `CachedSource` adds a local pickle cache.

```python
import os
from modern_backtrader import DataFeeds
from modern_backtrader.data_sources import CachedSource, TushareSource

source = CachedSource(
    TushareSource(token=os.environ["TUSHARE_TOKEN"], asset="FD"),  # FD = ETF/fund
    cache_dir=".cache/tushare",
)

feeds = DataFeeds.from_source(
    source,
    ["510300.SH", "510050.SH"],
    timeframe="1min",
    start="2024-01-01 09:00:00",
    end="2024-06-28 15:30:00",
    backtest_start="2024-04-01",
    backtest_end="2024-06-28",
)

while feeds.next():
    m5 = feeds["510300.SH", "5min"].bars(20)
    daily = feeds["510300.SH", "day"].bars(20)
```

Notes:

- Tushare minute data requires a **separate permission** and is limited to one symbol per call with at most 8000 rows per response; `TushareSource` pages monthly and splits a window when it hits the cap.
- Use `asset="E"` for stocks, `"FD"` for ETFs/funds, `"I"` for indices, `"FT"` for futures.
- Historical minute bars are supplied by the vendor after market close. The real-time `rt_etf_min` interface is intentionally not used for backtests.
- `backtest_start` / `backtest_end` default to the range actually returned by the source when omitted.
- For tests or a different endpoint, inject `bar_reader=` or implement your own `DataSource`.
- References: [minute data usage](https://tushare.pro/wctapi/documents/234.md), [pro_bar](https://tushare.pro/wctapi/documents/109.md), [stk_mins](https://tushare.pro/wctapi/documents/370.md).

## Data Contract

- Index: `DatetimeIndex`, unique and ascending. Intraday timestamps are **bar-end** times (`09:31 … 11:30`, `13:01 … 15:00`); daily bars use the session date at 00:00.
- Columns: at least `open/high/low/close`; `volume`/`vol` and `amount` are aggregated with `sum` when present. Other columns default to `last` for higher timeframes; override with `DataFeeds(..., agg={...})`.
- Timezone: all frames must be naive or share the same timezone.
- Backtest window and date arguments must be naive when the data is naive, or aware in the same timezone.
- Constructed frames are treated as immutable. Build a new `DataFeeds` after changing source data.

Orders fill on the **current** base bar at the requested `open`/`close`. Because `bars` excludes the current bar by default, this is the familiar next-bar-open convention: decisions use data through the previous bar and fill at the current bar's open (or close).

## Trading Costs

`Broker` takes `commission` for buys and short covers, `sell_commission` for sells and long closes, and `slippage`. Rates are fractions in `[0, 1)`.

```python
broker = Broker(
    feeds,
    commission=0.0003,
    sell_commission=0.0008,
    slippage=0.003,
)
broker.buy("510300.SH", commission=0.0002)  # this order only
```

Buys fill at `price * (1 + slippage)` and sells at `price * (1 - slippage)`. Commission is charged on turnover and moved through cash. The same rates drive `rebalance` (buy and sell legs) and `close` (long close vs short cover). Passing `None` uses the broker setting; `0` is a valid override.

## API Overview

```python
DataFeeds(
    data,
    *,
    symbol=None,                 # required/inferred for a single DataFrame
    timeframe="day",             # base timeframe (the clock)
    backtest_start=None,
    backtest_end=None,
    step=1,
    align="union",               # or "intersection"
    sessions=A_SHARE_SESSIONS,   # None = continuous 24h
    agg=None,
)
DataFeeds.from_long(df, symbol_col="ts_code", ...)
DataFeeds.from_source(source, symbols, timeframe="1min", *, start, end, ...)

feeds.next() -> bool
feeds.reset()
feeds.now
feeds.clock
feeds.trading_dates
feeds.symbols
feeds.base_timeframe
feeds.frames
feeds.feed(symbol, timeframe=None) -> Feed
feeds[symbol] / feeds[symbol, "5min"] -> Feed
feeds.bars(n=None, timeframe=None, *, field=None, symbols=None, include_current=False)
feeds.history(field=None, timeframe=None, *, start=None, end=None, symbols=None)
feeds.price(symbol, at="close", date=None, missing="raise")
feeds.has_bar(symbol, date=None)

feed.bars(n=None, include_current=False)
feed.history(field=None, start=None, end=None)
feed.price(at="close", date=None, missing="raise")

Broker(feeds, *, initial_cash=100_000, short_leverage=1.0, lot_size=100,
       commission=0.0003, sell_commission=0.0008, slippage=0.003)
broker.buy(symbols, at="open", weights=None, *, commission=None, slippage=None)
broker.sell(symbols, at="open", quantities=None, *, commission=None, slippage=None)
broker.close(at="open", *, commission=None, sell_commission=None, slippage=None)
broker.rebalance(targets, at="open", *, commission=None, sell_commission=None,
                 slippage=None, band=0.0)
broker.analyse_performance()
broker.reset()

StateManager(feeds)
state.view(symbol=None, timeframe=None)
state["key"] / state.view("510300.SH")["key"]
state.last(n, "key", include_current=False)
state.history("key", start=None, end=None)
state.reset()
```

`price(..., missing=...)`:

- `"raise"` (default): exact bar required, otherwise `NoBarError`.
- `"ffill"`: last bar at or before the date.
- `"session"`: last close of that session date; intended for end-of-day valuation, not for intraday signals.

`state` views share the feed clock. Values are written at `feeds.now`; `state[...]` and `state.last()` forward-fill the latest write, so a daily signal can be written once and read later in a minute loop. `state.history()` returns the raw writes (with `NaN` between sparse updates).

## Upgrading from 0.x

1.0 is intentionally not backward compatible with 0.x. The old cursor/observer and `get`/`get_last` APIs are removed; `DataFeeds` is now the only clock.

| 0.x | 1.0 |
|---|---|
| `DataFeeds(df, 1, start, end, True)` | `DataFeeds(df, symbol="...", step=1, backtest_start=..., backtest_end=...)` |
| `feeds.cur_date` | `feeds.now` |
| `feeds.data_index` | `feeds.clock` |
| `feeds.data` | `feeds.frames[symbol]` |
| `feeds.start_idx/end_idx/cursor` | internal; use `feeds.now` |
| `feeds.register/unregister/on_next` | removed — pass `feeds` to `Broker`/`StateManager` |
| `DataFeeds(..., use_iterator=...)` | removed; `next()` starts at the first backtest bar |
| `feeds.get("close")` | `feeds.history("close")` / `feeds[sym].history("close")` |
| `feeds.get_last(n, "day")` | `feeds[sym].bars(n)` |
| `feeds.get_last(n, "week")` | `feeds[sym, "week"].bars(n)` |
| `Broker(df, start, end)` | `Broker(DataFeeds(df, symbol=..., backtest_start=..., backtest_end=...))` |
| `Broker.from_datafeeds(feeds)` | `Broker(feeds)` |
| `broker.next()/cursor/cur_date` | `feeds.next()/feeds.now` |
| `broker.reset_log()` | `broker.reset()` |
| `trade_log.amount` | `trade_log.quantity` |
| `StateManager.from_datafeeds(feeds)` | `StateManager(feeds)` |
| `state.get("x")` | `state.history("x")` |
| `state.get_last_n_day(n, "x")` | `state.last(n, "x")` |
| performance indexed by exchange calendar | performance indexed by `feeds.trading_dates` |

`next()` no longer resets at the end. To run a second pass, call `feeds.reset()` and reset any broker/state you want to reuse:

```python
feeds.reset()
state.reset()
broker.reset()
```

## Project Structure

```
modern_backtrader/
├── data_feeds.py      # DataFeeds + Feed: clock, multi-symbol, multi-timeframe
├── timeframes.py      # Timeframe parsing, session-aware resampling
├── data_sources.py    # DataSource protocol, TushareSource, CachedSource
├── broker.py          # Broker + Portfolio: execution, rebalancing, performance
├── state_manager.py   # Scoped strategy state
└── util.py            # Exchange calendar helper (kept for compatibility)
examples/
├── sma.py             # Single-symbol SMA crossover
├── multi_asset.py     # Multi-symbol + weekly signals + rebalance
└── minute_etf.py      # Tushare minute data + cache + intraday backtest
test/                  # Offline pytest suite
```

## Testing

```bash
pip install -e ".[test]"
pytest -q
```

The test suite is offline and uses deterministic synthetic bars; it does not require a Tushare token or network access. The examples that call Tushare do require a token and (for minute data) the corresponding permission.

## Roadmap

- [x] Support for multiple instruments
- [x] Support for multiple timeframes

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
