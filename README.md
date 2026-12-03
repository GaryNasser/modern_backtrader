# Modern Backtrader

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

A lightweight, event-driven backtesting framework for rapid strategy iteration in Python. Existing backtesting frameworks are too bloated for the kind of fast experimentation that research demands, so this one stays small: a data feed, a broker, and a state cache — nothing else in the way.

It was initially developed for the CTA strategy in [quant-research-notebook][repo].

[repo]: https://github.com/GaryNasser/quant-research-notebook

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/GaryNasser/modern_backtrader.git
cd modern_backtrader
pip install -e .
```

To run the test suite:

```bash
pip install -e ".[test]"
pytest
```

## Quick Start

A 5/20-day moving-average crossover on a single instrument:

```python
import pandas as pd
from modern_backtrader.data_feeds import DataFeeds
from modern_backtrader.state_manager import StateManager
from modern_backtrader.broker import Broker

df = pd.read_csv("prices.csv", parse_dates=["trade_date"])
df = df.set_index("trade_date").sort_index()

feeds = DataFeeds(df, backtest_start="2020-01-01", backtest_end="2024-12-31")
state = StateManager.from_datafeeds(feeds)
broker = Broker.from_datafeeds(feeds)

while feeds.next():
    fast = feeds.get_last(5, "day", include_current=True)["close"].mean()
    slow = feeds.get_last(20, "day", include_current=True)["close"].mean()

    if fast > slow:
        broker.buy("510300.SH", at="open")
    elif fast < slow:
        broker.sell("510300.SH", at="open")

broker.analyse_performance()

print(broker.performance[["nav"]].tail())
print(broker.trade_log.tail())
```

Registering `StateManager` and `Broker` on the feed keeps their cursors synchronized with every `feeds.next()` call.

## Project Structure

```
modern_backtrader/
├── data_feeds.py      # Cursor-based iteration over a price DataFrame
├── broker.py          # Portfolio accounting, order execution, performance
├── state_manager.py   # Per-bar indicator/state cache
└── util.py            # Exchange calendar helpers
examples/
└── sma.py             # End-to-end SMA crossover example
test/                  # pytest suite
```

## Roadmap

- [ ] Support for multiple instruments
- [ ] Support for multiple timeframes

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
