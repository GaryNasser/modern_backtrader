# Changelog

## 1.0.0

### Added

- Multi-symbol `DataFeeds`: pass a mapping of symbol to OHLCV frame, use one shared clock, access single-symbol views with `feeds[symbol]` / `feeds[symbol, timeframe]`.
- Multi-timeframe reads: day/week/month/year and 1/5/15/30/60-minute bars derived from the base timeframe with session-aware resampling, plus `bars` (signal-safe) and `history` (full range).
- Cross-sectional `DataFeeds.bars()` / `DataFeeds.history()` with `field` and `symbols` selection.
- `DataFeeds.from_long()` for long-format frames.
- Historical minute data acquisition:
  - `DataSource` protocol;
  - `TushareSource` with monthly paging, adaptive splitting at the 8000-row cap, retries, rate limiting and normalisation;
  - `CachedSource` with atomic pickle caching;
  - `DataFeeds.from_source()`.
- `Broker(feeds)` reads prices from the feed; multi-symbol buy/sell/close and `rebalance()` with target NAV weights.
- `Broker` takes `commission`, `sell_commission` and `slippage`; `buy`, `sell`, `close` and `rebalance` accept per-order overrides.
- `Portfolio.nav()`, `Portfolio.rebalance()` and configurable `lot_size`.
- Scoped `StateManager` views: `state.view(symbol, timeframe)`, forward-filled reads, `last()` and `history()`.
- Optional `[tushare]` extra.

### Changed

- `Broker` no longer owns a cursor or accepts a raw DataFrame; it requires a `DataFeeds` instance.
- `StateManager` is constructed from a `DataFeeds` instance.
- `next()` no longer resets automatically at the end of the backtest; call `feeds.reset()` explicitly.
- `trade_log` column `amount` was renamed to `quantity`.
- Performance is indexed by the feed's trading dates instead of an exchange calendar.
- `close` and `rebalance` charge `sell_commission` on sell legs instead of the buy commission.
- `Portfolio.buy(weights=...)` no longer silently normalises weights above 1; it raises `ValueError`.
- `buy/sell/close/rebalance` return a dictionary of fills.

### Removed

- `DataFeeds.get`, `DataFeeds.get_last`, cursor/index attributes, observer registration.
- `Broker.from_datafeeds`, `Broker.next`, `Broker.cursor`, `Broker.data`.
- `StateManager.from_datafeeds`, the date-based constructor, and `get_last_n_day`.
- `use_iterator` and the implicit end-of-loop cursor reset.

### Migration

See the “Upgrading from 0.x” section in [README.md](README.md).
