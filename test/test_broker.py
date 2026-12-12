from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modern_backtrader import Broker, DataFeeds
from test.conftest import advance_to


class TestBroker:
    def test_constructor_requires_feeds(self, daily_frames):
        with pytest.raises(TypeError):
            Broker(daily_frames)

    def test_buy_multiple_symbols(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds)
        fills = broker.buy(["AAA", "BBB"], weights={"AAA": 0.5, "BBB": 0.5})

        assert set(fills) == {"AAA", "BBB"}
        assert set(broker.portfolio.holdings) == {"AAA", "BBB"}
        assert broker.portfolio.cash < broker.initial_cash
        assert list(broker.trade_log.columns) == ["date", "symbol", "at", "side", "price", "quantity"]
        assert set(broker.trade_log["side"]) == {"buy"}
        assert len(broker.trade_log) == 2

    def test_sell_and_close(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds)
        broker.buy(["AAA", "BBB"], weights={"AAA": 0.5, "BBB": 0.5})
        broker.sell(["AAA", "BBB"])
        assert broker.portfolio.holdings == {}

        broker.buy(["AAA"], weights={"AAA": 1.0})
        assert "AAA" in broker.portfolio.holdings
        broker.close()
        assert broker.portfolio.holdings == {}
        assert set(broker.trade_log["side"]) == {"buy", "sell", "close"}

    def test_rebalance_targets(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds, initial_cash=100_000)
        broker.rebalance({"AAA": 0.6, "BBB": 0.4})

        prices = {
            symbol: daily_feeds.price(symbol, "close", missing="session")
            for symbol in ("AAA", "BBB")
        }
        nav = broker.portfolio.nav(prices)
        weights = {
            symbol: broker.portfolio.holdings[symbol]["quantity"] * prices[symbol] / nav
            for symbol in ("AAA", "BBB")
        }
        assert weights["AAA"] == pytest.approx(0.6, abs=0.05)
        assert weights["BBB"] == pytest.approx(0.4, abs=0.05)
        assert broker.trade_log["side"].tolist() == ["buy", "buy"]

        broker.rebalance({"AAA": 0.5})
        assert "BBB" in broker.portfolio.holdings
        broker.rebalance({"AAA": 0.0, "BBB": 0.0})
        assert broker.portfolio.holdings == {}

    def test_rebalance_validates_weights(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds)
        with pytest.raises(ValueError):
            broker.rebalance({"AAA": 1.5})
        with pytest.raises(ValueError):
            broker.rebalance({"AAA": 0.7, "BBB": 0.7})

    def test_buy_weight_validation(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds)
        with pytest.raises(ValueError):
            broker.buy(["AAA"], weights={"AAA": 1.5})
        with pytest.raises(ValueError):
            broker.buy(["AAA", "BBB"], weights={"AAA": 0.5})

    def test_costs_apply_to_buy_and_sell(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds, commission=0.01, sell_commission=0.02, slippage=0.001)
        price = daily_feeds.price("AAA", "open")

        fill = broker.buy(["AAA"], weights={"AAA": 1.0})["AAA"]
        quantity = fill["quantity"]
        assert fill["price"] == pytest.approx(price * 1.001)
        assert quantity == int(100_000 / (price * 1.001 * 1.01) / 100) * 100
        assert broker.portfolio.cash == pytest.approx(
            100_000 - quantity * price * 1.001 * 1.01
        )

        sell = broker.sell(["AAA"])["AAA"]
        assert sell["price"] == pytest.approx(price * 0.999)
        assert broker.portfolio.cash == pytest.approx(
            100_000 - quantity * price * 1.001 * 1.01 + quantity * price * 0.999 * 0.98
        )

    def test_cost_overrides_apply_to_buy_and_sell(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds, commission=0.01, sell_commission=0.02, slippage=0.01)
        price = daily_feeds.price("AAA", "open")

        fill = broker.buy(
            ["AAA"], weights={"AAA": 1.0}, commission=0, slippage=0
        )["AAA"]
        assert fill["price"] == pytest.approx(price)
        assert broker.portfolio.cash == pytest.approx(100_000 - fill["quantity"] * price)

        sell = broker.sell(["AAA"], commission=0, slippage=0)["AAA"]
        assert sell["price"] == pytest.approx(price)
        assert broker.portfolio.cash == pytest.approx(100_000)

    def test_close_uses_side_specific_commissions(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        price = daily_feeds.price("AAA", "open")

        long_broker = Broker(daily_feeds)
        fill = long_broker.buy(
            ["AAA"], weights={"AAA": 1.0}, commission=0, slippage=0
        )["AAA"]
        long_broker.close(commission=0.01, sell_commission=0.02, slippage=0)
        assert long_broker.portfolio.cash == pytest.approx(
            100_000 - fill["quantity"] * price + fill["quantity"] * price * 0.98
        )

        short_broker = Broker(daily_feeds)
        short_broker.sell(["AAA"], quantities={"AAA": 100}, commission=0, slippage=0)
        short_broker.close(commission=0.01, sell_commission=0.02, slippage=0)
        assert short_broker.portfolio.cash == pytest.approx(100_000 - 100 * price * 0.01)

    def test_rebalance_uses_side_specific_commissions(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        price = daily_feeds.price("AAA", "open")

        broker = Broker(daily_feeds)
        fill = broker.buy(["AAA"], weights={"AAA": 1.0}, commission=0, slippage=0)["AAA"]
        broker.rebalance({"AAA": 0.0}, commission=0.01, sell_commission=0.02, slippage=0)
        assert broker.portfolio.holdings == {}
        assert broker.portfolio.cash == pytest.approx(
            100_000 - fill["quantity"] * price + fill["quantity"] * price * 0.98
        )

        buyer = Broker(daily_feeds)
        buyer.rebalance({"AAA": 1.0}, commission=0.01, sell_commission=0.02, slippage=0)
        expected_quantity = int(100_000 / (price * 1.01) / 100) * 100
        assert buyer.portfolio.holdings["AAA"]["quantity"] == expected_quantity
        assert buyer.portfolio.cash == pytest.approx(
            100_000 - expected_quantity * price * 1.01
        )

    def test_rejects_invalid_costs(self, daily_feeds, daily_dates):
        with pytest.raises(ValueError):
            Broker(daily_feeds, commission=-0.1)
        with pytest.raises(ValueError):
            Broker(daily_feeds, sell_commission=1.0)
        with pytest.raises(ValueError):
            Broker(daily_feeds, slippage=float("nan"))

        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds)
        with pytest.raises(ValueError):
            broker.buy(["AAA"], weights={"AAA": 1.0}, commission=1.0)
        assert broker.portfolio.holdings == {}

    def test_reset_keeps_costs(self, daily_feeds):
        broker = Broker(daily_feeds, commission=0.001, sell_commission=0.002, slippage=0.004)
        broker.reset()
        assert broker.commission == pytest.approx(0.001)
        assert broker.sell_commission == pytest.approx(0.002)
        assert broker.slippage == pytest.approx(0.004)

    def test_suspension_is_skipped(self, daily_frames, daily_dates):
        frames = {key: value.copy() for key, value in daily_frames.items()}
        frames["BBB"] = frames["BBB"].drop(daily_dates[12])
        feeds = DataFeeds(frames, backtest_start=daily_dates[10], backtest_end=daily_dates[30])
        advance_to(feeds, daily_dates[12])
        broker = Broker(feeds)
        fills = broker.buy(["AAA", "BBB"], weights={"AAA": 0.5, "BBB": 0.5})

        assert "AAA" in fills
        assert "BBB" not in fills
        assert "BBB" not in broker.portfolio.holdings

    def test_performance(self, daily_feeds, daily_dates):
        broker = Broker(daily_feeds)
        target = daily_dates[40]
        while daily_feeds.next():
            if daily_feeds.now == target:
                broker.buy(["AAA", "BBB"], weights={"AAA": 0.5, "BBB": 0.5})

        performance = broker.analyse_performance()
        pd.testing.assert_index_equal(performance.index, daily_feeds.trading_dates)
        assert performance["nav"].iloc[0] == pytest.approx(broker.initial_cash)
        assert np.isfinite(performance["nav"]).all()
        assert len(performance) == len(daily_feeds.trading_dates)
        assert hasattr(performance["position"].iloc[-1], "cash")

    def test_performance_without_trades(self, daily_feeds):
        while daily_feeds.next():
            pass
        broker = Broker(daily_feeds)
        performance = broker.analyse_performance()
        assert (performance["nav"] == broker.initial_cash).all()

    def test_reset(self, daily_feeds, daily_dates):
        advance_to(daily_feeds, daily_dates[10])
        broker = Broker(daily_feeds)
        broker.buy(["AAA"], weights={"AAA": 1.0})
        broker.reset()
        assert broker.portfolio.holdings == {}
        assert broker.portfolio.cash == broker.initial_cash
        assert broker.trade_log.empty
        assert broker.portfolio_log.empty
        assert broker.performance is None

    def test_valuation_uses_current_bar(self, minute_feeds):
        advance_to(minute_feeds, "2024-01-02 10:00:00")
        broker = Broker(minute_feeds)
        broker.buy(["AAA"], weights={"AAA": 1.0})
        prices = broker._valuation_prices(["AAA"], "open")
        assert prices["AAA"] == pytest.approx(minute_feeds.price("AAA", "open"))
        session_close = minute_feeds.price(
            "AAA", "close", date="2024-01-02 10:00:00", missing="session"
        )
        assert session_close == pytest.approx(
            minute_feeds.history("close")["AAA"].loc["2024-01-02 15:00:00"]
        )

    def test_minute_broker(self, minute_feeds):
        advance_to(minute_feeds, "2024-01-02 09:36:00")
        broker = Broker(minute_feeds)
        fills = broker.buy(["AAA"], weights={"AAA": 1.0})
        assert "AAA" in fills
        assert broker.trade_log["date"].iloc[0] == pd.Timestamp("2024-01-02 09:36:00")
        while minute_feeds.next():
            pass
        performance = broker.analyse_performance()
        assert len(performance) == 3
        assert performance.index[0] == pd.Timestamp("2024-01-02")
