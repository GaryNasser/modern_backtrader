import pytest
from modern_backtrader.broker import Portfolio


class TestPortfolio:
    def test_initial_state(self):
        p = Portfolio(initial_cash=100000)
        assert p.cash == 100000
        assert p.holdings == {}
        assert p.symbols == []

    def test_buy_stock_long(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0}

        logs = p.buy(['AAPL'], prices)

        assert 'AAPL' in logs
        assert p.holdings['AAPL']['quantity'] > 0
        assert p.holdings['AAPL']['quantity'] % 100 == 0
        assert p.cash < 100000
        assert p.holdings['AAPL']['avg_cost'] > 0

    def test_sell_all_long_position(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0}

        p.buy(['AAPL'], prices)
        cash_after_buy = p.cash
        assert 'AAPL' in p.holdings

        logs = p.sell(['AAPL'], prices)
        assert 'AAPL' in logs
        assert 'AAPL' not in p.holdings
        assert p.cash > cash_after_buy
        assert p.cash < 100000

    def test_sell_short_position(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0}

        logs = p.sell(['AAPL'], prices, quantities={'AAPL': 100})

        assert 'AAPL' in logs
        assert p.holdings['AAPL']['quantity'] == -100
        assert p.cash > 100000

    def test_buy_cover_short_position(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0}

        p.sell(['AAPL'], prices, quantities={'AAPL': 100})
        assert p.holdings['AAPL']['quantity'] == -100
        cash_after_short = p.cash

        adjusted_price = prices['AAPL'] * (1 + 0.003)
        p._transact('AAPL', 100, adjusted_price, 0.0003)

        assert 'AAPL' not in p.holdings
        assert p.cash < cash_after_short

    def test_close_clears_long_and_short_positions(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0, 'MSFT': 20.0}

        p.buy(['AAPL'], prices, weights={'AAPL': 0.5})
        p.sell(['MSFT'], prices, quantities={'MSFT': 100})

        assert 'AAPL' in p.holdings
        assert p.holdings['MSFT']['quantity'] == -100

        logs = p.close(prices)
        assert 'AAPL' in logs
        assert 'MSFT' in logs
        assert p.holdings == {}

    def test_leverage_limit_blocks_aggressive_short(self):
        p = Portfolio(initial_cash=100000, short_leverage=0.1)
        prices = {'AAPL': 100.0}

        logs = p.sell(['AAPL'], prices, quantities={'AAPL': 200})
        assert logs == {}
        assert 'AAPL' not in p.holdings

    def test_auto_short_allocation(self):
        p = Portfolio(initial_cash=100000, short_leverage=2.0)
        prices = {'AAPL': 100.0}

        logs = p.sell(['AAPL'], prices)

        assert 'AAPL' in logs
        qty = p.holdings['AAPL']['quantity']
        assert qty < 0
        short_value = abs(qty) * 100 * (1 - 0.003)
        assert short_value <= 200000

    def test_cash_breakeven_after_short_cover(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0}

        p.sell(['AAPL'], prices, quantities={'AAPL': 100})

        adjusted_price_buy = prices['AAPL'] * (1 + 0.003)
        p._transact('AAPL', 100, adjusted_price_buy, 0.0003)

        assert 'AAPL' not in p.holdings
        assert p.cash == pytest.approx(100000, abs=10)

    def test_weights_over_one_raise(self):
        p = Portfolio(initial_cash=100000)
        with pytest.raises(ValueError):
            p.buy(['AAPL'], {'AAPL': 10.0}, weights={'AAPL': 1.5})

    def test_weights_keys_must_match(self):
        p = Portfolio(initial_cash=100000)
        with pytest.raises(ValueError):
            p.buy(['AAPL', 'MSFT'], {'AAPL': 10.0, 'MSFT': 20.0}, weights={'AAPL': 0.5})

    def test_lot_size(self):
        p = Portfolio(initial_cash=100000, lot_size=10)
        p.buy(['AAPL'], {'AAPL': 10.0})
        assert p.holdings['AAPL']['quantity'] % 10 == 0

    def test_nav(self):
        p = Portfolio(initial_cash=100000)
        assert p.nav({'AAPL': 10.0}) == 100000
        p.buy(['AAPL'], {'AAPL': 10.0})
        quantity = p.holdings['AAPL']['quantity']
        assert p.nav({'AAPL': 10.0}) == pytest.approx(p.cash + quantity * 10.0)

    def test_rebalance(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0, 'MSFT': 20.0}
        p.buy(['AAPL'], prices, weights={'AAPL': 1.0})

        logs = p.rebalance({'AAPL': 0.5, 'MSFT': 0.5}, prices)
        assert set(logs) == {'AAPL', 'MSFT'}
        nav = p.nav(prices)
        weights = {
            symbol: p.holdings[symbol]['quantity'] * prices[symbol] / nav
            for symbol in ('AAPL', 'MSFT')
        }
        assert weights['AAPL'] == pytest.approx(0.5, abs=0.05)
        assert weights['MSFT'] == pytest.approx(0.5, abs=0.05)

        p.rebalance({'AAPL': 0.0, 'MSFT': 0.0}, prices)
        assert p.holdings == {}

    def test_close_uses_sell_commission(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0}
        p.buy(['AAPL'], prices, commission=0, slippage=0)
        qty = p.holdings['AAPL']['quantity']

        p.close(prices, commission=0, slippage=0, sell_commission=0.01)

        assert p.cash == pytest.approx(100000 - qty * 10 + qty * 10 * 0.99)

    def test_rebalance_uses_sell_commission(self):
        p = Portfolio(initial_cash=100000)
        prices = {'AAPL': 10.0}
        p.buy(['AAPL'], prices, commission=0, slippage=0)
        qty = p.holdings['AAPL']['quantity']

        p.rebalance(
            {'AAPL': 0.0}, prices, commission=0, sell_commission=0.01, slippage=0
        )

        assert p.holdings == {}
        assert p.cash == pytest.approx(100000 - qty * 10 + qty * 10 * 0.99)
