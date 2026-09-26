from modern_backtrader.broker import Broker
from test.conftest import BACKTEST_START, BACKTEST_END


class TestBroker:
    def test_initial_state(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END)
        assert broker.portfolio.cash == 100000
        assert broker.portfolio.holdings == {}
        assert broker.trade_log.empty
        assert len(broker.portfolio_log) == 1

    def test_next_moves_cursor(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END, step=1)
        start_idx = broker.start_idx
        assert broker.cursor == start_idx
        assert broker.next() is True
        assert broker.cursor == start_idx + 1

    def test_buy_creates_long_position(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END)
        symbol = sample_data['ts_code'].unique()[0]
        broker.next()
        broker.buy([symbol], at='open')
        assert symbol in broker.portfolio.holdings
        assert broker.portfolio.holdings[symbol]['quantity'] > 0
        assert broker.portfolio.cash < 100000

    def test_sell_clears_long_position(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END)
        symbol = sample_data['ts_code'].unique()[0]
        broker.next()
        broker.buy([symbol], at='open')
        broker.next()
        broker.sell([symbol], at='open')
        assert symbol not in broker.portfolio.holdings
        assert broker.portfolio.cash > 0

    def test_sell_short_creates_negative_position(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END)
        symbol = sample_data['ts_code'].unique()[0]
        broker.next()
        broker.sell([symbol], at='open', quantities={symbol: 100})
        assert broker.portfolio.holdings[symbol]['quantity'] == -100
        assert broker.portfolio.cash > 100000

    def test_close_clears_long_position(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END)
        symbol = sample_data['ts_code'].unique()[0]
        broker.next()
        broker.buy([symbol], at='open')
        broker.next()
        broker.close(at='open')
        assert broker.portfolio.holdings == {}
        assert len(broker.trade_log) > 0

    def test_close_clears_short_position(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END)
        symbol = sample_data['ts_code'].unique()[0]
        broker.next()
        broker.sell([symbol], at='open', quantities={symbol: 100})
        broker.next()
        broker.close(at='open')
        assert broker.portfolio.holdings == {}
        assert len(broker.trade_log) > 0

    def test_reset_log_clears_trade_log(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END)
        broker.next()
        symbol = sample_data['ts_code'].unique()[0]
        broker.buy([symbol], at='open')
        assert not broker.trade_log.empty
        broker.reset_log()
        assert broker.trade_log.empty
        assert len(broker.portfolio_log) == 1

    def test_performance_after_iteration(self, sample_data):
        broker = Broker(sample_data, BACKTEST_START, BACKTEST_END)
        while broker.next():
            pass
        assert broker.performance is not None
        assert 'nav' in broker.performance.columns