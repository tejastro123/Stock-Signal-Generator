import pytest
from config import StrategyConfig
from datetime import datetime


class TestStrategyConfig:
    def test_defaults(self):
        cfg = StrategyConfig()
        assert cfg.symbol == "AAPL"
        assert cfg.symbols == ["AAPL"]
        assert cfg.strategy_type == "sma_crossover"
        assert cfg.initial_capital == 10000.0
        assert cfg.short_window == 20
        assert cfg.long_window == 50

    def test_symbol_sync_from_symbol(self):
        cfg = StrategyConfig(symbol="MSFT")
        assert cfg.symbols == ["MSFT"]
        assert cfg.symbol == "MSFT"

    def test_symbol_sync_from_symbols(self):
        cfg = StrategyConfig(symbols=["GOOG", "META"])
        assert cfg.symbol == "GOOG"

    def test_custom_fields(self):
        cfg = StrategyConfig(
            strategy_type="rsi",
            rsi_window=10,
            rsi_lower=25.0,
            rsi_upper=75.0,
            initial_capital=50000.0,
        )
        assert cfg.strategy_type == "rsi"
        assert cfg.rsi_window == 10
        assert cfg.initial_capital == 50000.0

    def test_end_date_is_today(self):
        cfg = StrategyConfig()
        assert cfg.end_date == datetime.today().strftime("%Y-%m-%d")

    def test_optimization_defaults(self):
        cfg = StrategyConfig()
        assert cfg.optimize is False
        assert cfg.walk_forward is False
        assert cfg.monte_carlo_runs == 0
        assert cfg.opt_metric == "sharpe_ratio"

    def test_fee_and_slippage_defaults(self):
        cfg = StrategyConfig()
        assert cfg.fee_type == "percentage"
        assert cfg.fee_value == 0.001
        assert cfg.slippage_type == "fixed"
        assert cfg.slippage_coef == 0.0

    def test_stop_loss_take_profit_defaults(self):
        cfg = StrategyConfig()
        assert cfg.stop_loss == 0.0
        assert cfg.take_profit == 0.0
