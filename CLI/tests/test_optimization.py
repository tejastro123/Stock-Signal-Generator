import numpy as np
import pandas as pd
import pytest
from config import StrategyConfig
from optimization import get_parameter_grid, GridSearchOptimizer, WalkForwardValidator
from backtest import BacktestEngine


def _make_backtest_data(n=200, start_price=100.0):
    """Create synthetic price data with indicators pre-computed."""
    dates = pd.date_range("2026-01-01", periods=n)
    np.random.seed(42)
    prices = start_price * np.cumprod(1 + np.random.normal(0.0005, 0.015, n))
    df = pd.DataFrame({
        "Open": prices * 0.99,
        "High": prices * 1.01,
        "Low": prices * 0.98,
        "Close": prices,
        "Volume": [10000] * n,
    }, index=dates)
    return df


def _make_indicator_data(n=200):
    """Create data with indicator columns already computed (for strategy use)."""
    df = _make_backtest_data(n)
    # Add indicator columns that strategies expect
    df["SMA_short"] = df["Close"].rolling(10).mean()
    df["SMA_long"] = df["Close"].rolling(30).mean()
    df["EMA_short"] = df["Close"].ewm(span=10).mean()
    df["EMA_long"] = df["Close"].ewm(span=30).mean()
    df["RSI"] = 50.0  # neutral
    df["MACD"] = df["Close"].ewm(span=12).mean() - df["Close"].ewm(span=26).mean()
    df["MACD_Signal"] = df["MACD"].ewm(span=9).mean()
    df["BB_Lower"] = df["Close"].rolling(20).mean() - 2 * df["Close"].rolling(20).std()
    df["BB_Upper"] = df["Close"].rolling(20).mean() + 2 * df["Close"].rolling(20).std()
    df["Signal"] = 0
    return df


class TestGetParameterGrid:
    def test_sma_crossover(self):
        grid = get_parameter_grid("sma_crossover")
        assert "short_window" in grid
        assert "long_window" in grid
        assert len(grid["short_window"]) == 3

    def test_ema_crossover(self):
        grid = get_parameter_grid("ema_crossover")
        assert "short_window" in grid

    def test_rsi(self):
        grid = get_parameter_grid("rsi")
        assert "rsi_window" in grid
        assert "rsi_lower" in grid
        assert "rsi_upper" in grid

    def test_macd(self):
        grid = get_parameter_grid("macd")
        assert "macd_fast" in grid
        assert "macd_slow" in grid

    def test_bollinger_bands(self):
        grid = get_parameter_grid("bollinger_bands")
        assert "bb_window" in grid
        assert "bb_std" in grid

    def test_mean_reversion(self):
        grid = get_parameter_grid("mean_reversion")
        assert "mr_window" in grid
        assert "mr_threshold" in grid

    def test_momentum(self):
        grid = get_parameter_grid("momentum")
        assert "mom_window" in grid

    def test_unknown_strategy_returns_empty(self):
        grid = get_parameter_grid("unknown_strategy")
        assert grid == {}

    def test_case_insensitive(self):
        grid = get_parameter_grid("SMA_CROSSOVER")
        assert "short_window" in grid


class TestGridSearchOptimizer:
    def _make_engine_factory(self):
        def factory(cfg):
            return BacktestEngine(
                initial_capital=cfg.initial_capital,
                fee_model=None,
                slippage_model=None,
            )
        return factory

    def test_optimize_sma(self):
        df = _make_indicator_data(200)
        data_dict = {"TEST": df}
        config = StrategyConfig(strategy_type="sma_crossover")
        factory = self._make_engine_factory()

        optimizer = GridSearchOptimizer(
            data_provider=None,
            backtest_engine_factory=factory,
            opt_metric="sharpe_ratio",
        )

        best_params, best_metrics = optimizer.optimize(config, data_dict)
        # Should find some best params
        assert isinstance(best_params, dict)
        if best_params:  # may be empty if all combos invalid
            assert "short_window" in best_params or "long_window" in best_params

    def test_optimize_unknown_strategy(self):
        config = StrategyConfig(strategy_type="unknown")
        optimizer = GridSearchOptimizer(
            data_provider=None,
            backtest_engine_factory=lambda cfg: BacktestEngine(),
            opt_metric="sharpe_ratio",
        )
        best_params, best_metrics = optimizer.optimize(config, {})
        assert best_params == {}
        assert best_metrics == {}

    def test_skips_invalid_short_long(self):
        df = _make_indicator_data(200)
        config = StrategyConfig(strategy_type="sma_crossover")
        factory = lambda cfg: BacktestEngine()

        optimizer = GridSearchOptimizer(
            data_provider=None,
            backtest_engine_factory=factory,
            opt_metric="sharpe_ratio",
        )

        # The grid contains short_window >= long_window combos that should be skipped
        # We just verify it doesn't crash
        best_params, _ = optimizer.optimize(config, {"TEST": df})
        assert isinstance(best_params, dict)


class TestWalkForwardValidator:
    def test_insufficient_data_raises(self):
        # Less than 100 overlapping periods
        dates = pd.date_range("2026-01-01", periods=30)
        df = pd.DataFrame({"Close": range(30)}, index=dates)
        data_dict = {"TEST": df}
        config = StrategyConfig(strategy_type="sma_crossover")

        optimizer = GridSearchOptimizer(
            data_provider=None,
            backtest_engine_factory=lambda cfg: BacktestEngine(),
            opt_metric="sharpe_ratio",
        )
        validator = WalkForwardValidator(optimizer, folds=3)

        with pytest.raises(ValueError, match="Insufficient common"):
            validator.validate(config, data_dict)

    def test_basic_walk_forward(self):
        df = _make_indicator_data(300)
        data_dict = {"TEST": df}
        config = StrategyConfig(strategy_type="sma_crossover")

        optimizer = GridSearchOptimizer(
            data_provider=None,
            backtest_engine_factory=lambda cfg: BacktestEngine(),
            opt_metric="sharpe_ratio",
        )
        validator = WalkForwardValidator(optimizer, folds=2, train_ratio=0.7)

        result_df, metrics = validator.validate(config, data_dict)
        assert "Strategy_Equity" in result_df.columns
        assert "sharpe_ratio" in metrics
        assert metrics["initial_capital"] == 10000.0
