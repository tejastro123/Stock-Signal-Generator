import numpy as np
import pandas as pd
import pytest
from backtest import BacktestEngine
from transaction import PercentageFeeModel, FixedSlippageModel


def _make_price_data(n=60, start_price=100.0, signal_col=True):
    """Create synthetic OHLCV data with optional Signal column for backtest testing."""
    dates = pd.date_range("2026-01-01", periods=n)
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, n)
    prices = start_price * np.cumprod(1 + returns)

    df = pd.DataFrame({
        "Open": prices * 0.99,
        "High": prices * 1.01,
        "Low": prices * 0.98,
        "Close": prices,
        "Volume": [10000] * n,
    }, index=dates)

    if signal_col:
        # Generate simple buy/sell signals: buy at row 5, sell at row 30, buy at row 45
        df["Signal"] = 0
        df.iloc[5, df.columns.get_loc("Signal")] = 1
        df.iloc[30, df.columns.get_loc("Signal")] = -1
        df.iloc[45, df.columns.get_loc("Signal")] = 1

    return df


class TestBacktestEngineInit:
    def test_default_init(self):
        engine = BacktestEngine()
        assert engine.initial_capital == 10000.0
        assert engine.stop_loss == 0.0
        assert engine.take_profit == 0.0
        assert engine.weight_method == "equal_weight"

    def test_custom_init(self):
        fee = PercentageFeeModel(rate=0.01)
        slip = FixedSlippageModel(coef=0.005)
        engine = BacktestEngine(
            initial_capital=50000.0,
            fee_model=fee,
            slippage_model=slip,
            weight_method="risk_parity",
            stop_loss=0.05,
            take_profit=0.10,
        )
        assert engine.initial_capital == 50000.0
        assert engine.fee_model is fee
        assert engine.slippage_model is slip
        assert engine.weight_method == "risk_parity"
        assert engine.stop_loss == 0.05
        assert engine.take_profit == 0.10


class TestBacktestEngineRun:
    def test_empty_data_raises(self):
        from errors import BacktestRunError
        engine = BacktestEngine()
        with pytest.raises(BacktestRunError, match="No historical asset data"):
            engine.run({})

    def test_no_overlapping_dates(self):
        from errors import BacktestRunError
        engine = BacktestEngine()
        dates1 = pd.date_range("2026-01-01", periods=5)
        dates2 = pd.date_range("2026-06-01", periods=5)
        df1 = pd.DataFrame({"Close": [100]*5, "Signal": [0]*5}, index=dates1)
        df2 = pd.DataFrame({"Close": [200]*5, "Signal": [0]*5}, index=dates2)
        with pytest.raises(BacktestRunError, match="No overlapping date"):
            engine.run({"A": df1, "B": df2})

    def test_basic_single_asset_backtest(self):
        engine = BacktestEngine(initial_capital=10000.0)
        df = _make_price_data(n=60)
        result_df, trades, metrics = engine.run({"AAPL": df})

        assert "Strategy_Equity" in result_df.columns
        assert "BuyHold_Equity" in result_df.columns
        assert "Strategy_Return" in result_df.columns
        assert "Drawdown" in result_df.columns
        assert metrics["initial_capital"] == 10000.0
        assert metrics["final_value"] > 0
        assert isinstance(trades, list)

    def test_equity_starts_at_capital(self):
        engine = BacktestEngine(initial_capital=10000.0)
        df = _make_price_data(n=60)
        result_df, _, _ = engine.run({"AAPL": df})
        # First day equity should be initial capital (no holdings yet, just cash)
        assert result_df["Strategy_Equity"].iloc[0] == pytest.approx(10000.0)

    def test_multi_asset_backtest(self):
        engine = BacktestEngine(initial_capital=10000.0)
        dates = pd.date_range("2026-01-01", periods=60)
        np.random.seed(42)
        df_a = pd.DataFrame({
            "Close": 100 * np.cumprod(1 + np.random.normal(0, 0.01, 60)),
            "Signal": 0,
        }, index=dates)
        df_b = pd.DataFrame({
            "Close": 200 * np.cumprod(1 + np.random.normal(0, 0.01, 60)),
            "Signal": 0,
        }, index=dates)
        # Buy on day 5 for both
        df_a.iloc[5, df_a.columns.get_loc("Signal")] = 1
        df_b.iloc[5, df_b.columns.get_loc("Signal")] = 1

        result_df, trades, metrics = engine.run({"AAPL": df_a, "MSFT": df_b})
        assert metrics["initial_capital"] == 10000.0
        assert "Strategy_Equity" in result_df.columns

    def test_zero_fee_and_slippage(self):
        engine = BacktestEngine(
            initial_capital=10000.0,
            fee_model=PercentageFeeModel(0.0),
            slippage_model=FixedSlippageModel(0.0),
        )
        df = _make_price_data(n=60)
        result_df, _, metrics = engine.run({"AAPL": df})
        # With no fees and always-hold signal, equity should track buy & hold closely
        assert metrics["final_value"] > 0

    def test_with_fees_reduces_returns(self):
        df = _make_price_data(n=60)
        # Run without fees
        engine_free = BacktestEngine(
            initial_capital=10000.0,
            fee_model=PercentageFeeModel(0.0),
            slippage_model=FixedSlippageModel(0.0),
        )
        _, _, metrics_free = engine_free.run({"AAPL": df})

        # Run with high fees
        engine_costly = BacktestEngine(
            initial_capital=10000.0,
            fee_model=PercentageFeeModel(0.05),
            slippage_model=FixedSlippageModel(0.0),
        )
        _, _, metrics_costly = engine_costly.run({"AAPL": df})

        # Final value with fees should be less than or equal to free
        assert metrics_costly["final_value"] <= metrics_free["final_value"]

    def test_stop_loss_triggers(self):
        engine = BacktestEngine(
            initial_capital=10000.0,
            stop_loss=0.02,
            fee_model=PercentageFeeModel(0.0),
            slippage_model=FixedSlippageModel(0.0),
        )
        # Create data with a sharp drop after entry
        dates = pd.date_range("2026-01-01", periods=20)
        prices = [100.0]*5 + [100.0]*1 + [97.0]*1 + [96.0]*13  # drops 4% after entry
        df = pd.DataFrame({
            "Close": prices,
            "Signal": 0,
        }, index=dates)
        df.iloc[3, df.columns.get_loc("Signal")] = 1  # buy at row 3

        result_df, trades, _ = engine.run({"AAPL": df})
        # Should have a stop loss trade
        sl_trades = [t for t in trades if t.get("exit_reason") == "Stop Loss"]
        assert len(sl_trades) >= 1

    def test_take_profit_triggers(self):
        engine = BacktestEngine(
            initial_capital=10000.0,
            take_profit=0.03,
            fee_model=PercentageFeeModel(0.0),
            slippage_model=FixedSlippageModel(0.0),
        )
        # Create data with a sharp rise after entry
        dates = pd.date_range("2026-01-01", periods=20)
        prices = [100.0]*5 + [100.0]*1 + [104.0]*1 + [105.0]*13  # rises 4% after entry
        df = pd.DataFrame({
            "Close": prices,
            "Signal": 0,
        }, index=dates)
        df.iloc[3, df.columns.get_loc("Signal")] = 1  # buy at row 3

        result_df, trades, _ = engine.run({"AAPL": df})
        tp_trades = [t for t in trades if t.get("exit_reason") == "Take Profit"]
        assert len(tp_trades) >= 1

    def test_rolling_columns_present(self):
        engine = BacktestEngine(initial_capital=10000.0)
        df = _make_price_data(n=80)
        result_df, _, _ = engine.run({"AAPL": df})
        assert "Rolling_Sharpe" in result_df.columns
        assert "Rolling_Volatility" in result_df.columns
        assert "Rolling_Drawdown" in result_df.columns

    def test_metrics_structure(self):
        engine = BacktestEngine(initial_capital=10000.0)
        df = _make_price_data(n=60)
        _, _, metrics = engine.run({"AAPL": df})
        expected_keys = {
            "initial_capital", "final_value", "strategy_return", "buy_hold_return",
            "sharpe_ratio", "sortino_ratio", "max_drawdown", "calmar_ratio",
            "omega_ratio", "total_trades", "winning_trades", "win_rate",
            "avg_trade_pnl", "profit_factor", "max_consecutive_losses",
            "avg_win_loss_ratio", "var_95",
        }
        assert expected_keys.issubset(set(metrics.keys()))

    def test_risk_parity_weighting(self):
        engine = BacktestEngine(
            initial_capital=10000.0,
            weight_method="risk_parity",
        )
        dates = pd.date_range("2026-01-01", periods=60)
        np.random.seed(42)
        df_a = pd.DataFrame({
            "Close": 100 * np.cumprod(1 + np.random.normal(0, 0.01, 60)),
            "Signal": 0,
        }, index=dates)
        df_b = pd.DataFrame({
            "Close": 200 * np.cumprod(1 + np.random.normal(0, 0.01, 60)),
            "Signal": 0,
        }, index=dates)
        df_a.iloc[5, df_a.columns.get_loc("Signal")] = 1
        df_b.iloc[5, df_b.columns.get_loc("Signal")] = 1

        result_df, _, metrics = engine.run({"AAPL": df_a, "MSFT": df_b})
        assert metrics["final_value"] > 0

    def test_weekly_rebalance(self):
        engine = BacktestEngine(
            initial_capital=10000.0,
            rebalance_period="weekly",
        )
        df = _make_price_data(n=60)
        df["Signal"] = 1  # always buy
        result_df, _, metrics = engine.run({"AAPL": df})
        assert metrics["final_value"] > 0

    def test_monthly_rebalance(self):
        engine = BacktestEngine(
            initial_capital=10000.0,
            rebalance_period="monthly",
        )
        df = _make_price_data(n=60)
        df["Signal"] = 1  # always buy
        result_df, _, metrics = engine.run({"AAPL": df})
        assert metrics["final_value"] > 0
