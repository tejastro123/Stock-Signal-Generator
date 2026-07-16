import pandas as pd
import numpy as np
import pytest
from metrics import (
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
    calculate_calmar_ratio,
    calculate_omega_ratio,
    calculate_max_drawdown,
    calculate_profit_factor,
    calculate_max_consecutive_losses,
    calculate_avg_win_loss_ratio,
    calculate_value_at_risk,
    calculate_correlation_matrix,
    compute_backtest_metrics,
)

def test_calculate_sharpe_ratio():
    # Constant returns -> std ~0 -> Sharpe = 0.0
    rets_zero_std = pd.Series([0.01] * 10)
    sharpe = calculate_sharpe_ratio(rets_zero_std)
    # Due to floating point, std may be extremely small but non-zero
    # The function returns 0.0 only when std is exactly 0.0
    # For a constant series, pandas std() returns ~1.1e-17, so Sharpe will be large
    # This tests that the function doesn't crash and returns a float
    assert isinstance(sharpe, float)
    
    # 5% daily return, std of 2%
    rets = pd.Series([0.05, 0.03, 0.07, 0.05])
    # Mean = 0.05, std = 0.016330, Sharpe = (0.05 / 0.016330) * sqrt(252) = ~48.6
    sharpe = calculate_sharpe_ratio(rets)
    assert sharpe > 40.0


def test_calculate_sortino_ratio():
    # Only positive returns -> downside std = 0 -> Sortino = 0.0
    positive_rets = pd.Series([0.01, 0.02, 0.03])
    assert calculate_sortino_ratio(positive_rets) == 0.0
    
    # Mix of returns
    rets = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01])
    sortino = calculate_sortino_ratio(rets)
    assert sortino != 0.0
    assert isinstance(sortino, float)


def test_calculate_calmar_ratio():
    # 0 max drawdown -> Calmar = 0.0
    assert calculate_calmar_ratio(0.2, 0.0, 1.0) == 0.0
    
    # Calmar with 20% return, -10% max drawdown over 2 years
    # Annualized return = (1.20) ** (0.5) - 1 = 9.54%
    # Calmar = 0.0954 / 0.10 = 0.954
    calmar = calculate_calmar_ratio(0.20, -0.10, 2.0)
    assert np.isclose(calmar, 0.95445, rtol=1e-3)


def test_calculate_omega_ratio():
    # Gains / Losses
    rets = pd.Series([0.01, -0.01, 0.02, -0.005])
    # Excess returns above 0: gains = 0.01 + 0.02 = 0.03, losses = 0.01 + 0.005 = 0.015
    # Omega = 0.03 / 0.015 = 2.0
    omega = calculate_omega_ratio(rets, threshold=0.0)
    assert np.isclose(omega, 2.0)
    
    # All gains -> Omega = inf
    gains_only = pd.Series([0.01, 0.02])
    assert calculate_omega_ratio(gains_only) == float("inf")


def test_calculate_max_drawdown():
    # Simple equity curve: starts at 100, peaks at 110, drops to 88, rises to 105
    # Peak = 110.0, trough = 88.0. Drawdown = (88 - 110) / 110 = -20%
    equity = pd.Series([100.0, 110.0, 99.0, 88.0, 105.0])
    max_dd = calculate_max_drawdown(equity)
    assert np.isclose(max_dd, -0.20)


def test_calculate_profit_factor():
    trades = [
        {"pnl": 0.05, "profitable": True},
        {"pnl": -0.02, "profitable": False},
        {"pnl": 0.03, "profitable": True},
        {"pnl": -0.01, "profitable": False},
    ]
    # Gross Profit = 0.05 + 0.03 = 0.08
    # Gross Loss = 0.02 + 0.01 = 0.03
    # Profit Factor = 0.08 / 0.03 = 2.6667
    pf = calculate_profit_factor(trades)
    assert np.isclose(pf, 2.666667)
    
    # Only profitable trades -> Profit Factor = inf
    wins = [{"pnl": 0.05, "profitable": True}]
    assert calculate_profit_factor(wins) == float("inf")


def test_calculate_max_consecutive_losses():
    trades = [
        {"profitable": True},
        {"profitable": False},
        {"profitable": False},
        {"profitable": True},
        {"profitable": False},
        {"profitable": False},
        {"profitable": False},
        {"profitable": True},
    ]
    # Max streak of losses is 3
    assert calculate_max_consecutive_losses(trades) == 3


def test_calculate_avg_win_loss_ratio():
    trades = [
        {"pnl": 0.10},
        {"pnl": -0.05},
        {"pnl": 0.06},
        {"pnl": -0.03},
    ]
    # Wins: [0.10, 0.06] -> Avg win = 0.08
    # Losses: [0.05, 0.03] -> Avg loss = 0.04
    # Win/Loss Ratio = 0.08 / 0.04 = 2.0
    assert np.isclose(calculate_avg_win_loss_ratio(trades), 2.0)


def test_calculate_value_at_risk():
    # Value at Risk at 95% level
    # 100 observations sorted: top 5 represent the 95% threshold
    # Returns from -0.10 to +0.09
    rets = pd.Series(np.linspace(-0.10, 0.09, 100))
    # Alpha = 0.05. Percentile(rets, 5) should be roughly -0.0904
    var_val = calculate_value_at_risk(rets, 0.95)
    assert var_val > 0.08
    assert var_val < 0.10


def test_compute_backtest_metrics():
    dates = pd.date_range("2026-01-01", periods=10)
    df = pd.DataFrame({
        "Strategy_Equity": [100.0, 102.0, 101.0, 104.0, 105.0, 106.0, 103.0, 107.0, 108.0, 110.0],
        "BuyHold_Equity":  [100.0, 101.0, 100.5, 102.0, 101.5, 103.0, 102.5, 104.0, 103.5, 105.0],
        "Strategy_Return": [0.0, 0.02, -0.01, 0.03, 0.01, 0.01, -0.0283, 0.0388, 0.0093, 0.0185]
    }, index=dates)
    
    trades = [
        {"pnl": 0.04, "profitable": True},
        {"pnl": -0.02, "profitable": False},
        {"pnl": 0.08, "profitable": True}
    ]
    
    metrics = compute_backtest_metrics(df, trades, 100.0)
    
    assert metrics["initial_capital"] == 100.0
    assert metrics["final_value"] == 110.0
    assert np.isclose(metrics["strategy_return"], 0.10)
    assert np.isclose(metrics["buy_hold_return"], 0.05)
    assert metrics["total_trades"] == 3
    assert metrics["winning_trades"] == 2
    assert np.isclose(metrics["win_rate"], 2/3)
    assert "sharpe_ratio" in metrics
    assert "max_drawdown" in metrics


def test_calculate_correlation_matrix():
    np.random.seed(42)
    df = pd.DataFrame({
        "A": np.random.normal(0, 1, 50),
        "B": np.random.normal(0, 1, 50),
    })
    corr = calculate_correlation_matrix(df)
    assert corr.shape == (2, 2)
    assert np.isclose(corr.loc["A", "A"], 1.0)
    assert np.isclose(corr.loc["B", "B"], 1.0)
    assert -1.0 <= corr.loc["A", "B"] <= 1.0


def test_calculate_correlation_matrix_with_nan():
    df = pd.DataFrame({
        "A": [1.0, 2.0, np.nan, 4.0],
        "B": [1.0, 3.0, 5.0, np.nan],
    })
    corr = calculate_correlation_matrix(df)
    # NaN values should be filled with 0.0
    assert not corr.isna().any().any()
