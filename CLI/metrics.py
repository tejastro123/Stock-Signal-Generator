"""Performance metrics calculations for trading strategies."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd


def calculate_sharpe_ratio(
    daily_returns: pd.Series, annualization_factor: float = 252.0
) -> float:
    """Calculates the annualized Sharpe Ratio of a returns series.

    Assumes a risk-free rate of 0%.

    Args:
        daily_returns: Series of daily percentage returns.
        annualization_factor: Number of trading days in a year (default 252).

    Returns:
        Annualized Sharpe Ratio. Returns 0.0 if standard deviation is 0.
    """
    std = daily_returns.std()
    if std == 0.0 or pd.isna(std):
        return 0.0
    return float((daily_returns.mean() / std) * np.sqrt(annualization_factor))


def calculate_sortino_ratio(
    daily_returns: pd.Series, annualization_factor: float = 252.0
) -> float:
    """Calculates the annualized Sortino Ratio of a returns series.

    Downside risk is calculated using only negative returns.

    Args:
        daily_returns: Series of daily percentage returns.
        annualization_factor: Annualization factor (default 252).

    Returns:
        Annualized Sortino Ratio.
    """
    downside_returns = daily_returns[daily_returns < 0]
    downside_std = downside_returns.std()
    if downside_std == 0.0 or pd.isna(downside_std) or len(downside_returns) == 0:
        return 0.0
    return float((daily_returns.mean() / downside_std) * np.sqrt(annualization_factor))


def calculate_calmar_ratio(
    strategy_return: float, max_drawdown: float, years: float
) -> float:
    """Calculates the Calmar Ratio.

    Args:
        strategy_return: Cumulative return of the strategy.
        max_drawdown: Maximum drawdown (negative float).
        years: Total duration of backtest in years.

    Returns:
        Calmar Ratio.
    """
    if max_drawdown == 0.0 or pd.isna(max_drawdown):
        return 0.0
    # Annualized return
    annualized_return = (1.0 + strategy_return) ** (1.0 / max(years, 0.01)) - 1.0
    return float(annualized_return / abs(max_drawdown))


def calculate_omega_ratio(
    daily_returns: pd.Series, threshold: float = 0.0
) -> float:
    """Calculates the Omega Ratio relative to a daily return threshold.

    Args:
        daily_returns: Series of daily percentage returns.
        threshold: Daily return threshold (default 0%).

    Returns:
        Omega Ratio.
    """
    excess_returns = daily_returns - threshold
    gains = excess_returns[excess_returns > 0].sum()
    losses = excess_returns[excess_returns < 0].abs().sum()
    if losses == 0.0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """Calculates the maximum peak-to-trough drawdown of an equity curve.

    Args:
        equity_curve: Series of portfolio value over time.

    Returns:
        Maximum drawdown as a float (negative or zero).
    """
    if equity_curve.empty:
        return 0.0
    peak = equity_curve.cummax()
    drawdowns = (equity_curve - peak) / peak
    return float(drawdowns.min())


def calculate_profit_factor(trades: List[Dict[str, Any]]) -> float:
    """Calculates the Profit Factor of a series of trades.

    Profit Factor = Gross Profit / Gross Loss.

    Args:
        trades: List of trade dictionaries.

    Returns:
        Profit factor (float). Returns float('inf') if gross loss is 0.
    """
    gross_profit = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = sum(abs(t["pnl"]) for t in trades if t["pnl"] < 0)
    if gross_loss == 0.0:
        return float("inf") if gross_profit > 0 else 0.0
    return float(gross_profit / gross_loss)


def calculate_max_consecutive_losses(trades: List[Dict[str, Any]]) -> int:
    """Finds the maximum number of consecutive unprofitable trades.

    Args:
        trades: List of trade dictionaries.

    Returns:
        Maximum consecutive losses count.
    """
    max_streak = 0
    current_streak = 0
    for t in trades:
        if not t["profitable"]:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0
    return max_streak


def calculate_avg_win_loss_ratio(trades: List[Dict[str, Any]]) -> float:
    """Calculates the ratio of average win P&L to average loss P&L.

    Args:
        trades: List of trade dictionaries.

    Returns:
        Win/Loss ratio (float).
    """
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [abs(t["pnl"]) for t in trades if t["pnl"] < 0]

    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = np.mean(losses) if losses else 0.0

    if avg_loss == 0.0:
        return float("inf") if avg_win > 0 else 0.0
    return float(avg_win / avg_loss)


def calculate_value_at_risk(
    daily_returns: pd.Series, confidence_level: float = 0.95
) -> float:
    """Calculates the daily Value at Risk (VaR) using historical percentile method.

    Args:
        daily_returns: Series of daily percentage returns.
        confidence_level: Level of confidence (e.g. 0.95 or 0.99).

    Returns:
        Historical VaR value (absolute float representation of loss percentage).
    """
    if daily_returns.empty:
        return 0.0
    alpha = 1.0 - confidence_level
    return float(-np.percentile(daily_returns, alpha * 100))


def calculate_correlation_matrix(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Computes the correlation matrix between different assets daily returns.

    Args:
        asset_returns: DataFrame where columns represent assets daily returns.

    Returns:
        DataFrame representing the correlation matrix.
    """
    return asset_returns.corr().fillna(0.0)


def compute_backtest_metrics(
    df: pd.DataFrame,
    trades: List[Dict[str, Any]],
    initial_capital: float,
) -> Dict[str, Any]:
    """Computes all summary performance metrics from the backtest results.

    Args:
        df: DataFrame containing backtest equity curves ('Strategy_Equity',
          'BuyHold_Equity') and strategy returns ('Strategy_Return').
        trades: List of recorded trade dictionaries.
        initial_capital: Starting investment amount.

    Returns:
        Dictionary of key performance metrics.
    """
    final_strat_value = float(df["Strategy_Equity"].iloc[-1])
    final_bh_value = float(df["BuyHold_Equity"].iloc[-1])

    strat_total_return = (final_strat_value - initial_capital) / initial_capital
    bh_total_return = (final_bh_value - initial_capital) / initial_capital

    # Time period in years
    days = len(df)
    years = days / 252.0

    # Basic stats
    sharpe = calculate_sharpe_ratio(df["Strategy_Return"])
    sortino = calculate_sortino_ratio(df["Strategy_Return"])
    max_dd = calculate_max_drawdown(df["Strategy_Equity"])
    calmar = calculate_calmar_ratio(strat_total_return, max_dd, years)
    omega = calculate_omega_ratio(df["Strategy_Return"])

    # Trade stats
    total_trades = len(trades)
    winning_trades = sum(1 for t in trades if t["profitable"])
    win_rate = (winning_trades / total_trades) if total_trades > 0 else 0.0
    avg_pnl = (
        float(np.mean([t["pnl"] for t in trades])) if total_trades > 0 else 0.0
    )
    profit_factor = calculate_profit_factor(trades)
    max_streak_losses = calculate_max_consecutive_losses(trades)
    avg_win_loss = calculate_avg_win_loss_ratio(trades)

    # VaR
    var_95 = calculate_value_at_risk(df["Strategy_Return"], 0.95)

    return {
        "initial_capital": initial_capital,
        "final_value": final_strat_value,
        "strategy_return": strat_total_return,
        "buy_hold_return": bh_total_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "omega_ratio": omega,
        "total_trades": total_trades,
        "winning_trades": winning_trades,
        "win_rate": win_rate,
        "avg_trade_pnl": avg_pnl,
        "profit_factor": profit_factor,
        "max_consecutive_losses": max_streak_losses,
        "avg_win_loss_ratio": avg_win_loss,
        "var_95": var_95,
    }
