from __future__ import annotations

import logging
import pandas as pd
import numpy as np
from features import compute_indicators, generate_signals
from backtest import run_backtest

logger = logging.getLogger(__name__)

def optimize_parameters(
    df_raw: pd.DataFrame,
    strategy_type: str,
    initial_capital: float = 10000.0,
    transaction_cost: float = 0.001,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
    trailing_stop_pct: float | None = None
) -> pd.DataFrame:
    """
    Runs grid search optimization to find the best parameter combination for a rule-based strategy.
    Returns a pandas DataFrame sorted by Sharpe Ratio descending.
    """
    results = []
    
    strategy_type = strategy_type.lower().strip()
    
    # ----------------------------------------------------
    # MA Crossovers
    # ----------------------------------------------------
    if strategy_type in ("sma_crossover", "ema_crossover"):
        short_windows = [5, 10, 15, 20, 25, 30]
        long_windows = [40, 50, 60, 80, 100, 120]
        
        for short in short_windows:
            for long in long_windows:
                if short >= long:
                    continue
                    
                # Run indicator calculations
                df_ind = compute_indicators(df_raw, short_window=short, long_window=long)
                df_sig = generate_signals(df_ind, strategy_type=strategy_type)
                
                # Backtest
                _, _, metrics = run_backtest(
                    df_sig,
                    initial_capital=initial_capital,
                    transaction_cost=transaction_cost,
                    stop_loss_pct=stop_loss_pct,
                    take_profit_pct=take_profit_pct,
                    trailing_stop_pct=trailing_stop_pct
                )
                
                results.append({
                    "Short Window": short,
                    "Long Window": long,
                    "Total Return (%)": float(metrics["strategy_return"] * 100),
                    "Sharpe Ratio": float(metrics["sharpe_ratio"]),
                    "Max Drawdown (%)": float(metrics["max_drawdown"] * 100),
                    "Total Trades": int(metrics["total_trades"]),
                    "Win Rate (%)": float(metrics["win_rate"] * 100)
                })
                
    # ----------------------------------------------------
    # RSI Reversion
    # ----------------------------------------------------
    elif strategy_type == "rsi":
        rsi_windows = [7, 10, 14, 20]
        rsi_lows = [20.0, 25.0, 30.0, 35.0]
        rsi_highs = [65.0, 70.0, 75.0, 80.0]
        
        for win in rsi_windows:
            for low in rsi_lows:
                for high in rsi_highs:
                    df_ind = compute_indicators(df_raw, rsi_window=win)
                    df_sig = generate_signals(df_ind, strategy_type="rsi", rsi_lower=low, rsi_upper=high)
                    
                    _, _, metrics = run_backtest(
                        df_sig,
                        initial_capital=initial_capital,
                        transaction_cost=transaction_cost,
                        stop_loss_pct=stop_loss_pct,
                        take_profit_pct=take_profit_pct,
                        trailing_stop_pct=trailing_stop_pct
                    )
                    
                    results.append({
                        "RSI Window": win,
                        "Oversold Limit": low,
                        "Overbought Limit": high,
                        "Total Return (%)": float(metrics["strategy_return"] * 100),
                        "Sharpe Ratio": float(metrics["sharpe_ratio"]),
                        "Max Drawdown (%)": float(metrics["max_drawdown"] * 100),
                        "Total Trades": int(metrics["total_trades"]),
                        "Win Rate (%)": float(metrics["win_rate"] * 100)
                    })
                    
    # ----------------------------------------------------
    # MACD Momentum
    # ----------------------------------------------------
    elif strategy_type == "macd":
        fast_windows = [8, 10, 12, 14]
        slow_windows = [20, 24, 26, 30]
        signal_windows = [7, 9, 11]
        
        for fast in fast_windows:
            for slow in slow_windows:
                if fast >= slow:
                    continue
                for sig in signal_windows:
                    df_ind = compute_indicators(df_raw, macd_fast=fast, macd_slow=slow, macd_signal=sig)
                    df_sig = generate_signals(df_ind, strategy_type="macd")
                    
                    _, _, metrics = run_backtest(
                        df_sig,
                        initial_capital=initial_capital,
                        transaction_cost=transaction_cost,
                        stop_loss_pct=stop_loss_pct,
                        take_profit_pct=take_profit_pct,
                        trailing_stop_pct=trailing_stop_pct
                    )
                    
                    results.append({
                        "Fast EMA": fast,
                        "Slow EMA": slow,
                        "Signal EMA": sig,
                        "Total Return (%)": float(metrics["strategy_return"] * 100),
                        "Sharpe Ratio": float(metrics["sharpe_ratio"]),
                        "Max Drawdown (%)": float(metrics["max_drawdown"] * 100),
                        "Total Trades": int(metrics["total_trades"]),
                        "Win Rate (%)": float(metrics["win_rate"] * 100)
                    })
                    
    else:
        # Machine learning does not run standard grid-search through this function
        return pd.DataFrame()
        
    df_results = pd.DataFrame(results)
    if not df_results.empty:
        # Sort by Sharpe Ratio descending, then Return descending
        df_results = df_results.sort_values(by=["Sharpe Ratio", "Total Return (%)"], ascending=[False, False])
        df_results = df_results.reset_index(drop=True)
        
    return df_results
