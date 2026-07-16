from __future__ import annotations

import json
import logging
import os
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 10000.0,
    transaction_cost: float = 0.001,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
    trailing_stop_pct: float | None = None
) -> tuple[pd.DataFrame, list[dict[str, any]], dict[str, any]]:
    """
    Calculates position state, equity curve, trade logs, and metrics based on 'Signal'
    with support for Stop-Loss (SL), Take-Profit (TP), and Trailing Stop-Loss.
    """
    df = df.copy()
    
    # Pre-calculate market daily returns
    df["Market_Return"] = df["Close"].pct_change().fillna(0.0)
    
    positions = []
    strategy_returns = []
    trade_triggers = []
    
    trades = []
    in_position = False
    entry_price = 0.0
    entry_date = None
    highest_price = 0.0
    
    current_position = 0
    
    for idx, row in df.iterrows():
        prev_position = current_position
        price = row["Close"]
        sig = row["Signal"]
        
        # Determine strategy return for the day based on position held from yesterday
        # Return = yesterday's position * today's return
        day_return = prev_position * row["Market_Return"]
        
        # Default exit reason for this step
        exit_triggered = False
        exit_reason = "Strategy Signal"
        
        if in_position:
            # Check risk management exits
            trade_ret = (price - entry_price) / entry_price
            
            # 1. Stop-Loss
            if stop_loss_pct is not None and trade_ret <= -stop_loss_pct:
                exit_triggered = True
                exit_reason = "Stop-Loss"
                
            # 2. Take-Profit
            elif take_profit_pct is not None and trade_ret >= take_profit_pct:
                exit_triggered = True
                exit_reason = "Take-Profit"
                
            # 3. Trailing Stop
            elif trailing_stop_pct is not None and price <= highest_price * (1 - trailing_stop_pct):
                exit_triggered = True
                exit_reason = "Trailing Stop"
                
            # 4. Strategy Signal Exit
            elif sig == -1:
                exit_triggered = True
                exit_reason = "Strategy Signal"
                
            if exit_triggered:
                current_position = 0
                in_position = False
                pnl = (price - entry_price) / entry_price - (2 * transaction_cost)
                trades.append({
                    "entry_date": entry_date.strftime("%Y-%m-%d"),
                    "exit_date": idx.strftime("%Y-%m-%d"),
                    "entry_price": float(entry_price),
                    "exit_price": float(price),
                    "pnl": float(pnl),
                    "profitable": bool(pnl > 0),
                    "exit_reason": exit_reason
                })
            else:
                # Update highest observed price for trailing stop
                highest_price = max(highest_price, price)
                
        else:
            # Check entry signal
            if sig == 1:
                current_position = 1
                in_position = True
                entry_price = price
                entry_date = idx
                highest_price = price
                
        # Record daily state
        positions.append(prev_position) # The position active during the day
        
        # Apply transaction fees on position change
        position_changed = abs(current_position - prev_position)
        trade_triggers.append(position_changed)
        
        # Calculate daily strategy return including fee impact
        net_day_return = day_return - (position_changed * transaction_cost)
        strategy_returns.append(net_day_return)
        
    # Close any open trade on the final day for complete reporting
    if in_position:
        last_idx = df.index[-1]
        last_price = df.iloc[-1]["Close"]
        pnl = (last_price - entry_price) / entry_price - (2 * transaction_cost)
        trades.append({
            "entry_date": entry_date.strftime("%Y-%m-%d"),
            "exit_date": last_idx.strftime("%Y-%m-%d"),
            "entry_price": float(entry_price),
            "exit_price": float(last_price),
            "pnl": float(pnl),
            "profitable": bool(pnl > 0),
            "exit_reason": "End of Data"
        })
        # Record final day position update
        positions[-1] = 1
        
    df["Position"] = positions
    df["Trade_Trigger"] = trade_triggers
    df["Strategy_Return"] = strategy_returns
    
    # Compute cumulative value / equity curve
    df["Strategy_Equity"] = initial_capital * (1.0 + df["Strategy_Return"]).cumprod()
    df["BuyHold_Equity"] = initial_capital * (1.0 + df["Market_Return"]).cumprod()
    
    # Calculate performance analytics
    final_strat_value = df["Strategy_Equity"].iloc[-1]
    final_bh_value = df["BuyHold_Equity"].iloc[-1]
    
    strat_total_return = (final_strat_value - initial_capital) / initial_capital
    bh_total_return = (final_bh_value - initial_capital) / initial_capital
    
    # Sharpe Ratio
    daily_returns = df["Strategy_Return"]
    if daily_returns.std() != 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0.0
        
    # Maximum Drawdown
    peak = df["Strategy_Equity"].cummax()
    drawdowns = (df["Strategy_Equity"] - peak) / peak
    max_dd = drawdowns.min()
    
    # Trade statistics
    total_trades = len(trades)
    winning_trades = sum(1 for t in trades if t["profitable"])
    win_rate = (winning_trades / total_trades) if total_trades > 0 else 0.0
    avg_pnl = np.mean([t["pnl"] for t in trades]) if total_trades > 0 else 0.0
    
    metrics = {
        "initial_capital": initial_capital,
        "final_value": float(final_strat_value),
        "strategy_return": float(strat_total_return),
        "buy_hold_return": float(bh_total_return),
        "sharpe_ratio": float(sharpe),
        "max_drawdown": float(max_dd),
        "total_trades": total_trades,
        "winning_trades": winning_trades,
        "win_rate": float(win_rate),
        "avg_trade_pnl": float(avg_pnl)
    }
    
    return df, trades, metrics


def get_currency_symbol(symbol: str) -> str:
    sym = symbol.upper().strip()
    if sym.endswith(".NS") or sym.endswith(".BO") or sym in ("^NSEI", "^BSESN"):
        return "₹"
    return "$"


def export_results(
    data: pd.DataFrame, 
    trades: list[dict[str, any]], 
    metrics: dict[str, any], 
    symbol: str,
    strategy_type: str,
    start_date: str,
    end_date: str,
    transaction_cost: float,
    export_path: str
):
    """Exports timeseries results (CSV), trade log (JSON), and markdown summary."""
    if not export_path:
        return
        
    # Ensure export directory exists
    dir_name = os.path.dirname(export_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
        
    # 1. Export backtest dataframe
    data_file = f"{export_path}_data.csv"
    data.to_csv(data_file)
    logger.info("Exported backtest timeseries data to %s", data_file)
    
    # 2. Export detailed trades log
    trades_file = f"{export_path}_trades.json"
    with open(trades_file, "w") as f:
        json.dump(trades, f, indent=4)
    logger.info("Exported trade details log to %s", trades_file)
    
    # 3. Export detailed markdown summary report
    summary_file = f"{export_path}_summary.md"
    
    currency = get_currency_symbol(symbol)
    
    summary_md = f"""# Strategy Backtest Summary: {symbol}

- **Strategy Type**: {strategy_type.upper()}
- **Backtest Period**: {start_date} to {end_date}
- **Initial Capital**: {currency}{metrics['initial_capital']:,.2f}
- **Transaction Cost**: {transaction_cost * 100:.2f}% per trade

## Performance Results
- **Final Portfolio Value**: {currency}{metrics['final_value']:,.2f}
- **Strategy Total Return**: {metrics['strategy_return'] * 100:.2f}%
- **Buy & Hold Total Return**: {metrics['buy_hold_return'] * 100:.2f}%
- **Annualized Sharpe Ratio**: {metrics['sharpe_ratio']:.4f}
- **Max Drawdown**: {metrics['max_drawdown'] * 100:.2f}%

## Trade Statistics
- **Total Trades**: {metrics['total_trades']}
- **Winning Trades**: {metrics['winning_trades']}
- **Win Rate**: {metrics['win_rate'] * 100:.2f}%
- **Average Trade P&L**: {metrics['avg_trade_pnl'] * 100:.2f}%
"""

    with open(summary_file, "w") as f:
        f.write(summary_md)
    logger.info("Exported backtest markdown report to %s", summary_file)
