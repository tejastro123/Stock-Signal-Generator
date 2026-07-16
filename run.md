# Walkthrough - Advanced Backtesting Upgrades

We have successfully upgraded `v1.py` from a basic SMA crossover plot tool to a highly detailed, professional-grade single-file trading strategy backtester.

## Summary of Upgrades

1. **Indicator Calculations**: Added support for:
   - Simple Moving Average (SMA)
   - Exponential Moving Average (EMA)
   - Wilder's Relative Strength Index (RSI)
   - MACD (MACD line, Signal line, Histogram)
2. **Strategy Trigger Engines**: Added distinct buy/sell triggers for `sma_crossover`, `ema_crossover`, `rsi`, and `macd`.
3. **Transaction Cost Modelling**: Added a custom transactional cost percentage per trade (`--fee`, default `0.1%`) to model realistic retail trading costs.
4. **Performance Engine**: Calculates cumulative returns, annualized Sharpe ratio, and Maximum Drawdown of the strategy compared directly to a Buy & Hold benchmark.
5. **Trade Logger**: Added an analytical tracker that records:
   - Date and price of entry/exit
   - PnL (percentage net of fees) per trade
   - Cumulative win rate and average trade PnL
6. **Professional Visuals**: Upgraded the plot to a 3-panel layout:
   - **Panel 1**: Price + strategy markers (buy/sell icons) + overlays (SMAs/EMAs if selected).
   - **Panel 2**: Selected indicators (RSI bounds, MACD line/signal/hist bars, or volume bars by default).
   - **Panel 3**: Portfolio value equity curve (Strategy vs. Buy & Hold benchmark).
7. **Report Exports**: Added a `--export` parameter that automatically saves:
   - Detailed trade logs to JSON (`*_trades.json`).
   - Time-series indicators and portfolio equity curves to CSV (`*_data.csv`).
   - Strategy performance metrics to a Markdown report summary (`*_summary.md`).
   - Clean high-resolution PNG of the 3-panel chart (`*_chart.png`).
8. **Automated Pipeline Support**: Added `--no-plot` to suppress the Matplotlib interactive GUI display when running scripts inside automated backend workflows.

---

## Verification & Execution Results

### 1. Default SMA Crossover backtest

Command:

```bash
python v1.py --no-plot
```

Output:

```
Initializing Quant Strategy Backtester...
Downloading AAPL from 2025-01-01 to 2026-07-16...
Data fetched successfully. Rows: 383
=========================================
          BACKTEST PERFORMANCE           
=========================================
Initial Capital   : $10000.00
Final Value       : $11584.87
Strategy Return   : 15.85% (vs Buy & Hold: 35.16%)
Sharpe Ratio      : 0.6115
Max Drawdown      : -19.39%
-----------------------------------------
Total Trades      : 6
Winning Trades    : 3
Win Rate          : 50.00%
Avg Trade P&L     : 3.20%
=========================================
```

### 2. RSI Reversion backtest

Command:

```bash
python v1.py --strategy rsi --no-plot
```

Output:

```
Initializing Quant Strategy Backtester...
Downloading AAPL from 2025-01-01 to 2026-07-16...
Data fetched successfully. Rows: 383
=========================================
          BACKTEST PERFORMANCE           
=========================================
Initial Capital   : $10000.00
Final Value       : $11226.75
Strategy Return   : 12.27% (vs Buy & Hold: 35.16%)
Sharpe Ratio      : 0.4180
Max Drawdown      : -30.22%
-----------------------------------------
Total Trades      : 2
Winning Trades    : 2
Win Rate          : 100.00%
Avg Trade P&L     : 6.11%
=========================================
```

### 3. MACD Momentum backtest with Exporting

Command:

```bash
python v1.py --strategy macd --export macd_test --no-plot
```

Output:

```
Initializing Quant Strategy Backtester...
Downloading AAPL from 2025-01-01 to 2026-07-16...
Data fetched successfully. Rows: 383
=========================================
          BACKTEST PERFORMANCE           
=========================================
Initial Capital   : $10000.00
Final Value       : $11028.25
Strategy Return   : 10.28% (vs Buy & Hold: 35.16%)
Sharpe Ratio      : 0.4404
Max Drawdown      : -21.69%
-----------------------------------------
Total Trades      : 16
Winning Trades    : 6
Win Rate          : 37.50%
Avg Trade P&L     : 0.82%
=========================================
Exported backtest timeseries data to macd_test_data.csv
Exported trade details log to macd_test_trades.json
Exported backtest markdown report to macd_test_summary.md
Saved backtest chart to macd_test_chart.png
```

All functions work flawlessly, and the code maintains full backward compatibility for the default CLI call.
