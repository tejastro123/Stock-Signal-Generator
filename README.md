# Buy vs Sell Signal Generator

CLI-based quantitative backtesting engine for trading strategies. Downloads historical market data via Yahoo Finance, computes technical indicators, generates buy/sell signals, simulates portfolio performance, and exports reports.

## Features

- **9 Trading Strategies** — SMA/EMA Crossover, RSI, MACD, Bollinger Bands, Ichimoku Cloud, Mean Reversion, Momentum, Composite
- **Realistic Simulation** — Transaction fees (percentage/flat/tiered), slippage (fixed/volatility-based), stop-loss/take-profit
- **Portfolio Management** — Multi-asset backtesting, equal-weight and risk-parity weighting, daily/weekly/monthly rebalancing
- **Parameter Optimization** — Grid search with optional walk-forward validation
- **Monte Carlo Analysis** — Bootstrap return simulation with confidence intervals
- **Professional Reports** — CSV, JSON, Markdown, Excel, interactive HTML (Plotly), PNG/PDF charts
- **Structured Logging** — Console + rotating file + JSON log output
- **Parquet Caching** — Automatic data caching with configurable TTL

## Quick Start

```bash
# Install dependencies
pip install pandas numpy yfinance matplotlib tqdm
pip install plotly openpyxl PyYAML  # optional: for full exports

# Run a backtest
python CLI/cli.py --symbol AAPL --strategy sma_crossover --start 2025-01-01

# Run with a config file
python CLI/cli.py --config CLI/test_config.yaml

# Programmatic API
python -c "
from CLI import run_backtest
df, trades, metrics = run_backtest({'symbol': 'AAPL', 'strategy_type': 'rsi'})
print(f'Return: {metrics[\"strategy_return\"]:.2%}')
"
```

## CLI Usage

```
python CLI/cli.py [OPTIONS]

Asset:
  --symbol SYMBOL           Ticker symbol (default: AAPL)
  --symbols SYM1,SYM2       Multiple symbols for portfolio backtest
  --interval INTERVAL       Data frequency: 1d, 5m, 1h (default: 1d)
  --start DATE              Start date YYYY-MM-DD
  --end DATE                End date YYYY-MM-DD

Strategy:
  --strategy TYPE           sma_crossover | ema_crossover | rsi | macd |
                            bollinger_bands | ichimoku | mean_reversion |
                            momentum | composite
  --short N                 Short MA window (default: 20)
  --long N                  Long MA window (default: 50)
  --rsi-window N            RSI lookback (default: 14)
  --rsi-low FLOAT           RSI oversold (default: 30)
  --rsi-high FLOAT          RSI overbought (default: 70)

Capital & Costs:
  --capital FLOAT           Starting capital (default: 10000)
  --fee-type TYPE           percentage | flat | tiered
  --fee-value FLOAT         Fee rate or flat amount
  --slippage-type TYPE      fixed | volatility_based
  --stop-loss FLOAT         Stop-loss threshold (e.g. 0.05 = 5%)
  --take-profit FLOAT       Take-profit threshold

Optimization:
  --optimize                Enable parameter grid search
  --opt-metric METRIC       sharpe_ratio | calmar_ratio | strategy_return
  --walk-forward            Enable walk-forward validation
  --monte-carlo N           Number of MC simulation runs (0 = disabled)

Output:
  --export PATH             Export prefix path
  --no-plot                 Suppress chart display
  --config FILE             Load settings from YAML/JSON
```

## Testing

```bash
cd CLI
pip install pytest pytest-cov
pytest -v                          # run all tests
pytest --cov=. --cov-report=term   # with coverage
```

**149 tests** covering indicators, metrics, strategies, transaction models, backtest engine, Monte Carlo, optimization, data validation, config, and error handling.

## Project Structure

```
Buy-vs-Sell-Signal-Generator/
├── CLI/
│   ├── cli.py              # CLI entry point (argparse)
│   ├── __init__.py          # Programmatic API (run_backtest)
│   ├── config.py            # StrategyConfig dataclass
│   ├── data.py              # Yahoo Finance data provider + cache
│   ├── errors.py            # Custom exception hierarchy
│   ├── indicators.py        # Technical indicator engine
│   ├── strategies.py        # 9 strategy classes + factory
│   ├── backtest.py          # Portfolio simulation engine
│   ├── transaction.py       # Fee + slippage models
│   ├── metrics.py           # Performance metrics (Sharpe, Sortino, etc.)
│   ├── monte_carlo.py       # Bootstrap return simulation
│   ├── optimization.py      # Grid search + walk-forward
│   ├── reporting.py         # CSV/JSON/MD/XLSX/HTML/PNG/PDF exports
│   ├── logging_config.py    # Structured logging setup
│   ├── pyproject.toml       # Project config + pytest settings
│   └── tests/               # 149 unit tests
├── .github/workflows/ci.yml # GitHub Actions CI
├── .gitignore
├── README.md
├── requirements.txt         # Root-level deps (Streamlit app)
└── run.md                   # Walkthrough documentation
```

## Strategies

| Strategy | Signal Logic |
|---|---|
| SMA Crossover | Buy when short SMA crosses above long SMA |
| EMA Crossover | Buy when short EMA crosses above long EMA |
| RSI | Buy when RSI crosses below oversold; sell above overbought |
| MACD | Buy when MACD crosses above signal line |
| Bollinger Bands | Buy when price crosses below lower band |
| Ichimoku Cloud | Buy when above cloud + Tenkan crosses above Kijun |
| Mean Reversion | Buy when Z-Score crosses below -threshold |
| Momentum | Buy when ROC crosses above 0 |
| Composite | Combine any strategies with AND/OR logic |

## Example Output

```
=========================================
          BACKTEST PERFORMANCE
=========================================
Initial Capital   : $10,000.00
Final Value       : $11,585.23
Strategy Return   : 15.85% (vs Buy & Hold: 8.21%)
Sharpe Ratio      : 1.4321 | Sortino: 2.1045
Max Drawdown      : -4.32%
Total Trades      : 6
Win Rate          : 50.00%
=========================================
```

## License

MIT
