# PYTHON_ARGCOMPLETE_OK
"""Main CLI entry point for the Quant Strategy Backtester."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from dataclasses import asdict

from config import StrategyConfig
from data import YFinanceDataProvider
from indicators import IndicatorEngine
from strategies import get_strategy
from backtest import BacktestEngine, BacktestRunner
from reporting import FileReporter, MatplotlibPlotter
from transaction import get_fee_model, get_slippage_model
from logging_config import configure_logger
from errors import QuantPlatformError

# Initialize default root logger for imports or fallback
configure_logger(level="INFO", log_file=None, json_log_file=None)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments namespace.
    """
    # 1. Pre-parse configuration file argument
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    pre_args, _ = pre_parser.parse_known_args()

    config_defaults = {}
    if pre_args.config:
        if not os.path.exists(pre_args.config):
            print(f"Error: Configuration file not found: {pre_args.config}")
            sys.exit(1)
        ext = os.path.splitext(pre_args.config)[1].lower()
        if ext in (".yaml", ".yml"):
            try:
                import yaml
                with open(pre_args.config, "r", encoding="utf-8") as f:
                    config_defaults = yaml.safe_load(f) or {}
            except ImportError:
                print("Error: PyYAML is not installed. Install PyYAML to load YAML configurations.")
                sys.exit(1)
        else:
            with open(pre_args.config, "r", encoding="utf-8") as f:
                config_defaults = json.load(f) or {}

    # Map config keys to command line dest keys if different
    key_mapping = {
        "start_date": "start",
        "end_date": "end",
        "strategy_type": "strategy",
        "rsi_lower": "rsi_low",
        "rsi_upper": "rsi_high",
        "capital": "capital",
        "rebalance_period": "rebalance",
        "monte_carlo_runs": "monte_carlo",
        "export_path": "export",
        "resample_rule": "resample",
    }

    mapped_defaults = {}
    for k, v in config_defaults.items():
        dest = key_mapping.get(k, k)
        mapped_defaults[dest] = v

    parser = argparse.ArgumentParser(
        description="Advanced Quant Strategy Backtester"
    )


    # Configuration and Logging settings
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML or JSON configuration file. CLI arguments override file values.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Console logging level",
    )
    parser.add_argument(
        "--log-file",
        default="logs/backtest.log",
        help="Path to rotating text log file",
    )
    parser.add_argument(
        "--json-log-file",
        default="logs/backtest.json",
        help="Path to rotating JSON log file",
    )
    parser.add_argument(
        "--log-level-overrides",
        default=None,
        help="Comma-separated module level overrides (e.g. yfinance=WARNING,matplotlib=ERROR)",
    )

    # Asset settings
    parser.add_argument(
        "--symbol",
        default="AAPL",
        help="Primary stock ticker symbol (used if --symbols is not specified)",
    )
    parser.add_argument(
        "--symbols",
        default=None,
        help="Comma-separated list of stock tickers (e.g. AAPL,MSFT,TSLA)",
    )

    # Dates
    parser.add_argument(
        "--start", default="2025-01-01", help="Start date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end",
        default=datetime.today().strftime("%Y-%m-%d"),
        help="End date (YYYY-MM-DD)",
    )

    # Strategies
    parser.add_argument(
        "--strategy",
        default="sma_crossover",
        choices=["sma_crossover", "ema_crossover", "rsi", "macd", "bollinger_bands", "ichimoku", "mean_reversion", "momentum", "composite"],
        help="Trading strategy to execute (sma_crossover, ema_crossover, rsi, macd, bollinger_bands, ichimoku, mean_reversion, momentum, composite)",
    )

    # Parameter defaults
    parser.add_argument(
        "--short",
        type=int,
        default=20,
        help="Short MA window (for MA crossover strategies)",
    )
    parser.add_argument(
        "--long",
        type=int,
        default=50,
        help="Long MA window (for MA crossover strategies)",
    )
    parser.add_argument(
        "--rsi-window", type=int, default=14, help="RSI lookback window"
    )
    parser.add_argument(
        "--rsi-low",
        type=float,
        default=30.0,
        help="RSI oversold threshold (Buy signal)",
    )
    parser.add_argument(
        "--rsi-high",
        type=float,
        default=70.0,
        help="RSI overbought threshold (Sell signal)",
    )
    parser.add_argument(
        "--macd-fast", type=int, default=12, help="MACD Fast EMA period"
    )
    parser.add_argument(
        "--macd-slow", type=int, default=26, help="MACD Slow EMA period"
    )
    parser.add_argument(
        "--macd-signal",
        type=int,
        default=9,
        help="MACD Signal line EMA period",
    )
    
    # Bollinger Bands
    parser.add_argument(
        "--bb-window", type=int, default=20, help="Bollinger Bands SMA window"
    )
    parser.add_argument(
        "--bb-std", type=float, default=2.0, help="Bollinger Bands standard deviations multiplier"
    )

    # Mean Reversion z-score threshold
    parser.add_argument(
        "--mr-window", type=int, default=20, help="Mean reversion z-score window"
    )
    parser.add_argument(
        "--mr-threshold", type=float, default=2.0, help="Mean reversion standard deviations threshold"
    )

    # Momentum ROC period
    parser.add_argument(
        "--mom-window", type=int, default=10, help="Momentum Rate of Change window"
    )

    # Financial / Capital settings
    parser.add_argument(
        "--capital", type=float, default=10000.0, help="Initial capital in USD"
    )

    # Transaction Costs
    parser.add_argument(
        "--fee-type",
        default="percentage",
        choices=["percentage", "flat", "tiered"],
        help="Transaction cost type",
    )
    parser.add_argument(
        "--fee-value",
        type=float,
        default=0.001,
        help="Cost value (e.g. 0.001 = 0.1% for percentage, 5.0 for flat fee)",
    )
    parser.add_argument(
        "--slippage-type",
        default="fixed",
        choices=["fixed", "volatility_based"],
        help="Execution slippage modeling type",
    )
    parser.add_argument(
        "--slippage-coef",
        type=float,
        default=0.0005,
        help="Slippage rate coefficient (e.g. 0.0005 = 0.05% fixed slippage)",
    )
    parser.add_argument(
        "--stop-loss",
        type=float,
        default=0.0,
        help="Stop loss percentage threshold (e.g. 0.05 = 5% stop loss, 0.0 to disable)",
    )
    parser.add_argument(
        "--take-profit",
        type=float,
        default=0.0,
        help="Take profit percentage threshold (e.g. 0.10 = 10% take profit, 0.0 to disable)",
    )

    # Portfolio weighting
    parser.add_argument(
        "--weight-method",
        default="equal_weight",
        choices=["equal_weight", "risk_parity"],
        help="Asset sizing weight distribution method",
    )
    parser.add_argument(
        "--rebalance",
        default="daily",
        choices=["daily", "weekly", "monthly"],
        help="Portfolio rebalance frequency",
    )

    # Optimization
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Optimize parameter values via Grid Search",
    )
    parser.add_argument(
        "--opt-metric",
        default="sharpe_ratio",
        choices=["sharpe_ratio", "calmar_ratio", "strategy_return"],
        help="Target metric to optimize for",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Perform out-of-sample Walk-Forward Validation",
    )

    # Monte Carlo simulation
    parser.add_argument(
        "--monte-carlo",
        type=int,
        default=0,
        help="Number of Monte Carlo returns bootstrap simulation paths (0 to disable)",
    )

    # Exports
    parser.add_argument(
        "--export",
        default=None,
        help="Export prefix path for saving results (saves CSV, JSON trades, MD summary, and chart image)",
    )

    parser.add_argument(
        "--interval",
        default="1d",
        help="Market data frequency/interval (e.g. 1m, 5m, 1h, 1d)",
    )
    parser.add_argument(
        "--cache-ttl",
        type=int,
        default=86400,
        help="Cache Time-to-Live in seconds (default 86400 = 24h)",
    )
    parser.add_argument(
        "--resample",
        default=None,
        help="Pandas resampling rule alias to resample data (e.g. 15min, 1H, 1D)",
    )

    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip showing the interactive matplotlib plot window",
    )

    # Apply defaults loaded from config (will be overridden by CLI args)
    parser.set_defaults(**mapped_defaults)

    # Enable autocomplete if argcomplete is installed
    try:
        import argcomplete
        argcomplete.autocomplete(parser)
    except ImportError:
        pass

    return parser.parse_args()


def main() -> None:
    """Orchestrates dependencies and starts backtest simulation."""
    args = parse_args()

    # Parse module-level log level overrides
    module_levels = {}
    if args.log_level_overrides:
        try:
            for item in args.log_level_overrides.split(","):
                if "=" in item:
                    k, v = item.split("=", 1)
                    module_levels[k.strip()] = v.strip().upper()
        except Exception:
            logger.warning("Failed to parse --log-level-overrides. Expected format: module1=LEVEL,module2=LEVEL")

    # Configure advanced logging (console, file, and structured JSON)
    configure_logger(
        level=args.log_level,
        log_file=args.log_file,
        json_log_file=args.json_log_file,
        module_levels=module_levels,
    )

    # Determine symbols list
    if args.symbols:
        symbols_list = [
            s.strip().upper() for s in args.symbols.split(",") if s.strip()
        ]
    else:
        symbols_list = [args.symbol.upper().strip()]

    # Initialize configuration
    config = StrategyConfig(
        symbol=symbols_list[0],
        symbols=symbols_list,
        start_date=args.start,
        end_date=args.end,
        strategy_type=args.strategy,
        short_window=args.short,
        long_window=args.long,
        rsi_window=args.rsi_window,
        rsi_lower=args.rsi_low,
        rsi_upper=args.rsi_high,
        macd_fast=args.macd_fast,
        macd_slow=args.macd_slow,
        macd_signal=args.macd_signal,
        bb_window=args.bb_window,
        bb_std=args.bb_std,
        mr_window=args.mr_window,
        mr_threshold=args.mr_threshold,
        mom_window=args.mom_window,
        initial_capital=args.capital,
        fee_type=args.fee_type,
        fee_value=args.fee_value,
        slippage_type=args.slippage_type,
        slippage_coef=args.slippage_coef,
        stop_loss=args.stop_loss,
        take_profit=args.take_profit,
        weight_method=args.weight_method,
        rebalance_period=args.rebalance,
        optimize=args.optimize,
        opt_metric=args.opt_metric,
        walk_forward=args.walk_forward,
        monte_carlo_runs=args.monte_carlo,
        export_path=args.export,
        interval=args.interval,
        cache_ttl=args.cache_ttl,
        resample_rule=args.resample,
    )

    logger.info("Initializing Quant Strategy Backtester...")
    logger.info(
        "Configuration: %s",
        json.dumps(
            {k: v for k, v in asdict(config).items() if k != "export_path"},
            indent=2,
        ),
    )

    # 1. Instantiate concrete dependencies (Dependency Injection setup)
    data_provider = YFinanceDataProvider(use_cache=True)

    indicator_engine = IndicatorEngine(
        short_window=config.short_window,
        long_window=config.long_window,
        rsi_window=config.rsi_window,
        macd_fast=config.macd_fast,
        macd_slow=config.macd_slow,
        macd_signal=config.macd_signal,
        bb_window=config.bb_window,
        bb_std=config.bb_std,
        mr_window=config.mr_window,
        mom_window=config.mom_window,
    )

    try:
        strategy = get_strategy(config)
    except ValueError as e:
        logger.error("Configuration error: %s", e)
        return

    # Wire up transaction models
    try:
        fee_model = get_fee_model(config.fee_type, config.fee_value)
        slippage_model = get_slippage_model(
            config.slippage_type, config.slippage_coef
        )
    except ValueError as e:
        logger.error("Transaction Cost Model Configuration Error: %s", e)
        return

    backtest_engine = BacktestEngine(
        initial_capital=config.initial_capital,
        fee_model=fee_model,
        slippage_model=slippage_model,
        weight_method=config.weight_method,
        rebalance_period=config.rebalance_period,
        stop_loss=config.stop_loss,
        take_profit=config.take_profit,
    )

    reporter = FileReporter()
    plotter = MatplotlibPlotter()

    # 2. Wire dependencies into the orchestrator runner
    runner = BacktestRunner(
        data_provider=data_provider,
        indicator_engine=indicator_engine,
        strategy=strategy,
        backtest_engine=backtest_engine,
        reporter=reporter,
        plotter=plotter,
    )

    # 3. Execute backtest
    try:
        runner.run(config, show_plot=not args.no_plot)
    except QuantPlatformError as e:
        logger.error("Platform Error: %s", e.message)
        if e.recovery_suggestion:
            logger.info("Recovery Suggestion: %s", e.recovery_suggestion)
        sys.exit(1)
    except Exception as e:
        logger.exception("Unexpected backtest execution failure: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()