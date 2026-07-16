"""Quantitative Backtesting Engine library interface."""

from __future__ import annotations

import sys
import os
import json
from typing import Any, Dict, Union, Tuple
import pandas as pd

# Add the package directory to sys.path so package-internal absolute imports resolve correctly
package_dir = os.path.dirname(os.path.abspath(__file__))
if package_dir not in sys.path:
    sys.path.insert(0, package_dir)

from config import StrategyConfig
from data import YFinanceDataProvider
from indicators import IndicatorEngine
from strategies import get_strategy
from backtest import BacktestEngine, BacktestRunner
from reporting import FileReporter, MatplotlibPlotter
from transaction import get_fee_model, get_slippage_model
from errors import (
    QuantPlatformError,
    DataUnavailableError,
    InsufficientDataError,
    StrategyConfigurationError,
    OptimizationError,
    BacktestRunError,
    ExportError,
    ConfigurationError,
)

__all__ = [
    "StrategyConfig",
    "YFinanceDataProvider",
    "IndicatorEngine",
    "get_strategy",
    "BacktestEngine",
    "BacktestRunner",
    "FileReporter",
    "MatplotlibPlotter",
    "run_backtest",
    "QuantPlatformError",
    "DataUnavailableError",
    "InsufficientDataError",
    "StrategyConfigurationError",
    "OptimizationError",
    "BacktestRunError",
    "ExportError",
    "ConfigurationError",
]

def run_backtest(
    config: StrategyConfig | Dict[str, Any] | str,
    show_plot: bool = False,
) -> Tuple[pd.DataFrame, list, dict]:
    """Runs a backtest programmatically.

    Args:
        config: A StrategyConfig object, a dictionary of configuration parameters,
                or a path to a JSON/YAML configuration file.
        show_plot: Whether to display interactive plot windows.

    Returns:
        A tuple of (result_df, trades_list, metrics_dict).
    """
    # 1. Resolve configuration to StrategyConfig
    if isinstance(config, str):
        # File path
        if not os.path.exists(config):
            raise FileNotFoundError(f"Configuration file not found: {config}")
        ext = os.path.splitext(config)[1].lower()
        if ext in (".yaml", ".yml"):
            try:
                import yaml
                with open(config, "r", encoding="utf-8") as f:
                    cfg_data = yaml.safe_load(f)
            except ImportError:
                raise ImportError("PyYAML is not installed. Install PyYAML to load YAML configurations.")
        else:
            with open(config, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
    elif isinstance(config, dict):
        cfg_data = config.copy()
    elif isinstance(config, StrategyConfig):
        cfg_data = None
        run_config = config
    else:
        raise TypeError("config must be a StrategyConfig, a dict, or a file path string.")

    if cfg_data is not None:
        # Normalize keys (map CLI parameter names to StrategyConfig field names)
        normalization_mapping = {
            "start": "start_date",
            "end": "end_date",
            "strategy": "strategy_type",
            "short": "short_window",
            "long": "long_window",
            "rsi_low": "rsi_lower",
            "rsi_high": "rsi_upper",
            "capital": "initial_capital",
            "rebalance": "rebalance_period",
            "monte_carlo": "monte_carlo_runs",
            "export": "export_path",
            "resample": "resample_rule",
        }
        
        normalized_data = {}
        for k, v in cfg_data.items():
            dest_key = normalization_mapping.get(k, k)
            normalized_data[dest_key] = v

        # Filter out keys that are not part of StrategyConfig fields (e.g. logging options)
        import dataclasses
        valid_fields = {f.name for f in dataclasses.fields(StrategyConfig)}
        filtered_data = {k: v for k, v in normalized_data.items() if k in valid_fields}
        
        run_config = StrategyConfig(**filtered_data)

    # 2. Wire up components
    data_provider = YFinanceDataProvider(use_cache=True)
    
    indicator_engine = IndicatorEngine(
        short_window=run_config.short_window,
        long_window=run_config.long_window,
        rsi_window=run_config.rsi_window,
        macd_fast=run_config.macd_fast,
        macd_slow=run_config.macd_slow,
        macd_signal=run_config.macd_signal,
        bb_window=run_config.bb_window,
        bb_std=run_config.bb_std,
        mr_window=run_config.mr_window,
        mom_window=run_config.mom_window,
    )
    
    strategy = get_strategy(run_config)
    fee_model = get_fee_model(run_config.fee_type, run_config.fee_value)
    slippage_model = get_slippage_model(run_config.slippage_type, run_config.slippage_coef)
    
    backtest_engine = BacktestEngine(
        initial_capital=run_config.initial_capital,
        fee_model=fee_model,
        slippage_model=slippage_model,
        weight_method=run_config.weight_method,
        rebalance_period=run_config.rebalance_period,
        stop_loss=run_config.stop_loss,
        take_profit=run_config.take_profit,
    )
    
    reporter = FileReporter()
    plotter = MatplotlibPlotter()
    
    runner = BacktestRunner(
        data_provider=data_provider,
        indicator_engine=indicator_engine,
        strategy=strategy,
        backtest_engine=backtest_engine,
        reporter=reporter,
        plotter=plotter,
    )
    
    return runner.run(run_config, show_plot=show_plot)
