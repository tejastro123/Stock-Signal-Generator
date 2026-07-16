"""Parameter optimization and walk-forward analysis validation."""

from __future__ import annotations

import itertools
import logging
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import pandas as pd
import numpy as np

from config import StrategyConfig
from data import DataProvider
from indicators import IndicatorEngine
from strategies import get_strategy

logger = logging.getLogger(__name__)


def get_parameter_grid(strategy_type: str) -> Dict[str, List[Any]]:
    """Defines search spaces for each strategy parameter set.

    Args:
        strategy_type: The strategy name.

    Returns:
        Dictionary mapping parameter names to lists of candidate values.
    """
    stype = strategy_type.lower().strip()
    if stype in ("sma_crossover", "ema_crossover"):
        return {
            "short_window": [10, 15, 20],
            "long_window": [40, 50, 60],
        }
    elif stype == "rsi":
        return {
            "rsi_window": [10, 14, 20],
            "rsi_lower": [25.0, 30.0, 35.0],
            "rsi_upper": [65.0, 70.0, 75.0],
        }
    elif stype == "macd":
        return {
            "macd_fast": [8, 12, 16],
            "macd_slow": [22, 26, 30],
        }
    elif stype == "bollinger_bands":
        return {
            "bb_window": [10, 20, 30],
            "bb_std": [1.5, 2.0, 2.5],
        }
    elif stype == "mean_reversion":
        return {
            "mr_window": [10, 20, 30],
            "mr_threshold": [1.5, 2.0, 2.5],
        }
    elif stype == "momentum":
        return {
            "mom_window": [5, 10, 15, 20],
        }
    return {}


class GridSearchOptimizer:
    """Performs param grid search to maximize backtest performance metrics."""

    def __init__(
        self,
        data_provider: DataProvider,
        backtest_engine_factory: Any,
        opt_metric: str = "sharpe_ratio",
    ) -> None:
        """Initializes the GridSearchOptimizer.

        Args:
            data_provider: Data loader dependency.
            backtest_engine_factory: Factory function returning BacktestEngine
              instances.
            opt_metric: Key metric name to optimize for.
        """
        self.data_provider = data_provider
        self.backtest_engine_factory = backtest_engine_factory
        self.opt_metric = opt_metric

    def optimize(
        self,
        config: StrategyConfig,
        data_dict: Dict[str, pd.DataFrame],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Runs the grid search over parameters and returns the best performing set.

        Args:
            config: Baseline strategy configuration.
            data_dict: Dictionary mapping symbol strings to DataFrames.

        Returns:
            A tuple of:
              - Best parameters dictionary.
              - Summary metrics dictionary of the best run.
        """
        grid = get_parameter_grid(config.strategy_type)
        if not grid:
            logger.warning(
                "No optimization parameters defined for strategy: %s. Returning defaults.",
                config.strategy_type,
            )
            return {}, {}

        keys = list(grid.keys())
        values = list(grid.values())
        combinations = list(itertools.product(*values))

        best_score = float("-inf")
        best_params: Dict[str, Any] = {}
        best_metrics: Dict[str, Any] = {}

        logger.info(
            "Starting Grid Search optimization for %s (%d combinations)...",
            config.strategy_type,
            len(combinations),
        )

        from tqdm import tqdm
        for combo in tqdm(combinations, desc="Optimizing parameters"):
            params = dict(zip(keys, combo))

            # Skip invalid configurations
            if "short_window" in params and "long_window" in params:
                if params["short_window"] >= params["long_window"]:
                    continue
            if "macd_fast" in params and "macd_slow" in params:
                if params["macd_fast"] >= params["macd_slow"]:
                    continue

            # Clone and update configuration
            run_config = replace(config, **params)

            try:
                # Run backtest with current parameters
                # Re-compute indicators & strategies for current params
                engine = self.backtest_engine_factory(run_config)
                # Compute indicators and strategy signals
                score = self._evaluate_combination(run_config, engine, data_dict)
                if score > best_score:
                    best_score = score
                    best_params = params
                    # Retrieve full metrics
                    _, _, best_metrics = self._run_combination(
                        run_config, engine, data_dict
                    )
            except Exception as e:
                logger.debug("Failed combination %s: %s", params, e)

        logger.info(
            "Optimization complete. Best params: %s | Best %s: %.4f",
            best_params,
            self.opt_metric,
            best_score,
        )
        return best_params, best_metrics

    def _evaluate_combination(
        self,
        config: StrategyConfig,
        engine: Any,
        data_dict: Dict[str, pd.DataFrame],
    ) -> float:
        """Runs the simulation and returns target metric value."""
        _, _, metrics = self._run_combination(config, engine, data_dict)
        return float(metrics.get(self.opt_metric, 0.0))

    def _run_combination(
        self,
        config: StrategyConfig,
        engine: Any,
        data_dict: Dict[str, pd.DataFrame],
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
        """Utility to calculate indicator signals and run simulation."""
        # Setup indicator engine
        ind_engine = IndicatorEngine(
            short_window=config.short_window,
            long_window=config.long_window,
            rsi_window=config.rsi_window,
            macd_fast=config.macd_fast,
            macd_slow=config.macd_slow,
            macd_signal=config.macd_signal,
            bb_window=config.bb_window,
            bb_std=config.bb_std,
            tenkan_window=config.tenkan_window,
            kijun_window=config.kijun_window,
            senkou_span_b_window=config.senkou_span_b_window,
            chikou_span_window=config.chikou_span_window,
            mr_window=config.mr_window,
            mom_window=config.mom_window,
        )

        strategy = get_strategy(config)

        # Apply to all asset frames
        processed_data: Dict[str, pd.DataFrame] = {}
        for sym, df in data_dict.items():
            if config.resample_rule:
                from data import resample_ohlcv
                df = resample_ohlcv(df, config.resample_rule)
            df_ind = ind_engine.compute(df)
            df_sig = strategy.generate_signals(df_ind)
            processed_data[sym] = df_sig

        # Run engine (engine is backtest_engine)
        return engine.run(processed_data)


class WalkForwardValidator:
    """Validates parameters across multiple in-sample and out-of-sample folds."""

    def __init__(
        self,
        optimizer: GridSearchOptimizer,
        folds: int = 3,
        train_ratio: float = 0.7,
    ) -> None:
        """Initializes the WalkForwardValidator.

        Args:
            optimizer: GridSearchOptimizer instance.
            folds: Number of walk-forward folds (default 3).
            train_ratio: Percentage of data allocated to train fold (default 70%).
        """
        self.optimizer = optimizer
        self.folds = folds
        self.train_ratio = train_ratio

    def validate(
        self,
        config: StrategyConfig,
        data_dict: Dict[str, pd.DataFrame],
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Runs Walk-Forward Optimization across folds.

        Args:
            config: Baseline configuration.
            data_dict: Dictionary of asset DataFrames.

        Returns:
            A tuple containing:
              - Combined out-of-sample portfolio equity timeseries DataFrame.
              - Summary out-of-sample performance metrics.
        """
        logger.info("Initializing Walk-Forward Analysis (%d folds)...", self.folds)

        # Get aligned date index
        common_idx = None
        for df in data_dict.values():
            if common_idx is None:
                common_idx = df.index
            else:
                common_idx = common_idx.intersection(df.index)

        if common_idx is None or len(common_idx) < 100:
            raise ValueError(
                "Insufficient common overlapping historical data range."
            )

        common_idx = common_idx.sort_values()
        n_periods = len(common_idx)
        fold_size = int(n_periods / (self.folds + 1))

        oos_equity_curves: List[pd.Series] = []
        oos_returns: List[pd.Series] = []

        logger.info(
            "Data periods: %d | Fold size: %d days.", n_periods, fold_size
        )

        from tqdm import tqdm
        for fold in tqdm(range(self.folds), desc="Running Walk-Forward Folds"):
            # Calculate train and test boundaries
            start_idx = fold * fold_size
            train_end_idx = start_idx + int(self.train_ratio * 2 * fold_size)
            test_end_idx = train_end_idx + int((1.0 - self.train_ratio) * 2 * fold_size)

            if test_end_idx > n_periods:
                test_end_idx = n_periods

            train_dates = common_idx[start_idx:train_end_idx]
            test_dates = common_idx[train_end_idx:test_end_idx]

            if len(train_dates) < 20 or len(test_dates) < 10:
                continue

            logger.info(
                "Fold %d: Train %s to %s | Test %s to %s",
                fold + 1,
                train_dates[0].strftime("%Y-%m-%d"),
                train_dates[-1].strftime("%Y-%m-%d"),
                test_dates[0].strftime("%Y-%m-%d"),
                test_dates[-1].strftime("%Y-%m-%d"),
            )

            # Filter data
            train_data = {
                sym: df.loc[train_dates] for sym, df in data_dict.items()
            }
            test_data = {sym: df.loc[test_dates] for sym, df in data_dict.items()}

            # 1. Optimize on Train slice
            best_params, _ = self.optimizer.optimize(config, train_data)

            # 2. Run with best params on Test (out-of-sample) slice
            run_config = replace(config, **best_params)
            engine = self.optimizer.backtest_engine_factory(run_config)
            test_df, _, _ = self.optimizer._run_combination(
                run_config, engine, test_data
            )

            # Extract Strategy return series
            oos_returns.append(test_df["Strategy_Return"])

        if not oos_returns:
            raise RuntimeError("Walk-forward fold execution yielded no results.")

        # Combine out-of-sample results
        combined_returns = pd.concat(oos_returns).sort_index()
        # Group by index if date ranges overlapped
        combined_returns = combined_returns.groupby(combined_returns.index).mean()

        combined_equity = config.initial_capital * (1.0 + combined_returns).cumprod()

        # Buy & Hold baseline
        first_date = combined_returns.index[0]
        last_date = combined_returns.index[-1]
        bh_returns_list = []
        for df in data_dict.values():
            slice_df = df.loc[first_date:last_date]
            bh_returns_list.append(slice_df["Close"].pct_change().fillna(0.0))

        bh_returns = pd.concat(bh_returns_list, axis=1).mean(axis=1)
        combined_bh_equity = config.initial_capital * (1.0 + bh_returns).cumprod()

        results_df = pd.DataFrame(
            {
                "Strategy_Return": combined_returns,
                "Strategy_Equity": combined_equity,
                "BuyHold_Equity": combined_bh_equity,
            },
            index=combined_returns.index,
        )

        first_sym = list(data_dict.keys())[0]
        if "Close" in data_dict[first_sym].columns:
            results_df["Close"] = data_dict[first_sym].loc[combined_returns.index, "Close"]


        # Calculate performance metrics
        from metrics import compute_backtest_metrics

        # Empty trades list for Walk-Forward out-of-sample summary
        metrics = compute_backtest_metrics(results_df, [], config.initial_capital)

        return results_df, metrics
