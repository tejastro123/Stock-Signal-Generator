"""Monte Carlo simulation engine using return bootstrapping."""

from __future__ import annotations

import logging
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd

from metrics import calculate_max_drawdown, calculate_sharpe_ratio

logger = logging.getLogger(__name__)


class MonteCarloSimulator:
    """Simulates return paths by bootstrapping historical strategy returns."""

    def __init__(self, runs: int = 1000, confidence_intervals: tuple = (5, 50, 95)) -> None:
        """Initializes the MonteCarloSimulator.

        Args:
            runs: Number of simulation paths (default 1000).
            confidence_intervals: Percentile thresholds to calculate.
        """
        self.runs = runs
        self.percentiles = confidence_intervals

    def simulate(
        self,
        daily_returns: pd.Series,
        initial_capital: float,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Executes Monte Carlo simulation.

        Args:
            daily_returns: Strategy daily return series.
            initial_capital: Initial portfolio value.

        Returns:
            A tuple containing:
              - DataFrame of percentile equity curves over the backtest index.
              - Dictionary of statistical confidence metrics.
        """
        if daily_returns.empty or daily_returns.std() == 0:
            logger.warning("Daily returns series is empty or flat. Cannot simulate.")
            return pd.DataFrame(), {}

        n_periods = len(daily_returns)
        returns_array = daily_returns.values

        # Matrix of simulated returns (runs x n_periods)
        simulated_returns = np.random.choice(
            returns_array, size=(self.runs, n_periods), replace=True
        )

        # Accumulate equity curves (runs x n_periods)
        # initial_capital * cumprod(1 + simulated_returns)
        equity_paths = initial_capital * np.cumprod(1.0 + simulated_returns, axis=1)

        # Track metrics for each run
        final_returns = []
        max_drawdowns = []
        sharpe_ratios = []

        for i in range(self.runs):
            path = pd.Series(equity_paths[i, :])
            ret_series = pd.Series(simulated_returns[i, :])
            final_returns.append((equity_paths[i, -1] - initial_capital) / initial_capital)
            max_drawdowns.append(calculate_max_drawdown(path))
            sharpe_ratios.append(calculate_sharpe_ratio(ret_series))

        # Calculate percentile curves at each time step
        percentile_curves = {}
        for pct in self.percentiles:
            percentile_curves[f"Equity_{pct}pct"] = np.percentile(
                equity_paths, pct, axis=0
            )

        percentile_df = pd.DataFrame(percentile_curves, index=daily_returns.index)

        # Compile statistical metrics
        summary = {
            "runs": self.runs,
            "final_value": {
                "5pct": float(np.percentile(equity_paths[:, -1], 5)),
                "50pct": float(np.percentile(equity_paths[:, -1], 50)),
                "95pct": float(np.percentile(equity_paths[:, -1], 95)),
            },
            "return": {
                "5pct": float(np.percentile(final_returns, 5)),
                "50pct": float(np.percentile(final_returns, 50)),
                "95pct": float(np.percentile(final_returns, 95)),
            },
            "max_drawdown": {
                "5pct": float(np.percentile(max_drawdowns, 95)),  # Worst drawdown is 5th percentile path
                "50pct": float(np.percentile(max_drawdowns, 50)),
                "95pct": float(np.percentile(max_drawdowns, 5)),   # Mildest drawdown is 95th percentile path
            },
            "sharpe_ratio": {
                "5pct": float(np.percentile(sharpe_ratios, 5)),
                "50pct": float(np.percentile(sharpe_ratios, 50)),
                "95pct": float(np.percentile(sharpe_ratios, 95)),
            }
        }

        logger.info(
            "Monte Carlo simulation completed. Median (50%%) final return: %.2f%% | 95%% confidence interval: [%.2f%%, %.2f%%]",
            summary["return"]["50pct"] * 100,
            summary["return"]["5pct"] * 100,
            summary["return"]["95pct"] * 100,
        )

        return percentile_df, summary
