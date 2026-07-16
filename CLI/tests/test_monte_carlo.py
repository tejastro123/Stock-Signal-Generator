import numpy as np
import pandas as pd
import pytest
from monte_carlo import MonteCarloSimulator


class TestMonteCarloSimulator:
    def test_basic_simulation(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 100))
        sim = MonteCarloSimulator(runs=100)
        percentiles_df, summary = sim.simulate(returns, 10000.0)

        assert not percentiles_df.empty
        assert summary["runs"] == 100
        assert "5pct" in summary["final_value"]
        assert "50pct" in summary["final_value"]
        assert "95pct" in summary["final_value"]

    def test_empty_returns(self):
        sim = MonteCarloSimulator(runs=10)
        df, summary = sim.simulate(pd.Series(dtype=float), 10000.0)
        assert df.empty
        assert summary == {}

    def test_flat_returns(self):
        sim = MonteCarloSimulator(runs=10)
        flat = pd.Series([0.0] * 50)
        df, summary = sim.simulate(flat, 10000.0)
        # std == 0 returns early
        assert df.empty

    def test_percentile_columns(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.002, 0.03, 60))
        sim = MonteCarloSimulator(runs=50, confidence_intervals=(5, 50, 95))
        df, _ = sim.simulate(returns, 10000.0)
        assert "Equity_5pct" in df.columns
        assert "Equity_50pct" in df.columns
        assert "Equity_95pct" in df.columns

    def test_percentile_ordering(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 60))
        sim = MonteCarloSimulator(runs=500)
        df, _ = sim.simulate(returns, 10000.0)
        # 5th percentile should be below 50th which should be below 95th
        assert df["Equity_5pct"].iloc[-1] <= df["Equity_50pct"].iloc[-1]
        assert df["Equity_50pct"].iloc[-1] <= df["Equity_95pct"].iloc[-1]

    def test_summary_structure(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 60))
        sim = MonteCarloSimulator(runs=50)
        _, summary = sim.simulate(returns, 10000.0)
        for key in ["final_value", "return", "max_drawdown", "sharpe_ratio"]:
            assert key in summary
            for pct in ["5pct", "50pct", "95pct"]:
                assert pct in summary[key]

    def test_positive_returns_positive_median(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.005, 0.01, 60))
        sim = MonteCarloSimulator(runs=200)
        _, summary = sim.simulate(returns, 10000.0)
        # Median final value should be above initial capital for consistently positive returns
        assert summary["final_value"]["50pct"] > 10000.0

    def test_index_preserved(self):
        np.random.seed(42)
        dates = pd.date_range("2026-01-01", periods=30)
        returns = pd.Series(np.random.normal(0.001, 0.02, 30), index=dates)
        sim = MonteCarloSimulator(runs=10)
        df, _ = sim.simulate(returns, 10000.0)
        assert len(df) == 30
        pd.testing.assert_index_equal(df.index, dates)

    def test_different_runs_count(self):
        np.random.seed(42)
        returns = pd.Series(np.random.normal(0.001, 0.02, 30))
        for n_runs in [10, 50, 100]:
            sim = MonteCarloSimulator(runs=n_runs)
            _, summary = sim.simulate(returns, 10000.0)
            assert summary["runs"] == n_runs
