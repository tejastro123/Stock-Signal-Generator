import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure the CLI folder is in python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def sample_ohlcv():
    """Synthetic daily OHLCV data (200 rows) for general testing."""
    dates = pd.date_range("2026-01-01", periods=200)
    np.random.seed(42)
    prices = 100.0 * np.cumprod(1 + np.random.normal(0.0005, 0.015, 200))
    return pd.DataFrame({
        "Open": prices * 0.99,
        "High": prices * 1.01,
        "Low": prices * 0.98,
        "Close": prices,
        "Volume": [10000] * 200,
    }, index=dates)


@pytest.fixture
def sample_signals():
    """Synthetic OHLCV data with a pre-computed Signal column (60 rows)."""
    dates = pd.date_range("2026-01-01", periods=60)
    np.random.seed(42)
    prices = 100.0 * np.cumprod(1 + np.random.normal(0.001, 0.02, 60))
    df = pd.DataFrame({
        "Open": prices * 0.99,
        "High": prices * 1.01,
        "Low": prices * 0.98,
        "Close": prices,
        "Volume": [10000] * 60,
        "Signal": 0,
    }, index=dates)
    df.iloc[5, df.columns.get_loc("Signal")] = 1
    df.iloc[30, df.columns.get_loc("Signal")] = -1
    df.iloc[45, df.columns.get_loc("Signal")] = 1
    return df


@pytest.fixture
def sample_returns():
    """Synthetic daily return series (100 rows)."""
    np.random.seed(42)
    return pd.Series(np.random.normal(0.001, 0.02, 100), name="returns")
