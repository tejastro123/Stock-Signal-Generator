import numpy as np
import pandas as pd
import pytest
from indicators import IndicatorEngine
from errors import InsufficientDataError

def test_insufficient_data_error():
    # If the input DataFrame has fewer rows than the lookback windows, it should raise InsufficientDataError
    engine = IndicatorEngine(
        short_window=10, long_window=20,
        rsi_window=5, macd_fast=5, macd_slow=8, macd_signal=3,
        bb_window=5, tenkan_window=3, kijun_window=5,
        senkou_span_b_window=10, chikou_span_window=3,
        mr_window=5, mom_window=3,
    )
    df = pd.DataFrame({"Close": [10.0] * 5})
    
    with pytest.raises(InsufficientDataError) as excinfo:
        engine.compute(df)
    
    assert "Insufficient data" in str(excinfo.value)
    assert excinfo.value.required_rows == 20
    assert excinfo.value.actual_rows == 5


def test_constant_prices():
    # If price is constant, SMA, EMA, Bollinger Mid, and Mean Reversion Mean should equal that constant
    engine = IndicatorEngine(
        short_window=5,
        long_window=10,
        rsi_window=5,
        macd_fast=5,
        macd_slow=10,
        macd_signal=3,
        bb_window=5,
        tenkan_window=3,
        kijun_window=5,
        senkou_span_b_window=10,
        mr_window=5,
        mom_window=5
    )
    
    # Generate 30 rows of constant price
    dates = pd.date_range("2026-01-01", periods=30)
    df = pd.DataFrame({
        "Open": [100.0] * 30,
        "High": [100.0] * 30,
        "Low": [100.0] * 30,
        "Close": [100.0] * 30,
        "Volume": [1000] * 30
    }, index=dates)
    
    res = engine.compute(df)
    
    # Spot check constant columns
    assert np.allclose(res["SMA_short"].iloc[10:], 100.0)
    assert np.allclose(res["SMA_long"].iloc[10:], 100.0)
    assert np.allclose(res["EMA_short"].iloc[10:], 100.0)
    assert np.allclose(res["EMA_long"].iloc[10:], 100.0)
    assert np.allclose(res["BB_Mid"].iloc[10:], 100.0)
    assert np.allclose(res["MR_Mean"].iloc[10:], 100.0)
    
    # Bollinger standard deviation should be zero, mid should be 100
    assert np.allclose(res["BB_Std"].fillna(0.0), 0.0)
    assert np.allclose(res["BB_Upper"].iloc[10:], 100.0)
    assert np.allclose(res["BB_Lower"].iloc[10:], 100.0)


def test_moving_averages_trend():
    engine = IndicatorEngine(
        short_window=5, long_window=15,
        rsi_window=5, macd_fast=5, macd_slow=10, macd_signal=3,
        bb_window=5, tenkan_window=3, kijun_window=5,
        senkou_span_b_window=10, chikou_span_window=3,
        mr_window=5, mom_window=3,
    )
    
    # Generate an upward trend
    dates = pd.date_range("2026-01-01", periods=30)
    df = pd.DataFrame({"Close": np.linspace(10.0, 30.0, 30)}, index=dates)
    
    res = engine.compute(df)
    
    # In an uptrend, short SMA should lead long SMA (short SMA > long SMA)
    assert res["SMA_short"].iloc[-1] > res["SMA_long"].iloc[-1]
    # EMA short should also exceed EMA long
    assert res["EMA_short"].iloc[-1] > res["EMA_long"].iloc[-1]


def test_rsi_bounds():
    engine = IndicatorEngine(rsi_window=14)
    dates = pd.date_range("2026-01-01", periods=100)
    
    # Simple price cycle to verify RSI is computed and stays in bounds [0, 100]
    prices = 100.0 + 10.0 * np.sin(np.linspace(0, 10 * np.pi, 100))
    df = pd.DataFrame({"Close": prices}, index=dates)
    
    res = engine.compute(df)
    
    assert "RSI" in res.columns
    # RSI values should be within the theoretical [0, 100] bounds
    assert res["RSI"].dropna().min() >= 0.0
    assert res["RSI"].dropna().max() <= 100.0


def test_macd_definition():
    engine = IndicatorEngine(macd_fast=12, macd_slow=26, macd_signal=9)
    dates = pd.date_range("2026-01-01", periods=60)
    prices = 100.0 + np.cumsum(np.random.normal(0, 1, 60))
    df = pd.DataFrame({"Close": prices}, index=dates)
    
    res = engine.compute(df)
    
    # Verify MACD line is the difference of Fast and Slow EMAs
    expected_macd = res["EMA_fast"] - res["EMA_slow"]
    assert np.allclose(res["MACD"], expected_macd)
    
    # Verify MACD Hist is difference between MACD line and MACD Signal line
    expected_hist = res["MACD"] - res["MACD_Signal"]
    assert np.allclose(res["MACD_Hist"], expected_hist)


def test_bollinger_bands():
    engine = IndicatorEngine(
        bb_window=5, bb_std=2.0,
        short_window=5, long_window=10,
        rsi_window=5, macd_fast=5, macd_slow=10, macd_signal=3,
        tenkan_window=3, kijun_window=5,
        senkou_span_b_window=10, chikou_span_window=3,
        mr_window=5, mom_window=3,
    )
    dates = pd.date_range("2026-01-01", periods=30)
    prices = [10.0, 12.0, 11.0, 13.0, 12.0, 14.0, 15.0, 13.0, 12.0, 11.0] * 3
    df = pd.DataFrame({"Close": prices}, index=dates)
    
    res = engine.compute(df)
    
    # mid band + 2 std = upper; mid band - 2 std = lower (skip NaN rows from rolling std)
    valid = res["BB_Std"].notna()
    assert np.allclose(res.loc[valid, "BB_Upper"], res.loc[valid, "BB_Mid"] + 2.0 * res.loc[valid, "BB_Std"])
    assert np.allclose(res.loc[valid, "BB_Lower"], res.loc[valid, "BB_Mid"] - 2.0 * res.loc[valid, "BB_Std"])


def test_ichimoku_cloud():
    engine = IndicatorEngine(
        short_window=5, long_window=10,
        rsi_window=5, macd_fast=5, macd_slow=10, macd_signal=3,
        bb_window=5,
        tenkan_window=9,
        kijun_window=26,
        senkou_span_b_window=52,
        chikou_span_window=26,
        mr_window=5, mom_window=3,
    )
    dates = pd.date_range("2026-01-01", periods=100)
    np.random.seed(42)
    prices = 100.0 + np.cumsum(np.random.normal(0, 2, 100))
    df = pd.DataFrame({
        "Open": prices,
        "High": prices + 1.0,
        "Low": prices - 1.0,
        "Close": prices
    }, index=dates)
    
    res = engine.compute(df)
    
    # Tenkan-sen and Kijun-sen should be populated
    assert "Tenkan_sen" in res.columns
    assert "Kijun_sen" in res.columns
    assert "Senkou_Span_A" in res.columns
    assert "Senkou_Span_B" in res.columns
    assert "Chikou_Span" in res.columns
    
    # Check Chikou Span shifts close by lagging span window (backwards)
    # df["Chikou_Span"] = df["Close"].shift(-self.chikou_span_window)
    # The last 26 elements should be NaN (shifted out)
    assert res["Chikou_Span"].iloc[-26:].isna().all()
    # Chikou_Span[i] = Close[i + 26], so dropna gives Close[26:]
    assert np.allclose(res["Chikou_Span"].dropna().values, df["Close"].iloc[26:].values)


def test_mean_reversion_and_momentum():
    engine = IndicatorEngine(
        mr_window=10, mom_window=5,
        short_window=5, long_window=10,
        rsi_window=5, macd_fast=5, macd_slow=10, macd_signal=3,
        bb_window=5, tenkan_window=3, kijun_window=5,
        senkou_span_b_window=10, chikou_span_window=3,
    )
    dates = pd.date_range("2026-01-01", periods=40)
    prices = [10.0] * 40
    # Add an anomaly
    prices[25] = 20.0
    df = pd.DataFrame({"Close": prices}, index=dates)
    
    res = engine.compute(df)
    
    # Mean reversion z-score on anomaly should be highly positive
    assert res["MR_ZScore"].iloc[25] > 2.0
    
    # Momentum ROC at index 30 (where price returns to 10.0, compared to index 25 which was 20.0)
    # mom_window=5: ROC = (Close[30] - Close[25]) / Close[25] * 100 = (10 - 20) / 20 * 100 = -50%
    assert np.isclose(res["Momentum_ROC"].iloc[30], -50.0)
