from __future__ import annotations

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

def compute_indicators(
    df: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 50,
    rsi_window: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    bb_window: int = 20,
    bb_std: float = 2.0,
    atr_window: int = 14
) -> pd.DataFrame:
    """
    Calculates technical indicators for strategy generation and ML features.
    """
    df = df.copy()
    
    # 1. Moving Averages
    df["SMA_short"] = df["Close"].rolling(window=short_window, min_periods=1).mean()
    df["SMA_long"] = df["Close"].rolling(window=long_window, min_periods=1).mean()
    df["EMA_short"] = df["Close"].ewm(span=short_window, adjust=False).mean()
    df["EMA_long"] = df["Close"].ewm(span=long_window, adjust=False).mean()
    
    # 2. Wilder's RSI (Exponential Moving Average formulation)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/rsi_window, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/rsi_window, adjust=False).mean()
    rs = gain / (loss + 1e-10)
    df["RSI"] = 100 - (100 / (1 + rs))
    
    # 3. MACD
    df["EMA_fast"] = df["Close"].ewm(span=macd_fast, adjust=False).mean()
    df["EMA_slow"] = df["Close"].ewm(span=macd_slow, adjust=False).mean()
    df["MACD"] = df["EMA_fast"] - df["EMA_slow"]
    df["MACD_Signal"] = df["MACD"].ewm(span=macd_signal, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    
    # 4. Bollinger Bands
    df["BB_Middle"] = df["Close"].rolling(window=bb_window, min_periods=1).mean()
    df["BB_Std"] = df["Close"].rolling(window=bb_window, min_periods=1).std().fillna(0)
    df["BB_Upper"] = df["BB_Middle"] + (bb_std * df["BB_Std"])
    df["BB_Lower"] = df["BB_Middle"] - (bb_std * df["BB_Std"])
    
    # 5. Average True Range (ATR)
    if "High" in df.columns and "Low" in df.columns:
        high = df["High"]
        low = df["Low"]
        close_prev = df["Close"].shift(1)
        
        tr1 = high - low
        tr2 = (high - close_prev).abs()
        tr3 = (low - close_prev).abs()
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["ATR"] = tr.rolling(window=atr_window, min_periods=1).mean()
    else:
        df["ATR"] = df["Close"].rolling(window=atr_window, min_periods=1).std().fillna(0)
        
    return df


def generate_lag_features(df: pd.DataFrame, lags: list[int] = [1, 2, 3, 5, 10]) -> pd.DataFrame:
    """
    Generates lagged return features and rolling volatility for machine learning models.
    """
    df = df.copy()
    
    # Target and predictor base
    df["Daily_Return"] = df["Close"].pct_change()
    
    # Generate lag features
    for lag in lags:
        df[f"Return_Lag_{lag}"] = df["Daily_Return"].shift(lag)
        df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)
        
    # Volatility and Volume features
    df["Vol_10d"] = df["Daily_Return"].rolling(window=10).std().fillna(0)
    df["Vol_20d"] = df["Daily_Return"].rolling(window=20).std().fillna(0)
    
    if "Volume" in df.columns:
        df["Volume_Ratio"] = df["Volume"] / df["Volume"].rolling(window=20).mean().fillna(1.0)
        df["Volume_Lag_1"] = df["Volume"].shift(1)
        
    return df


def generate_signals(
    df: pd.DataFrame,
    strategy_type: str,
    rsi_lower: float = 30.0,
    rsi_upper: float = 70.0
) -> pd.DataFrame:
    """
    Generates strategy specific Buy (1) and Sell (-1) triggers.
    """
    df = df.copy()
    df["Signal"] = 0
    
    strategy_type = strategy_type.lower().strip()
    
    if strategy_type == "sma_crossover":
        buy = (df["SMA_short"] > df["SMA_long"]) & (df["SMA_short"].shift(1) <= df["SMA_long"].shift(1))
        sell = (df["SMA_short"] < df["SMA_long"]) & (df["SMA_short"].shift(1) >= df["SMA_long"].shift(1))
        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        
    elif strategy_type == "ema_crossover":
        buy = (df["EMA_short"] > df["EMA_long"]) & (df["EMA_short"].shift(1) <= df["EMA_long"].shift(1))
        sell = (df["EMA_short"] < df["EMA_long"]) & (df["EMA_short"].shift(1) >= df["EMA_long"].shift(1))
        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        
    elif strategy_type == "rsi":
        buy = (df["RSI"] < rsi_lower) & (df["RSI"].shift(1) >= rsi_lower)
        sell = (df["RSI"] > rsi_upper) & (df["RSI"].shift(1) <= rsi_upper)
        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        
    elif strategy_type == "macd":
        buy = (df["MACD"] > df["MACD_Signal"]) & (df["MACD"].shift(1) <= df["MACD_Signal"].shift(1))
        sell = (df["MACD"] < df["MACD_Signal"]) & (df["MACD"].shift(1) >= df["MACD_Signal"].shift(1))
        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        
    else:
        # For ML or custom externally-managed strategies, signals are set elsewhere
        pass
        
    return df
