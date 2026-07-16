"""Technical indicator computation engine."""

from __future__ import annotations

import numpy as np
import pandas as pd


class IndicatorEngine:
    """Computes technical analysis indicators on a DataFrame."""

    def __init__(
        self,
        short_window: int = 20,
        long_window: int = 50,
        rsi_window: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        bb_window: int = 20,
        bb_std: float = 2.0,
        tenkan_window: int = 9,
        kijun_window: int = 26,
        senkou_span_b_window: int = 52,
        chikou_span_window: int = 26,
        mr_window: int = 20,
        mom_window: int = 10,
    ) -> None:
        """Initializes the IndicatorEngine with window sizes.

        Args:
            short_window: Lookback period for short SMA/EMA.
            long_window: Lookback period for long SMA/EMA.
            rsi_window: Lookback period for Relative Strength Index.
            macd_fast: Period for fast EMA in MACD.
            macd_slow: Period for slow EMA in MACD.
            macd_signal: Period for signal line in MACD.
            bb_window: Period for Bollinger Bands moving average.
            bb_std: Number of standard deviations for Bollinger Bands.
            tenkan_window: Conversion line period for Ichimoku Cloud.
            kijun_window: Base line period for Ichimoku Cloud.
            senkou_span_b_window: Leading Span B period for Ichimoku Cloud.
            chikou_span_window: Lagging span period for Ichimoku Cloud.
            mr_window: Lookback period for Mean Reversion z-score.
            mom_window: Lookback period for Momentum ROC.
        """
        self.short_window = short_window
        self.long_window = long_window
        self.rsi_window = rsi_window
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.bb_window = bb_window
        self.bb_std = bb_std
        self.tenkan_window = tenkan_window
        self.kijun_window = kijun_window
        self.senkou_span_b_window = senkou_span_b_window
        self.chikou_span_window = chikou_span_window
        self.mr_window = mr_window
        self.mom_window = mom_window

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes and appends all indicators to the input DataFrame.

        Args:
            df: Input DataFrame containing historical stock data. Must contain
              a 'Close' column.

        Returns:
            A copy of the DataFrame with computed indicator columns.
        """
        required_rows = max(
            self.short_window,
            self.long_window,
            self.rsi_window,
            self.macd_slow,
            self.bb_window,
            self.tenkan_window,
            self.kijun_window,
            self.senkou_span_b_window,
            self.chikou_span_window,
            self.mr_window,
            self.mom_window,
        )
        if len(df) < required_rows:
            from errors import InsufficientDataError
            raise InsufficientDataError("dataset", required_rows, len(df))

        df = df.copy()

        # 1. Moving Averages
        df["SMA_short"] = (
            df["Close"].rolling(window=self.short_window, min_periods=1).mean()
        )
        df["SMA_long"] = (
            df["Close"].rolling(window=self.long_window, min_periods=1).mean()
        )
        df["EMA_short"] = (
            df["Close"].ewm(span=self.short_window, adjust=False).mean()
        )
        df["EMA_long"] = (
            df["Close"].ewm(span=self.long_window, adjust=False).mean()
        )

        # 2. Relative Strength Index (RSI)
        delta = df["Close"].diff()
        gain = (
            delta.clip(lower=0).ewm(alpha=1 / self.rsi_window, adjust=False).mean()
        )
        loss = (
            -delta.clip(upper=0)
            .ewm(alpha=1 / self.rsi_window, adjust=False)
            .mean()
        )
        rs = gain / (loss + 1e-10)
        df["RSI"] = 100 - (100 / (1 + rs))

        # 3. MACD
        df["EMA_fast"] = (
            df["Close"].ewm(span=self.macd_fast, adjust=False).mean()
        )
        df["EMA_slow"] = (
            df["Close"].ewm(span=self.macd_slow, adjust=False).mean()
        )
        df["MACD"] = df["EMA_fast"] - df["EMA_slow"]
        df["MACD_Signal"] = (
            df["MACD"].ewm(span=self.macd_signal, adjust=False).mean()
        )
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        # 4. Bollinger Bands
        df["BB_Mid"] = (
            df["Close"].rolling(window=self.bb_window, min_periods=1).mean()
        )
        df["BB_Std"] = (
            df["Close"].rolling(window=self.bb_window, min_periods=1).std()
        )
        df["BB_Upper"] = df["BB_Mid"] + (self.bb_std * df["BB_Std"])
        df["BB_Lower"] = df["BB_Mid"] - (self.bb_std * df["BB_Std"])

        # 5. Ichimoku Cloud
        high_col = df["High"] if "High" in df.columns else df["Close"]
        low_col = df["Low"] if "Low" in df.columns else df["Close"]

        high_tenkan = high_col.rolling(window=self.tenkan_window, min_periods=1).max()
        low_tenkan = low_col.rolling(window=self.tenkan_window, min_periods=1).min()
        df["Tenkan_sen"] = (high_tenkan + low_tenkan) / 2

        high_kijun = high_col.rolling(window=self.kijun_window, min_periods=1).max()
        low_kijun = low_col.rolling(window=self.kijun_window, min_periods=1).min()
        df["Kijun_sen"] = (high_kijun + low_kijun) / 2

        # Plotted kijun_window periods ahead (default 26)
        df["Senkou_Span_A"] = (
            ((df["Tenkan_sen"] + df["Kijun_sen"]) / 2)
            .shift(self.kijun_window)
            .bfill()
        )

        high_span_b = high_col.rolling(
            window=self.senkou_span_b_window, min_periods=1
        ).max()
        low_span_b = low_col.rolling(
            window=self.senkou_span_b_window, min_periods=1
        ).min()
        df["Senkou_Span_B"] = (
            ((high_span_b + low_span_b) / 2)
            .shift(self.kijun_window)
            .bfill()
        )

        # Plotted chikou_span_window periods behind (default 26)
        df["Chikou_Span"] = df["Close"].shift(-self.chikou_span_window)

        # 6. Mean Reversion (Z-Score of price vs moving average)
        df["MR_Mean"] = (
            df["Close"].rolling(window=self.mr_window, min_periods=1).mean()
        )
        df["MR_Std"] = (
            df["Close"].rolling(window=self.mr_window, min_periods=1).std()
        )
        df["MR_ZScore"] = (df["Close"] - df["MR_Mean"]) / (df["MR_Std"] + 1e-10)

        # 7. Momentum (Rate of Change - ROC)
        df["Momentum_ROC"] = (
            (df["Close"] - df["Close"].shift(self.mom_window))
            .divide(df["Close"].shift(self.mom_window) + 1e-10)
            .multiply(100)
            .fillna(0.0)
        )

        return df
