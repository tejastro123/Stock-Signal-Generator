"""Technical trading strategies generating buy/sell signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List
import pandas as pd
from dataclasses import replace

from config import StrategyConfig


class Strategy(ABC):
    """Abstract base class representing a trading strategy."""

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates buy/sell signals based on indicator values.

        Args:
            df: DataFrame containing price and technical indicator columns.

        Returns:
            A DataFrame with a 'Signal' column. Signals are 1 (Buy),
            -1 (Sell), or 0 (Hold).
        """
        pass


class SMACrossoverStrategy(Strategy):
    """Simple Moving Average Crossover strategy."""

    def __init__(self, short_window: int = 20, long_window: int = 50) -> None:
        """Initializes the SMACrossoverStrategy.

        Args:
            short_window: The short SMA window.
            long_window: The long SMA window.
        """
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals on SMA short and long crossing points."""
        df = df.copy()
        df["Signal"] = 0

        if "SMA_short" not in df.columns or "SMA_long" not in df.columns:
            raise KeyError(
                "Missing 'SMA_short' or 'SMA_long' column in the DataFrame."
            )

        buy = (df["SMA_short"] > df["SMA_long"]) & (
            df["SMA_short"].shift(1) <= df["SMA_long"].shift(1)
        )
        sell = (df["SMA_short"] < df["SMA_long"]) & (
            df["SMA_short"].shift(1) >= df["SMA_long"].shift(1)
        )

        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        return df


class EMACrossoverStrategy(Strategy):
    """Exponential Moving Average Crossover strategy."""

    def __init__(self, short_window: int = 20, long_window: int = 50) -> None:
        """Initializes the EMACrossoverStrategy.

        Args:
            short_window: The short EMA window.
            long_window: The long EMA window.
        """
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals on EMA short and long crossing points."""
        df = df.copy()
        df["Signal"] = 0

        if "EMA_short" not in df.columns or "EMA_long" not in df.columns:
            raise KeyError(
                "Missing 'EMA_short' or 'EMA_long' column in the DataFrame."
            )

        buy = (df["EMA_short"] > df["EMA_long"]) & (
            df["EMA_short"].shift(1) <= df["EMA_long"].shift(1)
        )
        sell = (df["EMA_short"] < df["EMA_long"]) & (
            df["EMA_short"].shift(1) >= df["EMA_long"].shift(1)
        )

        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        return df


class RSIStrategy(Strategy):
    """Relative Strength Index strategy."""

    def __init__(self, rsi_lower: float = 30.0, rsi_upper: float = 70.0) -> None:
        """Initializes the RSIStrategy.

        Args:
            rsi_lower: Oversold boundary below which is a Buy.
            rsi_upper: Overbought boundary above which is a Sell.
        """
        self.rsi_lower = rsi_lower
        self.rsi_upper = rsi_upper

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals when RSI crosses threshold bounds."""
        df = df.copy()
        df["Signal"] = 0

        if "RSI" not in df.columns:
            raise KeyError("Missing 'RSI' column in the DataFrame.")

        buy = (df["RSI"] < self.rsi_lower) & (df["RSI"].shift(1) >= self.rsi_lower)
        sell = (df["RSI"] > self.rsi_upper) & (df["RSI"].shift(1) <= self.rsi_upper)

        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        return df


class MACDStrategy(Strategy):
    """Moving Average Convergence Divergence crossover strategy."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals when MACD line crosses MACD Signal line."""
        df = df.copy()
        df["Signal"] = 0

        if "MACD" not in df.columns or "MACD_Signal" not in df.columns:
            raise KeyError(
                "Missing 'MACD' or 'MACD_Signal' column in the DataFrame."
            )

        buy = (df["MACD"] > df["MACD_Signal"]) & (
            df["MACD"].shift(1) <= df["MACD_Signal"].shift(1)
        )
        sell = (df["MACD"] < df["MACD_Signal"]) & (
            df["MACD"].shift(1) >= df["MACD_Signal"].shift(1)
        )

        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        return df


class BollingerBandsStrategy(Strategy):
    """Bollinger Bands oversold / overbought crossover strategy."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals when price crosses outer bands."""
        df = df.copy()
        df["Signal"] = 0

        if "BB_Lower" not in df.columns or "BB_Upper" not in df.columns:
            raise KeyError("Missing Bollinger Bands columns in the DataFrame.")

        # Crossover entry/exit
        buy = (df["Close"] < df["BB_Lower"]) & (df["Close"].shift(1) >= df["BB_Lower"].shift(1))
        sell = (df["Close"] > df["BB_Upper"]) & (df["Close"].shift(1) <= df["BB_Upper"].shift(1))

        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        return df


class IchimokuCloudStrategy(Strategy):
    """Ichimoku Cloud strategy.

    Buys when price is above cloud and Conversion line crosses Base line from below.
    Sells when price is below cloud and Conversion line crosses Base line from above.
    """

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals using Cloud filter and Tenkan/Kijun crossover."""
        df = df.copy()
        df["Signal"] = 0

        required = {"Tenkan_sen", "Kijun_sen", "Senkou_Span_A", "Senkou_Span_B"}
        if not required.issubset(df.columns):
            raise KeyError("Missing Ichimoku Cloud columns in the DataFrame.")

        above_cloud = (df["Close"] > df["Senkou_Span_A"]) & (df["Close"] > df["Senkou_Span_B"])
        below_cloud = (df["Close"] < df["Senkou_Span_A"]) & (df["Close"] < df["Senkou_Span_B"])

        tenkan_cross_above = (df["Tenkan_sen"] > df["Kijun_sen"]) & (
            df["Tenkan_sen"].shift(1) <= df["Kijun_sen"].shift(1)
        )
        tenkan_cross_below = (df["Tenkan_sen"] < df["Kijun_sen"]) & (
            df["Tenkan_sen"].shift(1) >= df["Kijun_sen"].shift(1)
        )

        buy = above_cloud & tenkan_cross_above
        sell = below_cloud & tenkan_cross_below

        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        return df


class MeanReversionStrategy(Strategy):
    """Mean Reversion strategy using Z-Score bounds."""

    def __init__(self, threshold: float = 2.0) -> None:
        """Initializes the MeanReversionStrategy.

        Args:
            threshold: Standard deviations (Z-score) threshold for signals.
        """
        self.threshold = threshold

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals when z-score crosses outer threshold bounds."""
        df = df.copy()
        df["Signal"] = 0

        if "MR_ZScore" not in df.columns:
            raise KeyError("Missing 'MR_ZScore' column in the DataFrame.")

        buy = (df["MR_ZScore"] < -self.threshold) & (df["MR_ZScore"].shift(1) >= -self.threshold)
        sell = (df["MR_ZScore"] > self.threshold) & (df["MR_ZScore"].shift(1) <= self.threshold)

        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        return df


class MomentumStrategy(Strategy):
    """Momentum strategy using Rate of Change (ROC) crossover of 0."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals when ROC crosses the zero line."""
        df = df.copy()
        df["Signal"] = 0

        if "Momentum_ROC" not in df.columns:
            raise KeyError("Missing 'Momentum_ROC' column in the DataFrame.")

        buy = (df["Momentum_ROC"] > 0) & (df["Momentum_ROC"].shift(1) <= 0)
        sell = (df["Momentum_ROC"] < 0) & (df["Momentum_ROC"].shift(1) >= 0)

        df.loc[buy, "Signal"] = 1
        df.loc[sell, "Signal"] = -1
        return df


class CompositeStrategy(Strategy):
    """Composite strategy that combines multiple strategies with AND/OR logic."""

    def __init__(self, strategies: List[Strategy], operation: str = "AND") -> None:
        """Initializes the CompositeStrategy.

        Args:
            strategies: List of strategies to combine.
            operation: Combination logic: "AND" or "OR".
        """
        self.strategies = strategies
        self.operation = operation.upper()

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generates signals combining sub-strategy signals with logic gates."""
        if not self.strategies:
            df = df.copy()
            df["Signal"] = 0
            return df

        df = df.copy()
        sub_dfs = [strat.generate_signals(df) for strat in self.strategies]

        df["Signal"] = 0
        if self.operation == "AND":
            buys = pd.concat([s["Signal"] == 1 for s in sub_dfs], axis=1).all(axis=1)
            sells = pd.concat([s["Signal"] == -1 for s in sub_dfs], axis=1).all(axis=1)
        else:  # OR
            buys = pd.concat([s["Signal"] == 1 for s in sub_dfs], axis=1).any(axis=1)
            sells = pd.concat([s["Signal"] == -1 for s in sub_dfs], axis=1).any(axis=1)

        df.loc[buys, "Signal"] = 1
        df.loc[sells, "Signal"] = -1
        return df


def get_strategy(config: StrategyConfig) -> Strategy:
    """Strategy factory function.

    Args:
        config: Configuration details specifying strategy name and parameters.

    Returns:
        An instance of the requested Strategy.

    Raises:
        ValueError: If config.strategy_type is not a recognized strategy.
    """
    strategy_name = config.strategy_type.lower().strip()

    if strategy_name.startswith("composite:"):
        sub_names = strategy_name.split(":")[1].split(",")
        sub_strats: List[Strategy] = []
        for s_name in sub_names:
            sub_config = replace(config, strategy_type=s_name)
            sub_strats.append(get_strategy(sub_config))
        return CompositeStrategy(sub_strats, "AND")

    if strategy_name == "sma_crossover":
        return SMACrossoverStrategy(config.short_window, config.long_window)
    elif strategy_name == "ema_crossover":
        return EMACrossoverStrategy(config.short_window, config.long_window)
    elif strategy_name == "rsi":
        return RSIStrategy(config.rsi_lower, config.rsi_upper)
    elif strategy_name == "macd":
        return MACDStrategy()
    elif strategy_name == "bollinger_bands":
        return BollingerBandsStrategy()
    elif strategy_name == "ichimoku":
        return IchimokuCloudStrategy()
    elif strategy_name == "mean_reversion":
        return MeanReversionStrategy(config.mr_threshold)
    elif strategy_name == "momentum":
        return MomentumStrategy()
    else:
        raise ValueError(f"Unknown strategy type: {config.strategy_type}")
