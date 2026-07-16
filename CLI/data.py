"""Data downloading, caching, resampling, and validation system for market data."""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from errors import DataUnavailableError, ConfigurationError

logger = logging.getLogger(__name__)


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resamples OHLCV DataFrame to a different timeframe/frequency.

    Args:
        df: Input DataFrame with DatetimeIndex and OHLCV columns.
        rule: Pandas resample rule/offset alias (e.g. '5min', '1H', '1D').

    Returns:
        Resampled DataFrame.
    """
    if df.empty:
        return df

    # Ensure index is DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    # Standard resampler
    r = df.resample(rule)
    resampled = pd.DataFrame(index=r.indices.keys())

    # Map standard columns
    if "Open" in df.columns:
        resampled["Open"] = r["Open"].first()
    if "High" in df.columns:
        resampled["High"] = r["High"].max()
    if "Low" in df.columns:
        resampled["Low"] = r["Low"].min()
    if "Close" in df.columns:
        resampled["Close"] = r["Close"].last()
    if "Volume" in df.columns:
        resampled["Volume"] = r["Volume"].sum()

    # Drop periods with no trading activity (NaN Close)
    resampled.dropna(subset=["Close"], inplace=True)
    return resampled


class DataProvider(ABC):
    """Abstract base class representing a market data provider."""

    @abstractmethod
    def fetch_data(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "1d",
        cache_ttl: int = 86400,
    ) -> pd.DataFrame:
        """Fetch historical stock price data for a single symbol.

        Args:
            symbol: Stock ticker symbol (e.g., "AAPL").
            start: Start date in YYYY-MM-DD format.
            end: End date in YYYY-MM-DD format.
            interval: Data frequency (e.g., "1d", "5m").
            cache_ttl: Cache Time-to-Live in seconds.

        Returns:
            A pandas DataFrame containing historical price data with at least a
            DatetimeIndex and a 'Close' column.
        """
        pass

    @abstractmethod
    def fetch_multiple_data(
        self,
        symbols: List[str],
        start: str,
        end: str,
        interval: str = "1d",
        cache_ttl: int = 86400,
    ) -> Dict[str, pd.DataFrame]:
        """Fetch historical stock price data for multiple symbols.

        Args:
            symbols: List of stock ticker symbols.
            start: Start date in YYYY-MM-DD format.
            end: End date in YYYY-MM-DD format.
            interval: Data frequency (e.g., "1d", "5m").
            cache_ttl: Cache Time-to-Live in seconds.

        Returns:
            A dictionary mapping symbols to their corresponding DataFrames.
        """
        pass


class YFinanceDataProvider(DataProvider):
    """Downloads historical data from Yahoo Finance and caches it in Parquet format."""

    def __init__(
        self,
        cache_dir: str = ".cache",
        use_cache: bool = True,
    ) -> None:
        """Initializes the YFinanceDataProvider.

        Args:
            cache_dir: Path to cache directory.
            use_cache: Whether to use caching.
        """
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        os.makedirs(self.cache_dir, exist_ok=True)

    def fetch_data(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "1d",
        cache_ttl: int = 86400,
    ) -> pd.DataFrame:
        """Fetch stock market data from Cache or Yahoo Finance.

        Args:
            symbol: Ticker symbol (e.g. "AAPL").
            start: Start date (YYYY-MM-DD).
            end: End date (YYYY-MM-DD).
            interval: Frequency / timeframe (e.g. "1d", "5m", "1h").
            cache_ttl: Cache Time-to-Live in seconds (default 24h).

        Returns:
            DataFrame containing stock metrics.
        """
        symbol = symbol.upper().strip()
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)

        cache_filename = f"{symbol}_{interval}.parquet"
        cache_path = os.path.join(self.cache_dir, cache_filename)

        if self.use_cache and os.path.exists(cache_path):
            try:
                # Check cache Time-to-Live (TTL)
                mtime = os.path.getmtime(cache_path)
                age = time.time() - mtime

                if age <= cache_ttl:
                    df_cached = pd.read_parquet(cache_path)
                    if not df_cached.empty:
                        # Ensure DatetimeIndex
                        if not isinstance(df_cached.index, pd.DatetimeIndex):
                            df_cached.index = pd.to_datetime(df_cached.index)
                        if df_cached.index.tz is not None:
                            df_cached.index = df_cached.index.tz_localize(None)

                        # Verify coverage
                        min_dt = df_cached.index.min()
                        max_dt = df_cached.index.max()

                        # 2 days threshold to handle weekends/holidays coverage
                        tolerance = pd.Timedelta(days=2)
                        if min_dt <= start_dt + tolerance and max_dt >= end_dt - tolerance:
                            logger.info("Loaded cached data for %s from Parquet.", symbol)
                            return df_cached.loc[start_dt:end_dt]
                else:
                    logger.info("Cache expired for %s (age: %.1fh).", symbol, age / 3600.0)
            except Exception as e:
                logger.warning("Failed to load cached Parquet for %s: %s", symbol, e)

        # Cache miss or expired -> Download fresh
        logger.info(
            "Downloading %s (%s) from %s to %s...", symbol, interval, start, end
        )
        try:
            data = yf.download(
                symbol,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=True,
                progress=False,
            )
        except Exception as e:
            logger.exception("Download failed for %s", symbol)
            raise DataUnavailableError(symbol, interval, start, end, str(e)) from e

        if data.empty:
            raise DataUnavailableError(symbol, interval, start, end, "Empty response returned from Yahoo Finance.")

        # Flatten multi-index if required
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data.columns = [col.capitalize() for col in data.columns]

        # Standardize required Close column
        required = {"Close"}
        if not required.issubset(data.columns):
            possible_close = [
                c for c in data.columns if c.lower() in ("close", "adj close")
            ]
            if possible_close:
                data = data.rename(columns={possible_close[0]: "Close"})
            else:
                raise ConfigurationError(
                    f"Missing required 'Close' column in data for '{symbol}'. "
                    f"Available columns: {list(data.columns)}",
                    source="YFinanceDataProvider.fetch_data",
                    recovery_suggestion=(
                        "The downloaded data does not contain a 'Close' column. "
                        "Try a different ticker symbol or date range. If the issue "
                        "persists, Yahoo Finance may have changed its column format."
                    ),
                )

        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
        if data.index.tz is not None:
            data.index = data.index.tz_localize(None)

        # Run Cleaning & Validation
        data = self.clean_and_validate_data(data, symbol)

        # Save to cache
        if self.use_cache:
            try:
                data.to_parquet(cache_path)
            except Exception as e:
                logger.warning("Failed to save cache file for %s: %s", symbol, e)

        return data.loc[start_dt:end_dt]

    def fetch_multiple_data(
        self,
        symbols: List[str],
        start: str,
        end: str,
        interval: str = "1d",
        cache_ttl: int = 86400,
    ) -> Dict[str, pd.DataFrame]:
        """Fetch historical stock price data for multiple symbols.

        Args:
            symbols: List of stock ticker symbols.
            start: Start date in YYYY-MM-DD format.
            end: End date in YYYY-MM-DD format.
            interval: Data frequency (e.g., "1d", "5m").
            cache_ttl: Cache Time-to-Live in seconds.

        Returns:
            A dictionary mapping symbols to their corresponding DataFrames.
        """
        results: Dict[str, pd.DataFrame] = {}
        from tqdm import tqdm
        for sym in tqdm(symbols, desc="Fetching symbol data"):
            try:
                results[sym] = self.fetch_data(
                    sym, start, end, interval=interval, cache_ttl=cache_ttl
                )
            except Exception as e:
                logger.error("Failed to load data for %s: %s", sym, e)
        return results

    def clean_and_validate_data(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Cleans and validates OHLCV price series data.

        Args:
            df: Input DataFrame.
            symbol: Stock symbol.

        Returns:
            Cleaned and validated DataFrame.
        """
        if df.empty:
            return df

        # 1. Date gaps check
        if len(df) > 1:
            time_diffs = pd.Series(df.index).diff().dropna()
            median_diff = time_diffs.median()
            # Warn if any gap is greater than 3.5 times the median duration
            large_gaps = time_diffs[time_diffs > 3.5 * median_diff]
            if not large_gaps.empty:
                logger.warning(
                    "Detected %d gaps in historical timeline for %s (max gap: %s).",
                    len(large_gaps), symbol, large_gaps.max()
                )

        # 2. NaN values check & interpolation
        nan_count = df.isna().sum().sum()
        if nan_count > 0:
            logger.warning(
                "Found %d NaN values in price data for %s. Applying forward-fill / back-fill.",
                nan_count, symbol
            )
            df = df.ffill().bfill()

        # 3. Enforce OHLC sanity rules (High >= Open/Close/Low, Low <= Open/Close/High)
        cols = ["Open", "High", "Low", "Close"]
        if all(col in df.columns for col in cols):
            expected_high = df[cols].max(axis=1)
            expected_low = df[cols].min(axis=1)

            high_anomalies = (df["High"] < expected_high).sum()
            low_anomalies = (df["Low"] > expected_low).sum()

            if high_anomalies > 0 or low_anomalies > 0:
                logger.warning(
                    "Enforced OHLC sanity bounds: corrected %d High/Low values for %s.",
                    high_anomalies + low_anomalies, symbol
                )
                df["High"] = expected_high
                df["Low"] = expected_low

        return df
