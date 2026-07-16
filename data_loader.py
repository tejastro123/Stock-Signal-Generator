from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

DB_PATH = ".cache/stock_cache.db"

class DataLoader:
    @staticmethod
    def _get_connection() -> sqlite3.Connection:
        """Returns a connection to the SQLite database, ensuring directory exists."""
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        return sqlite3.connect(DB_PATH)

    @classmethod
    def fetch_data(
        cls,
        symbol: str,
        start: str,
        end: str,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetches stock data for a given symbol and date range.
        Uses a local SQLite database to cache queries to avoid hitting yfinance repeatedly.
        """
        symbol = symbol.upper().strip()
        
        # Parse dates to normalize comparison
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        
        # Check cache
        if use_cache:
            try:
                df_cached = cls._load_from_cache(symbol, start_dt, end_dt)
                if df_cached is not None and not df_cached.empty:
                    logger.info("Loaded cached data for %s from %s to %s", symbol, start, end)
                    return df_cached
            except Exception as e:
                logger.warning("Failed to load cached data for %s: %s. Downloading instead.", symbol, e)

        # Download if not cached
        logger.info("Downloading %s from %s to %s...", symbol, start, end)
        try:
            data = yf.download(
                symbol,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
            )
        except Exception as e:
            logger.exception("Download failed for %s", symbol)
            raise RuntimeError(f"Unable to download data: {e}")

        if data.empty:
            raise ValueError(f"Downloaded dataframe for {symbol} is empty.")

        # Clean multi-index columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Standardize column naming to Capitalized
        data.columns = [col.capitalize() for col in data.columns]

        # Ensure Close column is present and properly mapped
        required = {"Close"}
        if not required.issubset(data.columns):
            possible_close = [c for c in data.columns if c.lower() in ("close", "adj close")]
            if possible_close:
                data = data.rename(columns={possible_close[0]: "Close"})
            else:
                raise ValueError(f"Missing required 'Close' column. Available columns: {list(data.columns)}")

        # Ensure index is DatetimeIndex
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)

        # Save to cache
        if use_cache:
            try:
                cls._save_to_cache(symbol, data)
            except Exception as e:
                logger.warning("Failed to cache data for %s: %s", symbol, e)

        # Filter to requested range for consistency
        return data.loc[start_dt:end_dt]

    @classmethod
    def _load_from_cache(cls, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame | None:
        """Loads data from cache if the cached range covers the requested range."""
        if not os.path.exists(DB_PATH):
            return None

        with cls._get_connection() as conn:
            # Check if symbol is in table
            cursor = conn.cursor()
            cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='stock_data';"
            )
            if not cursor.fetchone():
                return None

            # Get date range of cached data for symbol
            query = "SELECT MIN(Date) as min_dt, MAX(Date) as max_dt FROM stock_data WHERE Symbol = ?"
            res = pd.read_sql_query(query, conn, params=[symbol])
            if res.empty or res.iloc[0]["min_dt"] is None:
                return None

            min_dt = pd.to_datetime(res.iloc[0]["min_dt"])
            max_dt = pd.to_datetime(res.iloc[0]["max_dt"])

            # Check if requested start and end fall within cached data limits
            # Adding 1-2 days buffer for timezone/market-close issues
            if min_dt <= start + pd.Timedelta(days=2) and max_dt >= end - pd.Timedelta(days=2):
                # Retrieve from database
                select_query = """
                    SELECT Date, Open, High, Low, Close, Volume 
                    FROM stock_data 
                    WHERE Symbol = ? AND Date >= ? AND Date <= ?
                    ORDER BY Date ASC
                """
                df = pd.read_sql_query(
                    select_query,
                    conn,
                    params=[symbol, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")],
                    parse_dates=["Date"]
                )
                if not df.empty:
                    df.set_index("Date", inplace=True)
                    # Capitalize columns
                    df.columns = [c.capitalize() for c in df.columns]
                    return df
        return None

    @classmethod
    def _save_to_cache(cls, symbol: str, df: pd.DataFrame):
        """Saves a dataframe to the SQLite database."""
        with cls._get_connection() as conn:
            # Check if we need to create the table structure
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS stock_data (
                    Symbol TEXT,
                    Date TEXT,
                    Open REAL,
                    High REAL,
                    Low REAL,
                    Close REAL,
                    Volume REAL,
                    PRIMARY KEY (Symbol, Date)
                )
            """)
            conn.commit()

            # Prepare dataframe for inserting
            df_to_save = df.copy()
            df_to_save["Symbol"] = symbol
            df_to_save = df_to_save.reset_index()
            df_to_save["Date"] = df_to_save["Date"].dt.strftime("%Y-%m-%d")

            # Only keep standard columns
            cols = ["Symbol", "Date", "Open", "High", "Low", "Close", "Volume"]
            # Filter if any of these columns are missing in the source
            available_cols = [c for c in cols if c in df_to_save.columns]
            df_to_save = df_to_save[available_cols]

            # Write using UPSERT logic or insert ignore
            # We can write chunk-by-chunk to handle existing records
            for _, row in df_to_save.iterrows():
                try:
                    cursor.execute("""
                        INSERT OR REPLACE INTO stock_data (Symbol, Date, Open, High, Low, Close, Volume)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        row["Symbol"],
                        row["Date"],
                        row.get("Open", None),
                        row.get("High", None),
                        row.get("Low", None),
                        row.get("Close", None),
                        row.get("Volume", None)
                    ))
                except Exception as e:
                    logger.debug("Failed to insert row: %s", e)
            conn.commit()
