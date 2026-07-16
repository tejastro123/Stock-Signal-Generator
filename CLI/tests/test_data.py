import numpy as np
import pandas as pd
import pytest
from data import resample_ohlcv, YFinanceDataProvider


def _make_ohlcv(n=30, freq="1D", start="2026-01-01"):
    dates = pd.date_range(start, periods=n, freq=freq)
    np.random.seed(42)
    prices = 100.0 + np.cumsum(np.random.normal(0, 1, n))
    return pd.DataFrame({
        "Open": prices - 0.5,
        "High": prices + 1.0,
        "Low": prices - 1.0,
        "Close": prices,
        "Volume": [10000] * n,
    }, index=dates)


class TestResampleOHLCV:
    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        result = resample_ohlcv(df, "5D")
        assert result.empty

    def test_basic_resample(self):
        df = _make_ohlcv(n=10, freq="D")
        result = resample_ohlcv(df, "5D")
        # 10 daily bars resampled to 5-day bars = 2 bars
        assert len(result) == 2
        assert "Open" in result.columns
        assert "High" in result.columns
        assert "Low" in result.columns
        assert "Close" in result.columns
        assert "Volume" in result.columns

    def test_open_uses_first(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "Open": [10.0, 11.0, 12.0, 13.0, 14.0],
            "High": [15.0, 15.0, 15.0, 15.0, 15.0],
            "Low": [5.0, 5.0, 5.0, 5.0, 5.0],
            "Close": [12.0, 12.0, 12.0, 12.0, 12.0],
            "Volume": [100] * 5,
        }, index=dates)
        result = resample_ohlcv(df, "5D")
        assert result["Open"].iloc[0] == 10.0  # first value

    def test_high_uses_max(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "Open": [10.0] * 5,
            "High": [11.0, 15.0, 12.0, 13.0, 14.0],
            "Low": [9.0] * 5,
            "Close": [10.0] * 5,
            "Volume": [100] * 5,
        }, index=dates)
        result = resample_ohlcv(df, "5D")
        assert result["High"].iloc[0] == 15.0  # max value

    def test_low_uses_min(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "Open": [10.0] * 5,
            "High": [12.0] * 5,
            "Low": [9.0, 7.0, 8.0, 9.0, 10.0],
            "Close": [10.0] * 5,
            "Volume": [100] * 5,
        }, index=dates)
        result = resample_ohlcv(df, "5D")
        assert result["Low"].iloc[0] == 7.0  # min value

    def test_volume_sums(self):
        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "Open": [10.0] * 5,
            "High": [11.0] * 5,
            "Low": [9.0] * 5,
            "Close": [10.0] * 5,
            "Volume": [100, 200, 300, 400, 500],
        }, index=dates)
        result = resample_ohlcv(df, "5D")
        assert result["Volume"].iloc[0] == 1500

    def test_drops_nan_close(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        df = pd.DataFrame({
            "Open": [10.0] * 10,
            "High": [11.0] * 10,
            "Low": [9.0] * 10,
            "Close": [10.0, np.nan, 10.0, 10.0, np.nan, 10.0, 10.0, 10.0, 10.0, 10.0],
            "Volume": [100] * 10,
        }, index=dates)
        result = resample_ohlcv(df, "3D")
        # Any period where Close was entirely NaN should be dropped
        assert not result["Close"].isna().any()


class TestCleanAndValidateData:
    def setup_method(self):
        self.provider = YFinanceDataProvider(use_cache=False)

    def test_corrects_high_anomaly(self):
        dates = pd.date_range("2026-01-01", periods=3)
        df = pd.DataFrame({
            "Open":  [10.0, 11.0, 12.0],
            "High":  [10.0, 11.0, 12.0],  # High < Close
            "Low":   [9.0, 10.0, 11.0],
            "Close": [10.5, 11.5, 12.5],
        }, index=dates)
        cleaned = self.provider.clean_and_validate_data(df, "TEST")
        assert cleaned["High"].iloc[0] == 10.5  # corrected to max
        assert cleaned["High"].iloc[1] == 11.5
        assert cleaned["High"].iloc[2] == 12.5

    def test_corrects_low_anomaly(self):
        dates = pd.date_range("2026-01-01", periods=3)
        df = pd.DataFrame({
            "Open":  [10.0, 11.0, 12.0],
            "High":  [11.0, 12.0, 13.0],
            "Low":   [10.5, 11.5, 12.5],  # Low > Open
            "Close": [10.0, 11.0, 12.0],
        }, index=dates)
        cleaned = self.provider.clean_and_validate_data(df, "TEST")
        assert cleaned["Low"].iloc[0] == 10.0  # corrected to min
        assert cleaned["Low"].iloc[1] == 11.0
        assert cleaned["Low"].iloc[2] == 12.0

    def test_ffill_nan(self):
        dates = pd.date_range("2026-01-01", periods=5)
        df = pd.DataFrame({
            "Open":  [10.0, np.nan, 12.0, 13.0, 14.0],
            "High":  [10.5, np.nan, 12.5, 13.5, 14.5],
            "Low":   [9.5,  np.nan, 11.5, 12.5, 13.5],
            "Close": [10.2, np.nan, 12.2, 13.2, 14.2],
        }, index=dates)
        cleaned = self.provider.clean_and_validate_data(df, "TEST")
        assert cleaned["Close"].iloc[1] == 10.2  # forward filled
        assert not cleaned.isna().any().any()

    def test_empty_df_passthrough(self):
        df = pd.DataFrame()
        result = self.provider.clean_and_validate_data(df, "TEST")
        assert result.empty

    def test_no_ohlc_columns(self):
        dates = pd.date_range("2026-01-01", periods=3)
        df = pd.DataFrame({
            "Close": [10.0, 11.0, 12.0],
            "Volume": [100, 200, 300],
        }, index=dates)
        # Should not raise, just skip OHLC sanity check
        result = self.provider.clean_and_validate_data(df, "TEST")
        assert len(result) == 3

    def test_logs_large_gaps(self, caplog):
        dates = pd.date_range("2026-01-01", periods=5)
        # Insert a large gap (30 days) at index 2
        dates_with_gap = pd.DatetimeIndex([
            dates[0], dates[1], dates[1] + pd.Timedelta(days=30),
            dates[3], dates[4],
        ])
        df = pd.DataFrame({
            "Open": [10.0] * 5,
            "High": [11.0] * 5,
            "Low": [9.0] * 5,
            "Close": [10.0] * 5,
            "Volume": [100] * 5,
        }, index=dates_with_gap)
        with caplog.at_level("WARNING"):
            self.provider.clean_and_validate_data(df, "TEST")
        assert any("gaps" in record.message.lower() for record in caplog.records)
