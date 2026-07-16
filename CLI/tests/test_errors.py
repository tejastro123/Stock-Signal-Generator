import pytest
import pandas as pd
import numpy as np
from errors import (
    QuantPlatformError,
    DataUnavailableError,
    InsufficientDataError,
    StrategyConfigurationError,
    OptimizationError,
    BacktestRunError,
    ExportError,
    ConfigurationError,
)
from data import YFinanceDataProvider


class TestQuantPlatformError:
    def test_str_with_recovery(self):
        err = QuantPlatformError("Test Error", "Try checking settings")
        err_str = str(err)
        assert "QuantPlatformError: Test Error" in err_str
        assert "[Recovery Suggestion] Try checking settings" in err_str

    def test_str_without_recovery(self):
        err = QuantPlatformError("Test Error")
        err_str = str(err)
        assert "QuantPlatformError: Test Error" in err_str
        assert "[Recovery Suggestion]" not in err_str

    def test_message_attribute(self):
        err = QuantPlatformError("msg", "hint")
        assert err.message == "msg"
        assert err.recovery_suggestion == "hint"


class TestDataUnavailableError:
    def test_attributes(self):
        err = DataUnavailableError("INVALID", "1d", "2026-01-01", "2026-01-10", "HTTP 404")
        assert err.symbol == "INVALID"
        assert err.interval == "1d"
        assert err.start == "2026-01-01"
        assert err.end == "2026-01-10"
        assert "INVALID" in err.message
        assert "HTTP 404" in err.message
        assert "active internet connection" in err.recovery_suggestion

    def test_without_reason(self):
        err = DataUnavailableError("AAPL", "1d", "2026-01-01", "2026-06-01")
        assert "Reason:" not in err.message
        assert err.symbol == "AAPL"


class TestInsufficientDataError:
    def test_attributes(self):
        err = InsufficientDataError("AAPL", 50, 10)
        assert err.symbol == "AAPL"
        assert err.required_rows == 50
        assert err.actual_rows == 10
        assert "50" in err.message
        assert "10" in err.message
        assert "earlier --start date" in err.recovery_suggestion


class TestStrategyConfigurationError:
    def test_basic(self):
        err = StrategyConfigurationError("Invalid param value")
        assert "Invalid param value" in err.message

    def test_with_param_name(self):
        err = StrategyConfigurationError("Bad value", param_name="rsi_window")
        assert err.param_name == "rsi_window"
        assert "rsi_window" in err.recovery_suggestion


class TestOptimizationError:
    def test_default_recovery(self):
        err = OptimizationError("No valid combinations found")
        assert "parameter grid" in err.recovery_suggestion

    def test_custom_recovery(self):
        err = OptimizationError("Failed", recovery_suggestion="Try fewer folds")
        assert "fewer folds" in err.recovery_suggestion


class TestBacktestRunError:
    def test_default_recovery(self):
        err = BacktestRunError("Simulation failed")
        assert "overlapping date ranges" in err.recovery_suggestion

    def test_custom_recovery(self):
        err = BacktestRunError("Empty data", recovery_suggestion="Check symbols")
        assert "Check symbols" in err.recovery_suggestion


class TestExportError:
    def test_with_format(self):
        err = ExportError("Write failed", format_type="xlsx")
        assert err.format_type == "xlsx"
        assert "xlsx" in err.recovery_suggestion

    def test_without_format(self):
        err = ExportError("Disk full")
        assert "output directory" in err.recovery_suggestion


class TestConfigurationError:
    def test_with_source(self):
        err = ConfigurationError("Invalid YAML", source="config.yaml")
        assert err.source == "config.yaml"

    def test_default_recovery(self):
        err = ConfigurationError("Bad config")
        assert "YAML/JSON" in err.recovery_suggestion


class TestDataCleanerValidation:
    def test_data_cleaner_validation(self):
        provider = YFinanceDataProvider(use_cache=False)
        dates = pd.date_range("2026-01-01", periods=5)
        df = pd.DataFrame({
            "Open":  [10.0, 11.0, 12.0, 13.0, 14.0],
            "High":  [10.5, 11.5, 12.5, 13.5, 14.5],
            "Low":   [9.5,  10.5, 11.5, 13.2, 13.5],
            "Close": [10.2, 11.2, 13.0, 12.8, 14.2],
            "Volume": [100] * 5
        }, index=dates)
        cleaned = provider.clean_and_validate_data(df, "TEST")
        assert cleaned["High"].iloc[2] == 13.0
        assert cleaned["Low"].iloc[3] == 12.8

    def test_data_cleaner_interpolation(self):
        provider = YFinanceDataProvider(use_cache=False)
        dates = pd.date_range("2026-01-01", periods=5)
        df = pd.DataFrame({
            "Open":  [10.0, np.nan, 12.0, 13.0, 14.0],
            "High":  [10.5, np.nan, 12.5, 13.5, 14.5],
            "Low":   [9.5,  np.nan, 11.5, 12.5, 13.5],
            "Close": [10.2, np.nan, 12.2, 13.2, 14.2],
        }, index=dates)
        cleaned = provider.clean_and_validate_data(df, "TEST")
        assert cleaned["Close"].iloc[1] == 10.2
        assert not cleaned.isna().any().any()
