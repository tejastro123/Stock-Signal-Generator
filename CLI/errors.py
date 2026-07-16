"""Custom exceptions for the Quantitative Trading Platform.

Exception hierarchy:
    QuantPlatformError (base)
    ├── DataUnavailableError       - market data download/cache failures
    ├── InsufficientDataError      - not enough bars for indicators
    ├── StrategyConfigurationError - invalid strategy parameters
    ├── OptimizationError          - grid search / walk-forward failures
    ├── BacktestRunError           - simulation execution failures
    ├── ExportError                - report/plot export failures
    └── ConfigurationError         - general config loading/validation errors
"""

from __future__ import annotations


class QuantPlatformError(Exception):
    """Base exception for all errors in the Quantitative Trading Platform.

    Provides a user-friendly message and suggestions for recovery.
    """
    def __init__(self, message: str, recovery_suggestion: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.recovery_suggestion = recovery_suggestion

    def __str__(self) -> str:
        base_msg = f"{self.__class__.__name__}: {self.message}"
        if self.recovery_suggestion:
            base_msg += f"\n[Recovery Suggestion] {self.recovery_suggestion}"
        return base_msg


class DataUnavailableError(QuantPlatformError):
    """Raised when market data cannot be downloaded or found in cache."""
    def __init__(
        self,
        symbol: str,
        interval: str,
        start: str,
        end: str,
        reason: str = "",
    ) -> None:
        self.symbol = symbol
        self.interval = interval
        self.start = start
        self.end = end

        msg = (
            f"Market data is unavailable for symbol '{symbol}' "
            f"(interval: {interval}) from {start} to {end}."
        )
        if reason:
            msg += f" Reason: {reason}"
        suggestion = (
            f"Please verify that the ticker '{symbol}' is valid and spelled correctly, "
            "ensure you have an active internet connection, or try a different "
            "date range/interval."
        )
        super().__init__(msg, suggestion)


class InsufficientDataError(QuantPlatformError):
    """Raised when there is not enough historical data to compute indicators or run a backtest."""
    def __init__(self, symbol: str, required_rows: int, actual_rows: int) -> None:
        self.symbol = symbol
        self.required_rows = required_rows
        self.actual_rows = actual_rows

        msg = (
            f"Insufficient data for symbol '{symbol}'. "
            f"Required at least {required_rows} bars, but only found {actual_rows}."
        )
        suggestion = (
            "Increase your backtest date range (e.g. set an earlier --start date), "
            "decrease lookback windows of indicators (e.g. --short, --long, --rsi-window), "
            "or choose an asset with more historical data."
        )
        super().__init__(msg, suggestion)


class StrategyConfigurationError(QuantPlatformError):
    """Raised when strategy parameters are invalid or misconfigured."""
    def __init__(self, message: str, param_name: str = "", recovery_suggestion: str = "") -> None:
        self.param_name = param_name
        if not recovery_suggestion and param_name:
            recovery_suggestion = (
                f"Check the value of '{param_name}' in your configuration. "
                "Refer to the strategy documentation for valid parameter ranges."
            )
        super().__init__(message, recovery_suggestion)


class OptimizationError(QuantPlatformError):
    """Raised when parameter optimization fails to produce valid results."""
    def __init__(self, message: str, recovery_suggestion: str = "") -> None:
        if not recovery_suggestion:
            recovery_suggestion = (
                "Try widening the parameter grid, using a different optimization metric, "
                "or increasing the historical data range. If walk-forward validation is "
                "enabled, try reducing the number of folds."
            )
        super().__init__(message, recovery_suggestion)


class BacktestRunError(QuantPlatformError):
    """Raised when the simulation engine encounters a runtime failure."""
    def __init__(self, message: str, recovery_suggestion: str = "") -> None:
        if not recovery_suggestion:
            recovery_suggestion = (
                "Verify that your data contains sufficient overlapping date ranges "
                "across all symbols, and that all indicator columns are present. "
                "Check the logs for detailed error information."
            )
        super().__init__(message, recovery_suggestion)


class ExportError(QuantPlatformError):
    """Raised when report or chart export fails."""
    def __init__(self, message: str, format_type: str = "", recovery_suggestion: str = "") -> None:
        self.format_type = format_type
        if not recovery_suggestion:
            parts = ["Ensure the output directory exists and is writable."]
            if format_type:
                parts.append(f"Verify that the '{format_type}' export format is supported.")
            recovery_suggestion = " ".join(parts)
        super().__init__(message, recovery_suggestion)


class ConfigurationError(QuantPlatformError):
    """Raised when a configuration file or parameter is invalid."""
    def __init__(self, message: str, source: str = "", recovery_suggestion: str = "") -> None:
        self.source = source
        if not recovery_suggestion:
            recovery_suggestion = (
                "Validate your configuration file (YAML/JSON) syntax and ensure "
                "all required fields are present with correct types."
            )
        super().__init__(message, recovery_suggestion)
