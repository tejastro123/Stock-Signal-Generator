"""Configuration schemas and loading logic for the backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


@dataclass
class StrategyConfig:
    """Configuration options for the quant strategy backtester.

    Attributes:
        symbol: The primary stock ticker symbol (e.g., "AAPL").
        symbols: List of symbols for multi-asset backtests (e.g., ["AAPL", "MSFT"]).
        start_date: The start date for the historical data query in YYYY-MM-DD.
        end_date: The end date for the historical data query in YYYY-MM-DD.
        strategy_type: The name of the strategy to run (e.g., "sma_crossover").
        short_window: The lookback window for the short moving average.
        long_window: The lookback window for the long moving average.
        rsi_window: The lookback window for the Relative Strength Index.
        rsi_lower: The oversold threshold for the RSI strategy.
        rsi_upper: The overbought threshold for the RSI strategy.
        macd_fast: The fast EMA window for MACD.
        macd_slow: The slow EMA window for MACD.
        macd_signal: The signal line window for MACD.
        
        bb_window: The moving average window for Bollinger Bands.
        bb_std: The number of standard deviations for Bollinger Bands.
        tenkan_window: Ichimoku Tenkan-sen period.
        kijun_window: Ichimoku Kijun-sen period.
        senkou_span_b_window: Ichimoku Senkou Span B period.
        chikou_span_window: Ichimoku Chikou Span lag.
        mr_window: Lookback period for Mean Reversion moving average.
        mr_threshold: Mean Reversion z-score trigger threshold.
        mom_window: Momentum Rate of Change lookback.
        
        initial_capital: The starting capital in cash.
        fee_type: Type of transaction fees ("percentage", "flat", "tiered").
        fee_value: The fee rate or flat amount.
        slippage_type: Type of slippage model ("fixed", "volatility_based").
        slippage_coef: Coefficients for slippage calculations.
        
        weight_method: Portfolio sizing method ("equal_weight", "risk_parity").
        rebalance_period: Portfolio rebalance frequency ("daily", "weekly", "monthly").
        
        optimize: Enable parameter grid search optimization.
        opt_metric: Metric to optimize for ("sharpe_ratio", "calmar_ratio", "strategy_return").
        walk_forward: Enable walk-forward optimization validation.
        monte_carlo_runs: Number of Monte Carlo simulation runs (0 to disable).
        
        export_path: The prefix path where performance artifacts will be saved.
    """

    symbol: str = "AAPL"
    symbols: List[str] = field(default_factory=lambda: ["AAPL"])
    start_date: str = "2025-01-01"
    end_date: str = datetime.today().strftime("%Y-%m-%d")
    strategy_type: str = "sma_crossover"
    short_window: int = 20
    long_window: int = 50
    rsi_window: int = 14
    rsi_lower: float = 30.0
    rsi_upper: float = 70.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # Bollinger Bands
    bb_window: int = 20
    bb_std: float = 2.0

    # Ichimoku Cloud
    tenkan_window: int = 9
    kijun_window: int = 26
    senkou_span_b_window: int = 52
    chikou_span_window: int = 26

    # Mean Reversion
    mr_window: int = 20
    mr_threshold: float = 2.0

    # Momentum
    mom_window: int = 10

    # Financial / Capital settings
    initial_capital: float = 10000.0
    fee_type: str = "percentage"
    fee_value: float = 0.001
    slippage_type: str = "fixed"
    slippage_coef: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0


    # Portfolio weighting
    weight_method: str = "equal_weight"
    rebalance_period: str = "daily"

    # Optimization & Sim settings
    optimize: bool = False
    opt_metric: str = "sharpe_ratio"
    walk_forward: bool = False
    monte_carlo_runs: int = 0

    export_path: Optional[str] = None
    interval: str = "1d"
    cache_ttl: int = 86400
    resample_rule: Optional[str] = None



    def __post_init__(self) -> None:
        """Post-init to keep symbol and symbols list synchronized."""
        if not self.symbols or self.symbols == ["AAPL"]:
            if self.symbol != "AAPL":
                self.symbols = [self.symbol]
        elif len(self.symbols) > 0:
            self.symbol = self.symbols[0]
