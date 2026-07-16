"""Simulation engine and orchestrator for strategy backtesting."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from config import StrategyConfig
from data import DataProvider
from indicators import IndicatorEngine
from metrics import compute_backtest_metrics
from reporting import Plotter, Reporter
from strategies import Strategy, get_strategy
from transaction import FeeModel, SlippageModel
from errors import InsufficientDataError, BacktestRunError

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Simulates trading over historical timeseries data using strategy signals."""

    def __init__(
        self,
        initial_capital: float = 10000.0,
        fee_model: FeeModel | None = None,
        slippage_model: SlippageModel | None = None,
        weight_method: str = "equal_weight",
        rebalance_period: str = "daily",
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
    ) -> None:
        """Initializes the BacktestEngine.

        Args:
            initial_capital: Starting capital amount in cash.
            fee_model: Model for transaction fee calculations.
            slippage_model: Model for execution price slippage.
            weight_method: Portfolio weight allocation method.
            rebalance_period: Rebalancing frequency ("daily", "weekly", "monthly").
            stop_loss: Stop-loss threshold.
            take_profit: Take-profit threshold.
        """
        self.initial_capital = initial_capital
        # Fallback to zero-cost models if none injected
        from transaction import PercentageFeeModel, FixedSlippageModel

        self.fee_model = fee_model or PercentageFeeModel(0.0)
        self.slippage_model = slippage_model or FixedSlippageModel(0.0)
        self.weight_method = weight_method.lower().strip()
        self.rebalance_period = rebalance_period.lower().strip()
        self.stop_loss = stop_loss
        self.take_profit = take_profit

    def run(
        self, processed_data: Dict[str, pd.DataFrame]
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
        """Executes the portfolio simulation over multiple assets.

        Args:
            processed_data: Dictionary mapping symbols to DataFrames. Each DataFrame
              must contain Close, Signal, and High/Low (if applicable).

        Returns:
            A tuple of backtest results DataFrame, trade log, and metrics dictionary.
        """
        if not processed_data:
            raise BacktestRunError(
                "No historical asset data provided for simulation.",
                recovery_suggestion=(
                    "Ensure your symbols are valid and that data was successfully "
                    "downloaded for the specified date range. Check --symbols and "
                    "--start/--end parameters."
                ),
            )

        # 1. Align dates across all assets
        common_dates = None
        for df in processed_data.values():
            if common_dates is None:
                common_dates = df.index
            else:
                common_dates = common_dates.intersection(df.index)

        if common_dates is None or common_dates.empty:
            raise BacktestRunError(
                "No overlapping date periods between tickers.",
                recovery_suggestion=(
                    "The selected tickers have no common trading dates in the "
                    "specified range. Try widening the date range (--start/--end) "
                    "or choosing tickers that trade on the same exchange."
                ),
            )

        common_dates = common_dates.sort_values()

        # Pre-align prices, signals, and volatilities into NumPy matrices
        symbols = list(processed_data.keys())
        n_symbols = len(symbols)
        n_dates = len(common_dates)

        # Pre-calculate daily volatilities
        vols_dict = {}
        for sym, df in processed_data.items():
            daily_rets = df["Close"].pct_change().fillna(0.0)
            vols_dict[sym] = (
                daily_rets.rolling(window=20, min_periods=5)
                .std()
                .fillna(0.02)
            )

        prices_matrix = np.zeros((n_dates, n_symbols))
        signals_matrix = np.zeros((n_dates, n_symbols), dtype=np.int32)
        vols_matrix = np.zeros((n_dates, n_symbols))

        for j, sym in enumerate(symbols):
            df_sym = processed_data[sym].loc[common_dates]
            prices_matrix[:, j] = df_sym["Close"].to_numpy()
            signals_matrix[:, j] = df_sym["Signal"].to_numpy()
            vols_matrix[:, j] = vols_dict[sym].loc[common_dates].to_numpy()

        equity_history: List[float] = []
        bh_equity_history: List[float] = []
        portfolio_returns: List[float] = []

        cash = self.initial_capital
        holdings_arr = np.zeros(n_symbols)

        # Track trade entries
        trades: List[Dict[str, Any]] = []
        open_trades: Dict[str, Dict[str, Any] | None] = {
            sym: None for sym in symbols
        }

        prev_equity = self.initial_capital
        step_count = 0

        # Equal-weighted buy-and-hold index
        bh_holdings_arr = np.zeros(n_symbols)
        for j in range(n_symbols):
            close_start = prices_matrix[0, j]
            bh_holdings_arr[j] = (self.initial_capital / n_symbols) / close_start

        # Track if stopped out to prevent immediate re-entry until signal flips
        stopped_out = {sym: False for sym in symbols}

        # Main optimized loop
        for i in range(n_dates):
            idx = common_dates[i]

            # Clear stop-out flags if strategy signal is flat or exit
            for j in range(n_symbols):
                sym = symbols[j]
                sig = signals_matrix[i, j]
                if sig <= 0:
                    stopped_out[sym] = False

            # Check stop-loss and take-profit triggers
            sl_tp_triggered_today = np.zeros(n_symbols, dtype=bool)
            if self.stop_loss > 0.0 or self.take_profit > 0.0:
                for j in range(n_symbols):
                    sym = symbols[j]
                    if holdings_arr[j] > 0.0 and open_trades[sym] is not None:
                        entry_info = open_trades[sym]
                        price_j = prices_matrix[i, j]
                        entry_price = entry_info["entry_price"]
                        pnl_pct = (price_j - entry_price) / entry_price
                        
                        trigger_sl = (self.stop_loss > 0.0) and (pnl_pct <= -self.stop_loss)
                        trigger_tp = (self.take_profit > 0.0) and (pnl_pct >= self.take_profit)
                        
                        if trigger_sl or trigger_tp:
                            exit_reason = "Stop Loss" if trigger_sl else "Take Profit"
                            vol = vols_matrix[i, j]
                            slip_rate = self.slippage_model.calculate_slippage(price_j, vol)
                            exec_price = price_j * (1.0 - slip_rate)
                            
                            shares_to_sell = holdings_arr[j]
                            sold_val = shares_to_sell * exec_price
                            fee = self.fee_model.calculate_fee(sold_val)
                            
                            # Execute sell
                            holdings_arr[j] = 0.0
                            cash += (sold_val - fee)
                            sl_tp_triggered_today[j] = True
                            
                            # Log trade
                            pnl_val = shares_to_sell * (exec_price - entry_price) - fee
                            holding_period = (idx - entry_info["entry_date"]).days
                            trades.append({
                                "symbol": sym,
                                "entry_date": entry_info["entry_date"].strftime("%Y-%m-%d"),
                                "exit_date": idx.strftime("%Y-%m-%d"),
                                "entry_price": float(entry_price),
                                "exit_price": float(exec_price),
                                "pnl": float(pnl_pct),
                                "pnl_pct": float(pnl_pct * 100),
                                "pnl_val": float(pnl_val),
                                "holding_period_days": int(holding_period),
                                "profitable": bool(pnl_pct > 0),
                                "exit_reason": exit_reason,
                            })
                            open_trades[sym] = None
                            stopped_out[sym] = True

            # Portfolio Equity valuation
            holdings_value = sum(holdings_arr[j] * prices_matrix[i, j] for j in range(n_symbols))
            equity = cash + holdings_value
            equity_history.append(equity)

            # Daily return
            port_ret = (equity - prev_equity) / prev_equity if prev_equity != 0.0 else 0.0
            portfolio_returns.append(port_ret)
            prev_equity = equity

            # Buy and hold value
            bh_equity = sum(bh_holdings_arr[j] * prices_matrix[i, j] for j in range(n_symbols))
            bh_equity_history.append(bh_equity)

            # Identify assets currently targeted for holding (long bias)
            active_assets = []
            for j in range(n_symbols):
                sym = symbols[j]
                if stopped_out[sym] or sl_tp_triggered_today[j]:
                    continue
                sig = signals_matrix[i, j]
                if sig == 1 or (holdings_arr[j] > 0.0 and sig != -1):
                    active_assets.append(j)

            # Check rebalancing timing
            is_rebalance_day = False
            if self.rebalance_period == "daily":
                is_rebalance_day = True
            elif self.rebalance_period == "weekly" and step_count % 5 == 0:
                is_rebalance_day = True
            elif self.rebalance_period == "monthly" and step_count % 21 == 0:
                is_rebalance_day = True

            if is_rebalance_day:
                target_weights = np.zeros(n_symbols)
                if active_assets:
                    if self.weight_method == "equal_weight":
                        for j in active_assets:
                            target_weights[j] = 1.0 / len(active_assets)
                    elif self.weight_method == "risk_parity":
                        inv_vols = np.zeros(n_symbols)
                        for j in active_assets:
                            vol = vols_matrix[i, j]
                            inv_vols[j] = 1.0 / max(vol, 0.0001)
                        total_inv_vol = sum(inv_vols[j] for j in active_assets)
                        for j in active_assets:
                            target_weights[j] = inv_vols[j] / total_inv_vol

                # Execute rebalancing orders
                for j in range(n_symbols):
                    sym = symbols[j]
                    price_j = prices_matrix[i, j]
                    target_val = equity * target_weights[j]
                    current_val = holdings_arr[j] * price_j
                    order_val = target_val - current_val

                    if abs(order_val) > 1e-4:
                        vol = vols_matrix[i, j]
                        slip_rate = self.slippage_model.calculate_slippage(
                            price_j, vol
                        )

                        if order_val > 0.0:  # Buy Order
                            exec_price = price_j * (1.0 + slip_rate)
                            shares_change = order_val / exec_price
                            fee = self.fee_model.calculate_fee(order_val)
                            holdings_arr[j] += shares_change
                            cash -= (order_val + fee)

                            if open_trades[sym] is None:
                                open_trades[sym] = {
                                    "entry_date": idx,
                                    "entry_price": exec_price,
                                    "shares": shares_change,
                                }
                        else:  # Sell Order
                            exec_price = price_j * (1.0 - slip_rate)
                            shares_change = abs(order_val) / price_j
                            shares_change = min(shares_change, holdings_arr[j])
                            sold_val = shares_change * exec_price
                            fee = self.fee_model.calculate_fee(sold_val)
                            holdings_arr[j] -= shares_change
                            cash += (sold_val - fee)

                            if open_trades[sym] is not None and holdings_arr[j] <= 1e-5:
                                entry_info = open_trades[sym]
                                pnl = (exec_price - entry_info["entry_price"]) / entry_info["entry_price"]
                                pnl_val = entry_info["shares"] * (exec_price - entry_info["entry_price"]) - fee
                                holding_period = (idx - entry_info["entry_date"]).days
                                trades.append(
                                    {
                                        "symbol": sym,
                                        "entry_date": entry_info["entry_date"].strftime("%Y-%m-%d"),
                                        "exit_date": idx.strftime("%Y-%m-%d"),
                                        "entry_price": float(entry_info["entry_price"]),
                                        "exit_price": float(exec_price),
                                        "pnl": float(pnl),
                                        "pnl_pct": float(pnl * 100),
                                        "pnl_val": float(pnl_val),
                                        "holding_period_days": int(holding_period),
                                        "profitable": bool(pnl > 0),
                                        "exit_reason": "Signal/Rebalance",
                                    }
                                )
                                open_trades[sym] = None

            step_count += 1

        # Close any open positions on the final date
        for j in range(n_symbols):
            sym = symbols[j]
            entry_info = open_trades[sym]
            if entry_info is not None and holdings_arr[j] > 0.0:
                final_price = prices_matrix[-1, j]
                pnl = (final_price - entry_info["entry_price"]) / entry_info["entry_price"]
                pnl_val = entry_info["shares"] * (final_price - entry_info["entry_price"])
                holding_period = (common_dates[-1] - entry_info["entry_date"]).days
                trades.append(
                    {
                        "symbol": sym,
                        "entry_date": entry_info["entry_date"].strftime("%Y-%m-%d"),
                        "exit_date": common_dates[-1].strftime("%Y-%m-%d"),
                        "entry_price": float(entry_info["entry_price"]),
                        "exit_price": float(final_price),
                        "pnl": float(pnl),
                        "pnl_pct": float(pnl * 100),
                        "pnl_val": float(pnl_val),
                        "holding_period_days": int(holding_period),
                        "profitable": bool(pnl > 0),
                        "exit_reason": "End of Data",
                    }
                )


        # Assemble results DataFrame
        if len(processed_data) == 1:
            sym = list(processed_data.keys())[0]
            result_df = processed_data[sym].loc[common_dates].copy()
            result_df["Strategy_Return"] = portfolio_returns
            result_df["Strategy_Equity"] = equity_history
            result_df["BuyHold_Equity"] = bh_equity_history
        else:
            result_df = pd.DataFrame(
                {
                    "Strategy_Return": portfolio_returns,
                    "Strategy_Equity": equity_history,
                    "BuyHold_Equity": bh_equity_history,
                },
                index=common_dates,
            )

        # Compute rolling metrics (60-day window)
        rolling_mean = result_df["Strategy_Return"].rolling(60).mean()
        rolling_std = result_df["Strategy_Return"].rolling(60).std()
        result_df["Rolling_Sharpe"] = (
            (rolling_mean / (rolling_std + 1e-10) * np.sqrt(252))
            .fillna(0.0)
        )
        result_df["Rolling_Volatility"] = (
            (rolling_std * np.sqrt(252))
            .fillna(0.0)
        )

        rolling_peak = result_df["Strategy_Equity"].rolling(60, min_periods=1).max()
        result_df["Rolling_Drawdown"] = (
            ((result_df["Strategy_Equity"] - rolling_peak) / rolling_peak)
            .fillna(0.0)
        )
        result_df["Drawdown"] = (
            ((result_df["Strategy_Equity"] - result_df["Strategy_Equity"].cummax()) / result_df["Strategy_Equity"].cummax())
            .fillna(0.0)
        )

        metrics = compute_backtest_metrics(result_df, trades, self.initial_capital)

        return result_df, trades, metrics


class BacktestRunner:
    """Orchestrator that ties components together using Dependency Injection."""

    def __init__(
        self,
        data_provider: DataProvider,
        indicator_engine: IndicatorEngine,
        strategy: Strategy,
        backtest_engine: BacktestEngine,
        reporter: Reporter,
        plotter: Plotter,
    ) -> None:
        """Initializes the BacktestRunner with dependencies.

        Args:
            data_provider: Component responsible for fetching stock data.
            indicator_engine: Component responsible for calculating indicators.
            strategy: Strategy generating signals.
            backtest_engine: Simulation engine.
            reporter: Component exporting results.
            plotter: Component visualizing results.
        """
        self.data_provider = data_provider
        self.indicator_engine = indicator_engine
        self.strategy = strategy
        self.backtest_engine = backtest_engine
        self.reporter = reporter
        self.plotter = plotter

    def run(
        self, config: StrategyConfig, show_plot: bool = True
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
        """Runs the complete backtest pipeline.

        Args:
            config: Backtest configuration details.
            show_plot: Whether to display interactive plots.

        Returns:
            A tuple of backtest results DataFrame, trade log, and metrics dictionary.
        """
        logger.info("Fetching data for symbols: %s...", config.symbols)
        raw_data_dict = self.data_provider.fetch_multiple_data(
            config.symbols,
            config.start_date,
            config.end_date,
            interval=config.interval,
            cache_ttl=config.cache_ttl,
        )

        if not raw_data_dict:
            raise BacktestRunError(
                "No stock price data could be loaded for any of the requested symbols.",
                recovery_suggestion=(
                    "Verify that the ticker symbols are valid (e.g., 'AAPL', 'MSFT'), "
                    "check your internet connection, and ensure the date range "
                    "contains valid trading days."
                ),
            )

        # Compute indicators and signals for each asset
        processed_data: Dict[str, pd.DataFrame] = {}
        for sym, raw_df in raw_data_dict.items():
            if config.resample_rule:
                from data import resample_ohlcv
                raw_df = resample_ohlcv(raw_df, config.resample_rule)
            df_ind = self.indicator_engine.compute(raw_df)
            df_sig = self.strategy.generate_signals(df_ind)
            processed_data[sym] = df_sig

        # 1. Parameter Optimization
        if config.optimize:
            from optimization import GridSearchOptimizer, WalkForwardValidator

            def engine_factory(cfg: StrategyConfig) -> BacktestEngine:
                from transaction import get_fee_model, get_slippage_model

                fee_m = get_fee_model(cfg.fee_type, cfg.fee_value)
                slip_m = get_slippage_model(cfg.slippage_type, cfg.slippage_coef)
                return BacktestEngine(
                    cfg.initial_capital,
                    fee_m,
                    slip_m,
                    cfg.weight_method,
                    cfg.rebalance_period,
                    cfg.stop_loss,
                    cfg.take_profit,
                )

            optimizer = GridSearchOptimizer(
                self.data_provider, engine_factory, config.opt_metric
            )

            if config.walk_forward:
                validator = WalkForwardValidator(optimizer)
                result_df, metrics = validator.validate(config, raw_data_dict)
                trade_log: List[Dict[str, Any]] = []
                logger.info(
                    "Walk-Forward validation completed. OOS Sharpe: %.4f",
                    metrics["sharpe_ratio"],
                )
            else:
                best_params, metrics = optimizer.optimize(config, raw_data_dict)
                # Apply best parameters to run final backtest
                logger.info("Re-running backtest with optimized params: %s", best_params)
                opt_config = replace(config, **best_params)
                # Rebuild indicator engine
                self.indicator_engine = IndicatorEngine(
                    short_window=opt_config.short_window,
                    long_window=opt_config.long_window,
                    rsi_window=opt_config.rsi_window,
                    macd_fast=opt_config.macd_fast,
                    macd_slow=opt_config.macd_slow,
                    macd_signal=opt_config.macd_signal,
                    bb_window=opt_config.bb_window,
                    bb_std=opt_config.bb_std,
                    tenkan_window=opt_config.tenkan_window,
                    kijun_window=opt_config.kijun_window,
                    senkou_span_b_window=opt_config.senkou_span_b_window,
                    chikou_span_window=opt_config.chikou_span_window,
                    mr_window=opt_config.mr_window,
                    mom_window=opt_config.mom_window,
                )
                self.strategy = get_strategy(opt_config)
                # Recalculate indicators and run backtest
                processed_data = {}
                for sym, raw_df in raw_data_dict.items():
                    if config.resample_rule:
                        from data import resample_ohlcv
                        raw_df = resample_ohlcv(raw_df, config.resample_rule)
                    df_ind = self.indicator_engine.compute(raw_df)
                    df_sig = self.strategy.generate_signals(df_ind)
                    processed_data[sym] = df_sig
                result_df, trade_log, metrics = self.backtest_engine.run(
                    processed_data
                )
                # Update config path parameters for reporting
                config = opt_config
        else:
            # Standard deterministic backtest
            result_df, trade_log, metrics = self.backtest_engine.run(
                processed_data
            )

        # 2. Monte Carlo Simulation
        mc_summary = None
        mc_percentiles = None
        if config.monte_carlo_runs > 0:
            from monte_carlo import MonteCarloSimulator

            mc = MonteCarloSimulator(runs=config.monte_carlo_runs)
            mc_percentiles, mc_summary = mc.simulate(
                result_df["Strategy_Return"], config.initial_capital
            )

            # Store Monte Carlo outputs inside metrics for reporting
            metrics["monte_carlo"] = mc_summary
            # Merge percentiles into result_df for plotting
            result_df = pd.concat([result_df, mc_percentiles], axis=1)

        # Log metrics to console
        logger.info("=========================================")
        logger.info("          BACKTEST PERFORMANCE           ")
        logger.info("=========================================")
        logger.info("Initial Capital   : $%.2f", metrics["initial_capital"])
        logger.info("Final Value       : $%.2f", metrics["final_value"])
        logger.info(
            "Strategy Return   : %.2f%% (vs Buy & Hold: %.2f%%)",
            metrics["strategy_return"] * 100,
            metrics["buy_hold_return"] * 100,
        )
        logger.info(
            "Sharpe Ratio      : %.4f | Sortino: %.4f",
            metrics["sharpe_ratio"],
            metrics.get("sortino_ratio", 0.0),
        )
        logger.info("Max Drawdown      : %.2f%%", metrics["max_drawdown"] * 100)
        logger.info("Calmar Ratio      : %.4f", metrics.get("calmar_ratio", 0.0))
        logger.info("Omega Ratio       : %.4f", metrics.get("omega_ratio", 0.0))
        logger.info("-----------------------------------------")
        logger.info("Total Trades      : %d", metrics["total_trades"])
        logger.info("Winning Trades    : %d", metrics["winning_trades"])
        logger.info("Win Rate          : %.2f%%", metrics["win_rate"] * 100)
        logger.info("Avg Trade P&L     : %.2f%%", metrics["avg_trade_pnl"] * 100)
        logger.info("Profit Factor     : %.4f", metrics.get("profit_factor", 0.0))
        logger.info(
            "Max Consecutive Loss: %d", metrics.get("max_consecutive_losses", 0)
        )
        logger.info("=========================================")

        # Export results
        if config.export_path:
            self.reporter.export(result_df, trade_log, metrics, config)

        # Plot charts
        self.plotter.plot(
            result_df, config.symbol, config, metrics, show_plot=show_plot
        )

        return result_df, trade_log, metrics
