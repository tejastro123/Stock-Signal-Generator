"""Reporting, exporting, and plotting utilities for backtest results."""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import StrategyConfig

logger = logging.getLogger(__name__)


def get_currency_symbol(symbol: str) -> str:
    """Helper to get appropriate currency symbol based on stock ticker.

    Args:
        symbol: The stock ticker symbol.

    Returns:
        Currency symbol string (e.g. "$" or "₹").
    """
    sym = symbol.upper().strip()
    if sym.endswith(".NS") or sym.endswith(".BO") or sym in ("^NSEI", "^BSESN"):
        return "₹"
    return "$"


class Reporter(ABC):
    """Abstract base class representing a backtest results reporter."""

    @abstractmethod
    def export(
        self,
        data: pd.DataFrame,
        trades: List[Dict[str, Any]],
        metrics: Dict[str, Any],
        config: StrategyConfig,
    ) -> None:
        """Exports backtest results to files.

        Args:
            data: Time-series DataFrame from the backtest.
            trades: List of executed trades.
            metrics: Summary metrics dictionary.
            config: Strategy configuration.
        """
        pass


class FileReporter(Reporter):
    """Concrete reporter that saves backtest results to local files."""

    def export(
        self,
        data: pd.DataFrame,
        trades: List[Dict[str, Any]],
        metrics: Dict[str, Any],
        config: StrategyConfig,
    ) -> None:
        """Saves backtest data as CSV, trades as JSON, and a Markdown summary report.

        Args:
            data: Backtest time-series DataFrame.
            trades: List of executed trades.
            metrics: Performance metrics dictionary.
            config: StrategyConfig parameters.
        """
        if not config.export_path:
            return

        dir_name = os.path.dirname(config.export_path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        # 1. Export timeseries data
        data_file = f"{config.export_path}_data.csv"
        data.to_csv(data_file)
        logger.info("Exported backtest timeseries data to %s", data_file)

        # 2. Export trades
        trades_file = f"{config.export_path}_trades.json"
        with open(trades_file, "w", encoding="utf-8") as f:
            json.dump(trades, f, indent=4)
        logger.info("Exported trade details log to %s", trades_file)

        # 3. Export markdown summary
        summary_file = f"{config.export_path}_summary.md"
        currency = get_currency_symbol(config.symbol)

        mc_section = ""
        if "monte_carlo" in metrics and metrics["monte_carlo"]:
            mc = metrics["monte_carlo"]
            mc_section = f"""
## Monte Carlo Simulation Results ({mc['runs']} runs)
- **5th Percentile Return (Downside)**: {mc['return']['5pct'] * 100:.2f}% (Final value: {currency}{mc['final_value']['5pct']:,.2f})
- **50th Percentile Return (Median)**: {mc['return']['50pct'] * 100:.2f}% (Final value: {currency}{mc['final_value']['50pct']:,.2f})
- **95th Percentile Return (Upside)**: {mc['return']['95pct'] * 100:.2f}% (Final value: {currency}{mc['final_value']['95pct']:,.2f})
- **Median Max Drawdown**: {mc['max_drawdown']['50pct'] * 100:.2f}%
- **Median Sharpe Ratio**: {mc['sharpe_ratio']['50pct']:.4f}
"""

        summary_md = f"""# Strategy Backtest Summary: {config.symbol if len(config.symbols) == 1 else ', '.join(config.symbols)}

- **Strategy Type**: {config.strategy_type.upper()}
- **Backtest Period**: {config.start_date} to {config.end_date}
- **Initial Capital**: {currency}{metrics['initial_capital']:,.2f}
- **Transaction Costs**: Fee: {config.fee_type} ({config.fee_value}), Slippage: {config.slippage_type} ({config.slippage_coef})
- **Weighting / Rebalance**: {config.weight_method} | {config.rebalance_period}

## Performance Results
- **Final Portfolio Value**: {currency}{metrics['final_value']:,.2f}
- **Strategy Total Return**: {metrics['strategy_return'] * 100:.2f}%
- **Buy & Hold Total Return**: {metrics['buy_hold_return'] * 100:.2f}%
- **Annualized Sharpe Ratio**: {metrics['sharpe_ratio']:.4f}
- **Sortino Ratio**: {metrics.get('sortino_ratio', 0.0):.4f}
- **Calmar Ratio**: {metrics.get('calmar_ratio', 0.0):.4f}
- **Omega Ratio**: {metrics.get('omega_ratio', 0.0):.4f}
- **Max Drawdown**: {metrics['max_drawdown'] * 100:.2f}%
- **Value at Risk (95% Daily VaR)**: {metrics.get('var_95', 0.0) * 100:.2f}%

## Trade Statistics
- **Total Trades**: {metrics['total_trades']}
- **Winning Trades**: {metrics['winning_trades']}
- **Win Rate**: {metrics['win_rate'] * 100:.2f}%
- **Average Trade P&L**: {metrics['avg_trade_pnl'] * 100:.2f}%
- **Profit Factor**: {metrics.get('profit_factor', 0.0):.4f}
- **Max Consecutive Losses**: {metrics.get('max_consecutive_losses', 0)}
- **Average Win/Loss Ratio**: {metrics.get('avg_win_loss_ratio', 0.0):.4f}
{mc_section}
"""
        with open(summary_file, "w", encoding="utf-8") as f:
            f.write(summary_md)
        logger.info("Exported backtest markdown report to %s", summary_file)

        # 4. Export Excel multi-sheet workbook
        excel_file = f"{config.export_path}_report.xlsx"
        export_excel_report(data, trades, metrics, config, excel_file)

        # 5. Export interactive HTML report
        html_file = f"{config.export_path}_report.html"
        export_html_report(data, trades, metrics, config, html_file)


class Plotter(ABC):
    """Abstract base class representing a visualization plotter."""

    @abstractmethod
    def plot(
        self,
        data: pd.DataFrame,
        symbol: str,
        config: StrategyConfig,
        metrics: Dict[str, Any],
        show_plot: bool = True,
    ) -> None:
        """Generates backtest visualizations.

        Args:
            data: Time-series DataFrame from backtest.
            symbol: Primary asset ticker symbol.
            config: Strategy configuration details.
            metrics: Performance metrics dictionary.
            show_plot: Whether to display interactive plot windows.
        """
        pass


class MatplotlibPlotter(Plotter):
    """Concrete plotter that generates static Matplotlib visualizations."""

    def plot(
        self,
        data: pd.DataFrame,
        symbol: str,
        config: StrategyConfig,
        metrics: Dict[str, Any],
        show_plot: bool = True,
    ) -> None:
        """Draws subplots for single or multi-asset portfolio performance.

        Args:
            data: Time-series DataFrame with backtest metrics.
            symbol: Ticker symbol.
            config: Strategy configuration details.
            metrics: Performance metrics dictionary.
            show_plot: Whether to display the plot window interactively.
        """
        currency = get_currency_symbol(symbol)

        # Configure styling
        plt.style.use(
            "seaborn-v0_8-darkgrid"
            if "seaborn-v0_8-darkgrid" in plt.style.available
            else "default"
        )

        if len(config.symbols) == 1:
            # Single-Asset Visualization
            fig = plt.figure(figsize=(16, 16))
            gs = gridspec.GridSpec(5, 1, height_ratios=[3, 1, 1.8, 1.2, 1.2], hspace=0.4)

            # Subplot 1: Price and Signals
            ax1 = fig.add_subplot(gs[0])
            ax1.plot(
                data.index,
                data["Close"],
                label="Close Price",
                color="#1f77b4",
                linewidth=2,
            )

            # Overlay moving averages
            strategy = config.strategy_type.lower().strip()
            if strategy == "sma_crossover" and "SMA_short" in data.columns and "SMA_long" in data.columns:
                ax1.plot(
                    data.index,
                    data["SMA_short"],
                    label=f"{config.short_window}-day SMA",
                    color="#ff7f0e",
                    linestyle="--",
                )
                ax1.plot(
                    data.index,
                    data["SMA_long"],
                    label=f"{config.long_window}-day SMA",
                    color="#2ca02c",
                    linestyle="--",
                )
            elif strategy == "ema_crossover" and "EMA_short" in data.columns and "EMA_long" in data.columns:
                ax1.plot(
                    data.index,
                    data["EMA_short"],
                    label=f"{config.short_window}-day EMA",
                    color="#ff7f0e",
                    linestyle="--",
                )
                ax1.plot(
                    data.index,
                    data["EMA_long"],
                    label=f"{config.long_window}-day EMA",
                    color="#2ca02c",
                    linestyle="--",
                )
            elif strategy == "bollinger_bands" and "BB_Lower" in data.columns:
                ax1.plot(data.index, data["BB_Mid"], label="BB Mid", color="#7f7f7f", linestyle=":")
                ax1.plot(data.index, data["BB_Upper"], label="BB Upper", color="#9467bd", alpha=0.7)
                ax1.plot(data.index, data["BB_Lower"], label="BB Lower", color="#9467bd", alpha=0.7)
                ax1.fill_between(data.index, data["BB_Lower"], data["BB_Upper"], color="#9467bd", alpha=0.05)

            # Draw Buy/Sell triggers
            if "Signal" in data.columns:
                buys = data[data["Signal"] == 1]
                sells = data[data["Signal"] == -1]

                if not buys.empty:
                    ax1.scatter(
                        buys.index,
                        buys["Close"],
                        marker="^",
                        s=150,
                        color="#2ca02c",
                        label="Buy Trigger",
                        zorder=5,
                    )
                if not sells.empty:
                    ax1.scatter(
                        sells.index,
                        sells["Close"],
                        marker="v",
                        s=150,
                        color="#d62728",
                        label="Sell Trigger",
                        zorder=5,
                    )

            ax1.set_title(
                f"{symbol} Stock Price & Strategy Signals ({config.strategy_type.upper()})",
                fontsize=14,
                fontweight="bold",
            )
            ax1.set_ylabel(f"Price ({currency})", fontsize=12)
            ax1.legend(loc="upper left")
            ax1.grid(True, alpha=0.3)

            # Subplot 2: Indicators (RSI, MACD, or Volume)
            ax2 = fig.add_subplot(gs[1], sharex=ax1)

            if strategy == "rsi" and "RSI" in data.columns:
                ax2.plot(data.index, data["RSI"], color="#9467bd", label="RSI")
                ax2.axhline(
                    config.rsi_upper,
                    color="#d62728",
                    linestyle=":",
                    alpha=0.7,
                    label=f"Overbought ({config.rsi_upper})",
                )
                ax2.axhline(
                    config.rsi_lower,
                    color="#2ca02c",
                    linestyle=":",
                    alpha=0.7,
                    label=f"Oversold ({config.rsi_lower})",
                )
                ax2.fill_between(
                    data.index,
                    config.rsi_lower,
                    config.rsi_upper,
                    color="#9467bd",
                    alpha=0.1,
                )
                ax2.set_ylabel("RSI", fontsize=12)
                ax2.set_ylim(10, 90)
                ax2.legend(loc="upper left")
                ax2.set_title(
                    "Relative Strength Index (RSI)",
                    fontsize=11,
                    fontweight="bold",
                    loc="left",
                )

            elif strategy == "macd" and "MACD" in data.columns and "MACD_Signal" in data.columns:
                ax2.plot(data.index, data["MACD"], color="#1f77b4", label="MACD")
                ax2.plot(data.index, data["MACD_Signal"], color="#ff7f0e", label="Signal")
                if "MACD_Hist" in data.columns:
                    colors = [
                        "#2ca02c" if val >= 0 else "#d62728" for val in data["MACD_Hist"]
                    ]
                    ax2.bar(
                        data.index, data["MACD_Hist"], color=colors, alpha=0.5, label="Histogram"
                    )
                ax2.set_ylabel("MACD", fontsize=12)
                ax2.legend(loc="upper left")
                ax2.set_title("MACD & Signal", fontsize=11, fontweight="bold", loc="left")

            elif strategy == "ichimoku" and "Tenkan_sen" in data.columns:
                ax2.plot(data.index, data["Tenkan_sen"], label="Tenkan-sen", color="#e377c2")
                ax2.plot(data.index, data["Kijun_sen"], label="Kijun-sen", color="#bcbd22")
                if "Senkou_Span_A" in data.columns and "Senkou_Span_B" in data.columns:
                    ax2.fill_between(data.index, data["Senkou_Span_A"], data["Senkou_Span_B"], color="#2ca02c", alpha=0.1, where=data["Senkou_Span_A"] >= data["Senkou_Span_B"])
                    ax2.fill_between(data.index, data["Senkou_Span_A"], data["Senkou_Span_B"], color="#d62728", alpha=0.1, where=data["Senkou_Span_A"] < data["Senkou_Span_B"])
                ax2.legend(loc="upper left")
                ax2.set_title("Ichimoku Cloud Components", fontsize=11, fontweight="bold", loc="left")

            elif strategy == "mean_reversion" and "MR_ZScore" in data.columns:
                ax2.plot(data.index, data["MR_ZScore"], label="Z-Score", color="#8c564b")
                ax2.axhline(config.mr_threshold, color="#d62728", linestyle="--", alpha=0.7)
                ax2.axhline(-config.mr_threshold, color="#2ca02c", linestyle="--", alpha=0.7)
                ax2.set_ylabel("Z-Score", fontsize=12)
                ax2.legend(loc="upper left")
                ax2.set_title("Z-Score Mean Reversion", fontsize=11, fontweight="bold", loc="left")

            elif strategy == "momentum" and "Momentum_ROC" in data.columns:
                ax2.plot(data.index, data["Momentum_ROC"], label="ROC Momentum", color="#17becf")
                ax2.axhline(0, color="#7f7f7f", linestyle="--", alpha=0.7)
                ax2.set_ylabel("ROC (%)", fontsize=12)
                ax2.legend(loc="upper left")
                ax2.set_title("Rate of Change (ROC)", fontsize=11, fontweight="bold", loc="left")

            else:
                if "Volume" in data.columns:
                    ax2.bar(
                        data.index, data["Volume"], color="#7f7f7f", alpha=0.5, label="Volume"
                    )
                    ax2.set_ylabel("Volume", fontsize=12)
                    ax2.legend(loc="upper left")
                    ax2.set_title("Trading Volume", fontsize=11, fontweight="bold", loc="left")
                else:
                    ax2.text(0.5, 0.5, "Out-of-sample summary statistics", ha="center", va="center", fontsize=12, color="gray")
                    ax2.set_title("Strategy Performance Details", fontsize=11, fontweight="bold", loc="left")

            ax2.grid(True, alpha=0.3)

            # Subplot 3: Equity curve comparison
            ax3 = fig.add_subplot(gs[2], sharex=ax1)
            ax3.plot(
                data.index,
                data["Strategy_Equity"],
                label=f"Strategy (Return: {metrics['strategy_return']*100:.2f}%)",
                color="#2ca02c",
                linewidth=2.5,
            )
            ax3.plot(
                data.index,
                data["BuyHold_Equity"],
                label=f"Buy & Hold (Return: {metrics['buy_hold_return']*100:.2f}%)",
                color="#7f7f7f",
                linestyle="--",
                linewidth=1.5,
            )

            # Draw Monte Carlo Confidence Interval Bounds
            if "Equity_5pct" in data.columns and "Equity_95pct" in data.columns:
                ax3.fill_between(
                    data.index,
                    data["Equity_5pct"],
                    data["Equity_95pct"],
                    color="#2ca02c",
                    alpha=0.15,
                    label="90% Monte Carlo Conf. Interval",
                )
                ax3.plot(
                    data.index,
                    data["Equity_50pct"],
                    color="#2ca02c",
                    linestyle=":",
                    alpha=0.7,
                    label="Median MC Path (50pct)",
                )

            ax3.set_ylabel(f"Portfolio Value ({currency})", fontsize=12)
            ax3.legend(loc="upper left")
            ax3.grid(True, alpha=0.3)
            ax3.set_title(
                f"Equity Curve (Initial: {currency}{metrics['initial_capital']:,})",
                fontsize=11,
                fontweight="bold",
                loc="left",
            )

            # Subplot 4: Rolling Sharpe & Rolling Volatility
            ax4 = fig.add_subplot(gs[3], sharex=ax1)
            color_sharpe = "#2ca02c"
            ax4.plot(data.index, data.get("Rolling_Sharpe", 0.0), color=color_sharpe, label="Rolling 60-day Sharpe", linewidth=1.5)
            ax4.set_ylabel("Rolling Sharpe", color=color_sharpe, fontsize=11)
            ax4.tick_params(axis="y", labelcolor=color_sharpe)
            ax4.axhline(0, color="#7f7f7f", linestyle=":", alpha=0.5)

            ax4_twin = ax4.twinx()
            color_vol = "#ff7f0e"
            ax4_twin.plot(data.index, data.get("Rolling_Volatility", 0.0) * 100, color=color_vol, label="Rolling 60-day Volatility", linewidth=1.2, linestyle="--")
            ax4_twin.set_ylabel("Rolling Volatility (%)", color=color_vol, fontsize=11)
            ax4_twin.tick_params(axis="y", labelcolor=color_vol)

            lines1, labels1 = ax4.get_legend_handles_labels()
            lines2, labels2 = ax4_twin.get_legend_handles_labels()
            ax4.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
            ax4.grid(True, alpha=0.3)
            ax4.set_title("Rolling Stability Metrics (60-day Lookback)", fontsize=11, fontweight="bold", loc="left")

            # Subplot 5: Underwater Plot (Drawdown over time)
            ax5 = fig.add_subplot(gs[4], sharex=ax1)
            ax5.plot(data.index, data.get("Drawdown", 0.0) * 100, color="#d62728", label="Drawdown", linewidth=1.5)
            ax5.fill_between(data.index, 0, data.get("Drawdown", 0.0) * 100, color="#d62728", alpha=0.15)
            ax5.set_ylabel("Drawdown (%)", fontsize=11)
            ax5.set_xlabel("Date", fontsize=11)
            ax5.grid(True, alpha=0.3)
            ax5.legend(loc="upper left")
            ax5.set_title("Underwater Plot (Drawdown over Time)", fontsize=11, fontweight="bold", loc="left")

        else:
            # Multi-Asset Portfolio Visualization Dashboard
            fig = plt.figure(figsize=(16, 16))
            gs = gridspec.GridSpec(4, 1, height_ratios=[3, 1.5, 1.5, 2.5], hspace=0.4)

            # Subplot 1: Equity Curve Comparison (Strategy vs Buy & Hold)
            ax1 = fig.add_subplot(gs[0])
            ax1.plot(
                data.index,
                data["Strategy_Equity"],
                label=f"Multi-Asset Strategy ({config.weight_method}) - Return: {metrics['strategy_return']*100:.2f}%",
                color="#1f77b4",
                linewidth=2.5,
            )
            ax1.plot(
                data.index,
                data["BuyHold_Equity"],
                label=f"Equal Weight Buy & Hold Benchmark - Return: {metrics['buy_hold_return']*100:.2f}%",
                color="#7f7f7f",
                linestyle="--",
                linewidth=1.5,
            )

            # Overlay Monte Carlo paths if available
            if "Equity_5pct" in data.columns and "Equity_95pct" in data.columns:
                ax1.fill_between(
                    data.index,
                    data["Equity_5pct"],
                    data["Equity_95pct"],
                    color="#1f77b4",
                    alpha=0.12,
                    label="90% Monte Carlo Conf. Interval",
                )
                ax1.plot(
                    data.index,
                    data["Equity_50pct"],
                    color="#1f77b4",
                    linestyle=":",
                    alpha=0.7,
                    label="Median MC Path",
                )

            ax1.set_title(
                f"Multi-Asset Portfolio Performance ({', '.join(config.symbols)})",
                fontsize=14,
                fontweight="bold",
            )
            ax1.set_ylabel(f"Portfolio Value ({currency})", fontsize=12)
            ax1.legend(loc="upper left")
            ax1.grid(True, alpha=0.3)

            # Subplot 2: Rolling Sharpe & Rolling Volatility
            ax2 = fig.add_subplot(gs[1], sharex=ax1)
            color_sharpe = "#2ca02c"
            ax2.plot(data.index, data.get("Rolling_Sharpe", 0.0), color=color_sharpe, label="Rolling 60-day Sharpe", linewidth=1.5)
            ax2.set_ylabel("Rolling Sharpe Ratio", color=color_sharpe, fontsize=11)
            ax2.tick_params(axis="y", labelcolor=color_sharpe)
            ax2.axhline(0, color="#7f7f7f", linestyle=":", alpha=0.5)

            ax2_twin = ax2.twinx()
            color_vol = "#ff7f0e"
            ax2_twin.plot(data.index, data.get("Rolling_Volatility", 0.0) * 100, color=color_vol, label="Rolling 60-day Volatility", linewidth=1.2, linestyle="--")
            ax2_twin.set_ylabel("Rolling Volatility (%)", color=color_vol, fontsize=11)
            ax2_twin.tick_params(axis="y", labelcolor=color_vol)

            lines1, labels1 = ax2.get_legend_handles_labels()
            lines2, labels2 = ax2_twin.get_legend_handles_labels()
            ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
            ax2.grid(True, alpha=0.3)
            ax2.set_title("Rolling Stability Metrics (60-day Lookback)", fontsize=11, fontweight="bold", loc="left")

            # Subplot 3: Underwater Plot (Drawdown over time)
            ax3 = fig.add_subplot(gs[2], sharex=ax1)
            ax3.plot(data.index, data.get("Drawdown", 0.0) * 100, color="#d62728", label="Drawdown", linewidth=1.5)
            ax3.fill_between(data.index, 0, data.get("Drawdown", 0.0) * 100, color="#d62728", alpha=0.15)
            ax3.set_ylabel("Drawdown (%)", fontsize=11)
            ax3.grid(True, alpha=0.3)
            ax3.legend(loc="upper left")
            ax3.set_title("Underwater Plot (Drawdown over Time)", fontsize=11, fontweight="bold", loc="left")

            # Subplot 4: Correlation Matrix Heatmap between assets
            ax4 = fig.add_subplot(gs[3])
            
            try:
                df_list = []
                for sym in config.symbols:
                    cache_file = os.path.join(".cache", f"{sym}_{config.interval}.parquet")
                    if os.path.exists(cache_file):
                        df_list.append(pd.read_parquet(cache_file)[["Close"]].rename(columns={"Close": sym}))
                if df_list:
                    df_pivot = pd.concat(df_list, axis=1).pct_change().corr().fillna(0.0)
                    
                    # Plotting Heatmap
                    cax = ax4.matshow(df_pivot, cmap="coolwarm", vmin=-1.0, vmax=1.0)
                    fig.colorbar(cax, ax=ax4, fraction=0.046, pad=0.04)
                    
                    ticks = np.arange(len(df_pivot.columns))
                    ax4.set_xticks(ticks)
                    ax4.set_yticks(ticks)
                    ax4.set_xticklabels(df_pivot.columns, fontsize=10, rotation=45)
                    ax4.set_yticklabels(df_pivot.columns, fontsize=10)
                    
                    # Annotate values
                    for i in range(len(df_pivot.columns)):
                        for j in range(len(df_pivot.columns)):
                            ax4.text(
                                j, i, f"{df_pivot.iloc[i, j]:.2f}",
                                ha="center", va="center",
                                color="black" if abs(df_pivot.iloc[i, j]) < 0.6 else "white",
                                fontweight="bold"
                            )
                    ax4.set_title("Asset Returns Correlation Heatmap", fontsize=11, fontweight="bold")
                    ax4.grid(False)
                else:
                    ax4.text(0.5, 0.5, "No assets found in cache to calculate correlation.", ha="center", va="center")
                    ax4.set_title("Asset Returns Correlation Heatmap", fontsize=11, fontweight="bold")
                    ax4.grid(False)
            except Exception as e:
                ax4.text(0.5, 0.5, f"Could not generate correlation matrix: {e}", ha="center", va="center")
                ax4.set_title("Asset Returns Correlation Heatmap", fontsize=11, fontweight="bold")
                ax4.grid(False)

        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                plt.tight_layout()
        except Exception:
            pass

        if config.export_path:
            plot_file = f"{config.export_path}_chart.png"
            plt.savefig(plot_file, dpi=300, bbox_inches="tight")
            logger.info("Saved backtest chart to %s", plot_file)

            pdf_file = f"{config.export_path}_chart.pdf"
            plt.savefig(pdf_file, format="pdf", bbox_inches="tight")
            logger.info("Saved backtest PDF chart to %s", pdf_file)

        if show_plot:
            plt.show()
        else:
            plt.close(fig)


def get_drawdown_table(data: pd.DataFrame, num_drawdowns: int = 5) -> pd.DataFrame:
    """Calculates the top N drawdown periods.

    Args:
        data: Backtest time-series DataFrame with 'Strategy_Equity' column.
        num_drawdowns: Number of top drawdowns to return.

    Returns:
        DataFrame containing drawdown statistics.
    """
    if "Strategy_Equity" not in data.columns or data.empty:
        return pd.DataFrame(columns=["Start Date", "Peak Date", "Recovery Date", "Max Drawdown (%)", "Duration (Days)"])

    equity = data["Strategy_Equity"]
    peaks = equity.cummax()
    drawdowns = (equity - peaks) / peaks

    # Identify drawdown periods
    is_in_drawdown = drawdowns < 0
    df_dd = pd.DataFrame({"Equity": equity, "Peak": peaks, "Drawdown": drawdowns, "In_DD": is_in_drawdown})
    
    # Group contiguous blocks of In_DD == True
    df_dd["Group"] = (~df_dd["In_DD"]).cumsum()
    
    dd_periods = []
    for group_id, group in df_dd.groupby("Group"):
        dd_sub = group[group["In_DD"]]
        if dd_sub.empty:
            continue
        
        start_idx = dd_sub.index[0]
        peak_val = group["Peak"].iloc[0]
        peak_idx_candidates = df_dd.loc[:start_idx]
        peak_idx = peak_idx_candidates[peak_idx_candidates["Equity"] == peak_val].index
        peak_date = peak_idx[-1] if len(peak_idx) > 0 else start_idx
        
        max_dd_row = dd_sub.loc[dd_sub["Drawdown"].idxmin()]
        max_dd_pct = max_dd_row["Drawdown"] * 100
        
        post_dd = df_dd.loc[dd_sub.index[-1]:]
        recovery_candidates = post_dd[post_dd["Equity"] >= peak_val]
        if not recovery_candidates.empty:
            recovery_date = recovery_candidates.index[0]
        else:
            recovery_date = "Active"
            
        duration = (recovery_date - start_idx).days if isinstance(recovery_date, pd.Timestamp) else (data.index[-1] - start_idx).days
        
        dd_periods.append({
            "Start Date": start_idx.strftime("%Y-%m-%d"),
            "Peak Date": peak_date.strftime("%Y-%m-%d") if isinstance(peak_date, pd.Timestamp) else peak_date,
            "Recovery Date": recovery_date.strftime("%Y-%m-%d") if isinstance(recovery_date, pd.Timestamp) else recovery_date,
            "Max Drawdown (%)": float(max_dd_pct),
            "Duration (Days)": int(duration)
        })
        
    df_res = pd.DataFrame(dd_periods)
    if df_res.empty:
        return pd.DataFrame(columns=["Start Date", "Peak Date", "Recovery Date", "Max Drawdown (%)", "Duration (Days)"])
        
    df_res = df_res.sort_values(by="Max Drawdown (%)").head(num_drawdowns)
    return df_res


def create_plotly_figure(
    data: pd.DataFrame,
    symbol: str,
    config: StrategyConfig,
    metrics: Dict[str, Any],
) -> Any:
    """Generates an interactive Plotly dashboard figure."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    is_multi = len(config.symbols) > 1

    if not is_multi:
        # Single Asset Plotly Figure
        fig = make_subplots(
            rows=5, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.3, 0.15, 0.2, 0.15, 0.2],
            subplot_titles=(
                f"{symbol} Stock Price & Buy/Sell Triggers",
                "Technical Indicator",
                "Equity Curve (Strategy vs Buy & Hold)",
                "Rolling Sharpe & Volatility",
                "Drawdown Underwater Plot"
            )
        )

        # Row 1: Close Price & Triggers
        fig.add_trace(
            go.Scatter(x=data.index, y=data["Close"], name="Close Price", line=dict(color="#1f77b4", width=2)),
            row=1, col=1
        )
        
        # Overlay MA
        strategy = config.strategy_type.lower().strip()
        if strategy == "sma_crossover" and "SMA_short" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["SMA_short"], name=f"{config.short_window}-day SMA", line=dict(color="#ff7f0e", dash="dash")),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data["SMA_long"], name=f"{config.long_window}-day SMA", line=dict(color="#2ca02c", dash="dash")),
                row=1, col=1
            )
        elif strategy == "ema_crossover" and "EMA_short" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["EMA_short"], name=f"{config.short_window}-day EMA", line=dict(color="#ff7f0e", dash="dash")),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data["EMA_long"], name=f"{config.long_window}-day EMA", line=dict(color="#2ca02c", dash="dash")),
                row=1, col=1
            )
        elif strategy == "bollinger_bands" and "BB_Lower" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["BB_Upper"], name="BB Upper", line=dict(color="#9467bd", width=1)),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data["BB_Lower"], name="BB Lower", line=dict(color="#9467bd", width=1), fill="tonexty"),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data["BB_Mid"], name="BB Mid", line=dict(color="#7f7f7f", dash="dot")),
                row=1, col=1
            )

        # Triggers
        if "Signal" in data.columns:
            buys = data[data["Signal"] == 1]
            sells = data[data["Signal"] == -1]
            if not buys.empty:
                fig.add_trace(
                    go.Scatter(
                        x=buys.index, y=buys["Close"], name="Buy Trigger", mode="markers",
                        marker=dict(symbol="triangle-up", size=12, color="#2ca02c")
                    ),
                    row=1, col=1
                )
            if not sells.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sells.index, y=sells["Close"], name="Sell Trigger", mode="markers",
                        marker=dict(symbol="triangle-down", size=12, color="#d62728")
                    ),
                    row=1, col=1
                )

        # Row 2: Technical Indicators
        if strategy == "rsi" and "RSI" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["RSI"], name="RSI", line=dict(color="#9467bd")),
                row=2, col=1
            )
            fig.add_hline(y=config.rsi_upper, line_dash="dash", line_color="#d62728", row=2, col=1)
            fig.add_hline(y=config.rsi_lower, line_dash="dash", line_color="#2ca02c", row=2, col=1)
        elif strategy == "macd" and "MACD" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["MACD"], name="MACD", line=dict(color="#1f77b4")),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data["MACD_Signal"], name="MACD Signal", line=dict(color="#ff7f0e")),
                row=2, col=1
            )
            if "MACD_Hist" in data.columns:
                fig.add_trace(
                    go.Bar(x=data.index, y=data["MACD_Hist"], name="MACD Hist"),
                    row=2, col=1
                )
        elif strategy == "ichimoku" and "Tenkan_sen" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["Tenkan_sen"], name="Tenkan-sen", line=dict(color="#e377c2")),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data["Kijun_sen"], name="Kijun-sen", line=dict(color="#bcbd22")),
                row=2, col=1
            )
        elif strategy == "mean_reversion" and "MR_ZScore" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["MR_ZScore"], name="Z-Score", line=dict(color="#8c564b")),
                row=2, col=1
            )
            fig.add_hline(y=config.mr_threshold, line_dash="dash", line_color="#d62728", row=2, col=1)
            fig.add_hline(y=-config.mr_threshold, line_dash="dash", line_color="#2ca02c", row=2, col=1)
        elif strategy == "momentum" and "Momentum_ROC" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["Momentum_ROC"], name="ROC", line=dict(color="#17becf")),
                row=2, col=1
            )
            fig.add_hline(y=0.0, line_dash="dash", line_color="#7f7f7f", row=2, col=1)
        else:
            if "Volume" in data.columns:
                fig.add_trace(
                    go.Bar(x=data.index, y=data["Volume"], name="Volume", marker=dict(color="#7f7f7f")),
                    row=2, col=1
                )

        # Row 3: Equity Curve Comparison
        fig.add_trace(
            go.Scatter(x=data.index, y=data["Strategy_Equity"], name="Strategy Equity", line=dict(color="#2ca02c", width=2.5)),
            row=3, col=1
        )
        fig.add_trace(
            go.Scatter(x=data.index, y=data["BuyHold_Equity"], name="Buy & Hold Equity", line=dict(color="#7f7f7f", width=1.5, dash="dash")),
            row=3, col=1
        )
        # MC bounds if present
        if "Equity_5pct" in data.columns and "Equity_95pct" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["Equity_95pct"], name="MC 95%", line=dict(width=0)),
                row=3, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data["Equity_5pct"], name="MC 5%", line=dict(width=0), fill="tonexty"),
                row=3, col=1
            )

        # Row 4: Rolling Sharpe & Volatility
        fig.add_trace(
            go.Scatter(x=data.index, y=data.get("Rolling_Sharpe", 0.0), name="Rolling Sharpe", line=dict(color="#2ca02c")),
            row=4, col=1
        )
        fig.add_trace(
            go.Scatter(x=data.index, y=data.get("Rolling_Volatility", 0.0) * 100, name="Rolling Volatility (%)", line=dict(color="#ff7f0e", dash="dash")),
            row=4, col=1
        )

        # Row 5: Drawdown
        fig.add_trace(
            go.Scatter(x=data.index, y=data.get("Drawdown", 0.0) * 100, name="Drawdown (%)", line=dict(color="#d62728"), fill="tozeroy"),
            row=5, col=1
        )

    else:
        # Multi Asset Plotly Figure
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.35, 0.2, 0.2, 0.25],
            subplot_titles=(
                "Portfolio Equity Curve Comparison",
                "Rolling Sharpe & Volatility (60-day)",
                "Drawdown Underwater Plot",
                "Asset Correlation Heatmap"
            )
        )

        # Row 1: Equity Curve Comparison
        fig.add_trace(
            go.Scatter(x=data.index, y=data["Strategy_Equity"], name="Strategy Equity", line=dict(color="#1f77b4", width=2.5)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=data.index, y=data["BuyHold_Equity"], name="Buy & Hold Equity", line=dict(color="#7f7f7f", width=1.5, dash="dash")),
            row=1, col=1
        )
        if "Equity_5pct" in data.columns and "Equity_95pct" in data.columns:
            fig.add_trace(
                go.Scatter(x=data.index, y=data["Equity_95pct"], name="MC 95%", line=dict(width=0)),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data["Equity_5pct"], name="MC 5%", line=dict(width=0), fill="tonexty"),
                row=1, col=1
            )

        # Row 2: Rolling Sharpe & Volatility
        fig.add_trace(
            go.Scatter(x=data.index, y=data.get("Rolling_Sharpe", 0.0), name="Rolling Sharpe", line=dict(color="#2ca02c")),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(x=data.index, y=data.get("Rolling_Volatility", 0.0) * 100, name="Rolling Volatility (%)", line=dict(color="#ff7f0e", dash="dash")),
            row=2, col=1
        )

        # Row 3: Drawdown
        fig.add_trace(
            go.Scatter(x=data.index, y=data.get("Drawdown", 0.0) * 100, name="Drawdown (%)", line=dict(color="#d62728"), fill="tozeroy"),
            row=3, col=1
        )

        # Row 4: Heatmap
        try:
            df_list = []
            for sym in config.symbols:
                cache_file = os.path.join(".cache", f"{sym}_{config.interval}.parquet")
                if os.path.exists(cache_file):
                    df_list.append(pd.read_parquet(cache_file)[["Close"]].rename(columns={"Close": sym}))
            if df_list:
                df_pivot = pd.concat(df_list, axis=1).pct_change().corr().fillna(0.0)
                fig.add_trace(
                    go.Heatmap(
                        z=df_pivot.values,
                        x=df_pivot.columns,
                        y=df_pivot.index,
                        colorscale="Coolwarm",
                        zmin=-1.0, zmax=1.0,
                        showscale=True
                    ),
                    row=4, col=1
                )
        except Exception:
            pass

    fig.update_layout(
        height=900 if not is_multi else 1000,
        title_text=f"Quantitative Strategy Backtest Report - {symbol if not is_multi else ', '.join(config.symbols)}",
        showlegend=True,
        template="plotly_white"
    )
    return fig


def export_html_report(
    data: pd.DataFrame,
    trades: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    config: StrategyConfig,
    file_path: str,
) -> None:
    """Generates a self-contained HTML report with styled tables and interactive Plotly chart."""
    try:
        import plotly.io as pio
        
        fig = create_plotly_figure(data, config.symbol, config, metrics)
        plotly_div = pio.to_html(fig, include_plotlyjs="cdn", full_html=False)

        currency = get_currency_symbol(config.symbol)
        
        # Calculate drawdown table
        df_dd = get_drawdown_table(data)
        dd_rows_html = ""
        for _, row in df_dd.iterrows():
            dd_rows_html += f"""
            <tr>
                <td>{row['Start Date']}</td>
                <td>{row['Peak Date']}</td>
                <td>{row['Recovery Date']}</td>
                <td style="color: #d62728; font-weight: bold;">{row['Max Drawdown (%)']:.2f}%</td>
            </tr>
            """
            
        # Calculate trade rows
        trade_rows_html = ""
        for t in trades[:100]:  # Show top 100 trades to keep HTML size reasonable
            pnl_class = "pnl-pos" if t['profitable'] else "pnl-neg"
            trade_rows_html += f"""
            <tr>
                <td>{t['symbol']}</td>
                <td>{t['entry_date']}</td>
                <td>{t['exit_date']}</td>
                <td>{currency}{t['entry_price']:.2f}</td>
                <td>{currency}{t['exit_price']:.2f}</td>
                <td class="{pnl_class}">{currency}{t['pnl_val']:.2f}</td>
                <td class="{pnl_class}">{t['pnl_pct']:.2f}%</td>
                <td>{t['holding_period_days']}</td>
                <td>{t['exit_reason']}</td>
            </tr>
            """
        if len(trades) > 100:
            trade_rows_html += f"""
            <tr>
                <td colspan="9" style="text-align: center; font-style: italic; color: #7f7f7f;">
                    Showing first 100 of {len(trades)} trades. Refer to Excel/JSON export for full trade log.
                </td>
            </tr>
            """

        # HTML template with beautiful premium design
        html_template = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Quantitative Backtest Report</title>
    <style>
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: #f8f9fa;
            color: #212529;
            margin: 0;
            padding: 40px 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: #ffffff;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        }}
        h1 {{
            color: #1a202c;
            margin-top: 0;
            border-bottom: 2px solid #e2e8f0;
            padding-bottom: 15px;
            font-size: 28px;
        }}
        h2 {{
            color: #2d3748;
            font-size: 20px;
            margin-top: 30px;
            border-bottom: 1px solid #edf2f7;
            padding-bottom: 8px;
        }}
        .metadata-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
            background: #f7fafc;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #e2e8f0;
        }}
        .meta-item span {{
            display: block;
            font-size: 12px;
            color: #718096;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .meta-item strong {{
            font-size: 16px;
            color: #2d3748;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }}
        .kpi-card {{
            background: #ffffff;
            border: 1px solid #e2e8f0;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 2px 4px rgba(0,0,0,0.02);
            transition: transform 0.2s;
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        }}
        .kpi-title {{
            font-size: 13px;
            color: #718096;
            margin-bottom: 5px;
            text-transform: uppercase;
        }}
        .kpi-val {{
            font-size: 22px;
            font-weight: bold;
            color: #1a202c;
        }}
        .kpi-val.pos {{ color: #38a169; }}
        .kpi-val.neg {{ color: #e53e3e; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
            font-size: 14px;
        }}
        th {{
            background-color: #edf2f7;
            color: #4a5568;
            font-weight: 600;
            text-align: left;
            padding: 12px;
            border-bottom: 2px solid #cbd5e0;
        }}
        td {{
            padding: 12px;
            border-bottom: 1px solid #edf2f7;
            color: #4d5464;
        }}
        tr:hover td {{
            background-color: #f7fafc;
        }}
        .pnl-pos {{
            color: #38a169;
            font-weight: bold;
        }}
        .pnl-neg {{
            color: #e53e3e;
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Quantitative Strategy Backtest Report</h1>
        
        <div class="metadata-grid">
            <div class="meta-item">
                <span>Symbol(s)</span>
                <strong>{config.symbol if len(config.symbols) == 1 else ", ".join(config.symbols)}</strong>
            </div>
            <div class="meta-item">
                <span>Strategy</span>
                <strong>{config.strategy_type.upper()}</strong>
            </div>
            <div class="meta-item">
                <span>Timeframe</span>
                <strong>{config.interval}</strong>
            </div>
            <div class="meta-item">
                <span>Backtest Period</span>
                <strong>{config.start_date} to {config.end_date}</strong>
            </div>
        </div>

        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-title">Strategy Return</div>
                <div class="kpi-val {'pos' if metrics['strategy_return'] >= 0 else 'neg'}">{metrics['strategy_return']*100:.2f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Buy & Hold Return</div>
                <div class="kpi-val {'pos' if metrics['buy_hold_return'] >= 0 else 'neg'}">{metrics['buy_hold_return']*100:.2f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Sharpe Ratio</div>
                <div class="kpi-val">{metrics['sharpe_ratio']:.4f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Sortino Ratio</div>
                <div class="kpi-val">{metrics.get('sortino_ratio', 0.0):.4f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Max Drawdown</div>
                <div class="kpi-val neg">{metrics['max_drawdown']*100:.2f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-title">Win Rate</div>
                <div class="kpi-val">{metrics['win_rate']*100:.2f}%</div>
            </div>
        </div>

        <h2>Interactive Performance Dashboard</h2>
        {plotly_div}

        <h2>Top 5 Peak Drawdown Periods</h2>
        <table>
            <thead>
                <tr>
                    <th>Start Date</th>
                    <th>Peak Date</th>
                    <th>Recovery Date</th>
                    <th>Max Drawdown</th>
                </tr>
            </thead>
            <tbody>
                {dd_rows_html if dd_rows_html else "<tr><td colspan='4' style='text-align: center;'>No drawdown periods detected.</td></tr>"}
            </tbody>
        </table>

        <h2>Executed Trades Log</h2>
        <table>
            <thead>
                <tr>
                    <th>Symbol</th>
                    <th>Entry Date</th>
                    <th>Exit Date</th>
                    <th>Entry Price</th>
                    <th>Exit Price</th>
                    <th>P&L (Val)</th>
                    <th>P&L (%)</th>
                    <th>Holding Period (Days)</th>
                    <th>Exit Reason</th>
                </tr>
            </thead>
            <tbody>
                {trade_rows_html if trade_rows_html else "<tr><td colspan='9' style='text-align: center;'>No trades executed during the backtest.</td></tr>"}
            </tbody>
        </table>
    </div>
</body>
</html>
"""
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html_template)
        logger.info("Exported self-contained HTML interactive report to %s", file_path)
    except Exception as e:
        logger.error("Failed to export HTML report: %s", e)


def export_excel_report(
    data: pd.DataFrame,
    trades: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    config: StrategyConfig,
    file_path: str,
) -> None:
    """Generates a rich multi-sheet Excel report using openpyxl."""
    try:
        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
            # 1. Summary Sheet
            summary_data = {
                "Metric": [
                    "Strategy Type",
                    "Backtest Period",
                    "Initial Capital",
                    "Final Value",
                    "Strategy Return (%)",
                    "Buy & Hold Return (%)",
                    "Sharpe Ratio",
                    "Sortino Ratio",
                    "Calmar Ratio",
                    "Omega Ratio",
                    "Max Drawdown (%)",
                    "Daily VaR (95%) (%)",
                    "Total Trades",
                    "Winning Trades",
                    "Win Rate (%)",
                    "Avg Trade P&L (%)",
                    "Profit Factor",
                    "Max Consecutive Losses",
                    "Avg Win/Loss Ratio",
                ],
                "Value": [
                    config.strategy_type.upper(),
                    f"{config.start_date} to {config.end_date}",
                    metrics.get("initial_capital", 0.0),
                    metrics.get("final_value", 0.0),
                    metrics.get("strategy_return", 0.0) * 100,
                    metrics.get("buy_hold_return", 0.0) * 100,
                    metrics.get("sharpe_ratio", 0.0),
                    metrics.get("sortino_ratio", 0.0),
                    metrics.get("calmar_ratio", 0.0),
                    metrics.get("omega_ratio", 0.0),
                    metrics.get("max_drawdown", 0.0) * 100,
                    metrics.get("var_95", 0.0) * 100,
                    metrics.get("total_trades", 0),
                    metrics.get("winning_trades", 0),
                    metrics.get("win_rate", 0.0) * 100,
                    metrics.get("avg_trade_pnl", 0.0) * 100,
                    metrics.get("profit_factor", 0.0),
                    metrics.get("max_consecutive_losses", 0),
                    metrics.get("avg_win_loss_ratio", 0.0),
                ]
            }
            df_summary = pd.DataFrame(summary_data)
            df_summary.to_excel(writer, sheet_name="Summary", index=False)
            
            # 2. Trades Sheet
            if trades:
                df_trades = pd.DataFrame(trades)
                if "pnl" in df_trades.columns:
                    df_trades = df_trades.drop(columns=["pnl"])
                df_trades.to_excel(writer, sheet_name="Trades", index=False)
            else:
                pd.DataFrame(columns=["No Trades Executed"]).to_excel(writer, sheet_name="Trades", index=False)

            # 3. Monthly Returns Sheet
            if "Strategy_Return" in data.columns and not data.empty:
                monthly_returns = data["Strategy_Return"].resample("ME").apply(lambda r: (1 + r).prod() - 1)
                df_m = pd.DataFrame({"Return": monthly_returns})
                df_m["Year"] = df_m.index.year
                df_m["Month"] = df_m.index.strftime("%b")
                df_pivot = df_m.pivot(index="Year", columns="Month", values="Return").fillna(0.0)
                months_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                existing_months = [m for m in months_order if m in df_pivot.columns]
                df_pivot = df_pivot[existing_months]
                df_pivot = df_pivot * 100
                df_pivot.to_excel(writer, sheet_name="Monthly Returns")
            else:
                pd.DataFrame(columns=["No Data"]).to_excel(writer, sheet_name="Monthly Returns", index=False)

            # 4. Drawdown Table Sheet
            df_dd = get_drawdown_table(data)
            df_dd.to_excel(writer, sheet_name="Drawdown Table", index=False)

        logger.info("Exported multi-sheet Excel workbook to %s", file_path)
    except Exception as e:
        logger.error("Failed to export Excel report: %s", e)
