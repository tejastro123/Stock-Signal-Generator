from __future__ import annotations

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.figure_factory as ff
from statsmodels.tsa.stattools import adfuller, acf, pacf

def run_adf_test(series: pd.Series) -> dict[str, any]:
    """
    Runs the Augmented Dickey-Fuller test to determine if a time series is stationary.
    """
    clean_series = series.dropna()
    if len(clean_series) < 20:
        return {"error": "Series too short to perform ADF test"}
        
    try:
        result = adfuller(clean_series)
        return {
            "test_statistic": float(result[0]),
            "p_value": float(result[1]),
            "used_lag": int(result[2]),
            "n_obs": int(result[3]),
            "critical_values": {k: float(v) for k, v in result[4].items()},
            "is_stationary": bool(result[1] < 0.05)
        }
    except Exception as ex:
        return {
            "test_statistic": 0.0,
            "p_value": 1.0,
            "used_lag": 0,
            "n_obs": len(clean_series),
            "critical_values": {"1%": 0.0, "5%": 0.0, "10%": 0.0},
            "is_stationary": False,
            "error": str(ex)
        }

def get_return_stats(returns: pd.Series) -> dict[str, float]:
    """
    Calculates key statistical descriptors for returns.
    """
    clean_returns = returns.dropna()
    return {
        "mean": float(clean_returns.mean()),
        "std": float(clean_returns.std()),
        "skewness": float(clean_returns.skew()),
        "kurtosis": float(clean_returns.kurtosis()),
        "min": float(clean_returns.min()),
        "max": float(clean_returns.max())
    }

def plot_return_distribution(returns: pd.Series, symbol: str) -> go.Figure:
    """
    Plots the return distribution with a normal distribution fit using Plotly.
    """
    clean_returns = returns.dropna() * 100 # Convert to percentage
    
    # Create distplot with curve
    hist_data = [clean_returns.values]
    group_labels = [f"{symbol} Daily Returns (%)"]
    
    fig = ff.create_distplot(
        hist_data, 
        group_labels, 
        bin_size=0.2, 
        show_rug=False,
        colors=["#00D4B2"]
    )
    
    fig.update_layout(
        title=f"Daily Return Distribution: {symbol}",
        xaxis_title="Daily Return (%)",
        yaxis_title="Density",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_rolling_volatility(returns: pd.Series, window: int = 20) -> go.Figure:
    """
    Plots the rolling volatility (standard deviation) of returns.
    """
    rolling_vol = returns.rolling(window=window).std().dropna() * np.sqrt(252) * 100 # Annualized %
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rolling_vol.index,
        y=rolling_vol.values,
        mode="lines",
        name=f"{window}-day Rolling Volatility",
        line=dict(color="#FF007F", width=2)
    ))
    
    fig.update_layout(
        title=f"Annualized Rolling Volatility ({window}-day window)",
        xaxis_title="Date",
        yaxis_title="Annualized Volatility (%)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_acf_pacf(returns: pd.Series, lags: int = 20) -> go.Figure:
    """
    Generates autocorrelation and partial autocorrelation bar charts in a single Plotly figure.
    """
    clean_returns = returns.dropna()
    acf_vals = acf(clean_returns, nlags=lags, fft=True)
    pacf_vals = pacf(clean_returns, nlags=lags)
    
    x_lags = list(range(lags + 1))
    
    fig = go.Figure()
    
    # ACF trace
    fig.add_trace(go.Bar(
        x=x_lags,
        y=acf_vals,
        name="ACF",
        marker_color="#1F77B4"
    ))
    
    # PACF trace
    fig.add_trace(go.Bar(
        x=x_lags,
        y=pacf_vals,
        name="PACF",
        marker_color="#FF7F0E"
    ))
    
    # Confidence intervals (95% CI = +/- 1.96 / sqrt(N))
    ci = 1.96 / np.sqrt(len(clean_returns))
    fig.add_hline(y=ci, line_dash="dash", line_color="gray", annotation_text="95% CI Upper")
    fig.add_hline(y=-ci, line_dash="dash", line_color="gray", annotation_text="95% CI Lower")
    
    fig.update_layout(
        title="Autocorrelation (ACF) & Partial Autocorrelation (PACF) Lags",
        xaxis_title="Lag",
        yaxis_title="Correlation Coefficient",
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig
