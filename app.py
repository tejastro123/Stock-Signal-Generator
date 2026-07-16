from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

# Import custom modules
from data_loader import DataLoader
from features import compute_indicators, generate_signals
from eda import run_adf_test, get_return_stats, plot_return_distribution, plot_rolling_volatility, plot_acf_pacf
from models import prepare_features_and_targets, train_ml_model, generate_future_forecast
from backtest import run_backtest
from optimization import optimize_parameters

# --------------------------------------------------
# Page Configurations
# --------------------------------------------------
st.set_page_config(
    page_title="Antigravity Quant Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "sent_webhooks" not in st.session_state:
    st.session_state["sent_webhooks"] = set()

# --------------------------------------------------
# Custom Glassmorphic Premium Styles
# --------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Font override */
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Gradient Header */
    .title-container {
        padding: 1.5rem 0rem;
        margin-bottom: 2rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-title {
        background: linear-gradient(135deg, #00f0ff 0%, #0072ff 50%, #8a2be2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin: 0;
        letter-spacing: -1px;
    }
    
    .sub-title {
        color: #8fa0c0;
        font-size: 1.1rem;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* Premium Glass Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 14px;
        padding: 1.2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        text-align: center;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        margin-bottom: 1rem;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(0, 240, 255, 0.25);
        box-shadow: 0 12px 40px 0 rgba(0, 240, 255, 0.1);
        background: rgba(255, 255, 255, 0.03);
    }
    
    .metric-val-pos {
        color: #00e676;
        font-size: 1.8rem;
        font-weight: 700;
        text-shadow: 0 0 10px rgba(0, 230, 118, 0.2);
    }
    
    .metric-val-neg {
        color: #ff1744;
        font-size: 1.8rem;
        font-weight: 700;
        text-shadow: 0 0 10px rgba(255, 23, 68, 0.2);
    }
    
    .metric-val-neu {
        color: #00b0ff;
        font-size: 1.8rem;
        font-weight: 700;
        text-shadow: 0 0 10px rgba(0, 176, 255, 0.2);
    }
    
    .metric-lbl {
        color: #90a4ae;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-top: 0.4rem;
        font-weight: 600;
    }
    
    /* Styled custom tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: rgba(255, 255, 255, 0.02);
        border-radius: 8px 8px 0px 0px;
        color: #90a4ae;
        padding-left: 20px;
        padding-right: 20px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-bottom: none;
    }

    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 114, 255, 0.15) !important;
        border-color: rgba(0, 240, 255, 0.4) !important;
        color: #ffffff !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Header Section
# --------------------------------------------------
st.markdown("""
<div class="title-container">
    <h1 class="main-title">⚡ Antigravity Quant Platform</h1>
    <p class="sub-title">Advanced multi-asset strategy testing, risk management, and ML signals.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Sidebar Configuration
# --------------------------------------------------
st.sidebar.header("🛠️ Run Parameters")

# Asset Input (supports comma-separated tickers)
indian_market = st.sidebar.checkbox(
    "Indian Market (.NS)", 
    value=False,
    help="Check this to automatically append .NS to tickers for NSE (e.g. RELIANCE -> RELIANCE.NS, TCS -> TCS.NS)"
)

default_ticker = "RELIANCE.NS" if indian_market else "AAPL"

ticker_input = st.sidebar.text_input(
    "Asset Ticker(s) (Comma separated)", 
    value=default_ticker, 
    help="e.g. AAPL, RELIANCE.NS, TCS.NS, ^NSEI (Nifty 50)"
)

tickers = []
for t in ticker_input.split(","):
    t_clean = t.strip().upper()
    if t_clean:
        if indian_market and not ("." in t_clean) and not t_clean.startswith("^"):
            t_clean = f"{t_clean}.NS"
        tickers.append(t_clean)

if not tickers:
    tickers = ["RELIANCE.NS" if indian_market else "AAPL"]

# Determine base currency
currency = "₹" if (tickers and (tickers[0].endswith(".NS") or tickers[0].endswith(".BO") or tickers[0] in ("^NSEI", "^BSESN"))) else "$"

# Date Range Picker
today = datetime.today()
default_start = today - timedelta(days=365 * 2) # 2 years lookback
start_date = st.sidebar.date_input("Start Date", default_start)
end_date = st.sidebar.date_input("End Date", today)

# Portfolio settings
st.sidebar.markdown("---")
st.sidebar.subheader("💰 Capital & Fees")

default_cap = 100000.0 if currency == "₹" else 10000.0
step_cap = 10000.0 if currency == "₹" else 1000.0
initial_capital = st.sidebar.number_input(f"Initial Capital ({currency})", value=default_cap, step=step_cap)
fee_pct = st.sidebar.slider("Transaction Cost (%)", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
transaction_cost = fee_pct / 100.0

# Strategy Selection
st.sidebar.markdown("---")
st.sidebar.subheader("📈 Trading Strategy")
strategy_type = st.sidebar.selectbox(
    "Select Strategy Model",
    ["SMA Crossover", "EMA Crossover", "RSI Reversion", "MACD Momentum", "Machine Learning (Random Forest)"]
)

# Render strategy parameters dynamically
strategy_params = {}
if strategy_type == "SMA Crossover":
    strategy_params["short"] = st.sidebar.number_input("Short SMA Window", value=20, min_value=2, max_value=100)
    strategy_params["long"] = st.sidebar.number_input("Long SMA Window", value=50, min_value=5, max_value=200)
    strategy_key = "sma_crossover"
elif strategy_type == "EMA Crossover":
    strategy_params["short"] = st.sidebar.number_input("Short EMA Window", value=20, min_value=2, max_value=100)
    strategy_params["long"] = st.sidebar.number_input("Long EMA Window", value=50, min_value=5, max_value=200)
    strategy_key = "ema_crossover"
elif strategy_type == "RSI Reversion":
    strategy_params["rsi_window"] = st.sidebar.number_input("RSI Period", value=14, min_value=2, max_value=50)
    strategy_params["rsi_low"] = st.sidebar.slider("Oversold (Buy) Threshold", min_value=10, max_value=45, value=30)
    strategy_params["rsi_high"] = st.sidebar.slider("Overbought (Sell) Threshold", min_value=55, max_value=90, value=70)
    strategy_key = "rsi"
elif strategy_type == "MACD Momentum":
    strategy_params["macd_fast"] = st.sidebar.number_input("Fast EMA Window", value=12, min_value=2, max_value=50)
    strategy_params["macd_slow"] = st.sidebar.number_input("Slow EMA Window", value=26, min_value=5, max_value=100)
    strategy_params["macd_signal"] = st.sidebar.number_input("Signal EMA Window", value=9, min_value=2, max_value=50)
    strategy_key = "macd"
else:
    st.sidebar.markdown("**ML Strategy Settings**")
    strategy_params["predict_horizon"] = st.sidebar.slider("Prediction Horizon (Days)", min_value=1, max_value=20, value=5)
    strategy_params["threshold"] = st.sidebar.slider("Target Return Threshold (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1) / 100.0
    strategy_params["test_size"] = st.sidebar.slider("Testing Split Ratio (%)", min_value=10, max_value=40, value=20) / 100.0
    strategy_params["force_retrain"] = st.sidebar.checkbox("Force Model Retrain", value=False, help="Force retrain the ML model instead of using cached model from disk.")
    strategy_key = "ml"

# Risk Management
st.sidebar.markdown("---")
st.sidebar.subheader("🛡️ Risk Management")
sl_toggle = st.sidebar.checkbox("Enable Stop-Loss (SL)")
stop_loss = st.sidebar.slider("Stop-Loss (%)", 0.5, 15.0, 5.0, 0.5) / 100.0 if sl_toggle else None

tp_toggle = st.sidebar.checkbox("Enable Take-Profit (TP)")
take_profit = st.sidebar.slider("Take-Profit (%)", 1.0, 50.0, 15.0, 1.0) / 100.0 if tp_toggle else None

ts_toggle = st.sidebar.checkbox("Enable Trailing Stop")
trailing_stop = st.sidebar.slider("Trailing Stop (%)", 0.5, 15.0, 3.0, 0.5) / 100.0 if ts_toggle else None

# Parameter Optimization
optimize_toggle = False
if strategy_key != "ml":
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Optimization")
    optimize_toggle = st.sidebar.checkbox("Optimize Parameters", help="Run Parameter Grid Search Optimization")

# Future Forecasting
st.sidebar.markdown("---")
st.sidebar.subheader("🔮 Future Forecasting")
forecast_toggle = st.sidebar.checkbox("Enable Future Projection", value=False, help="Project stock prices and signals into the future using an auto-regressive model.")
forecast_days = 30
webhook_url = ""
if forecast_toggle:
    forecast_days = st.sidebar.slider("Forecast Horizon (Days)", min_value=5, max_value=180, value=30, step=5, help="Number of business days to project into the future.")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔔 Signal Webhook Alerts")
    webhook_url = st.sidebar.text_input("Webhook URL (Discord/Slack)", value="", help="Webhook URL to receive future forecast signal alerts.")
    test_webhook_btn = st.sidebar.button("🧪 Send Test Alert")
    if test_webhook_btn and webhook_url:
        import requests
        try:
            payload = {
                "text": "🔔 **Antigravity Quant Platform**: Webhook alerts integrated successfully! Ready to dispatch live trade signals."
            }
            res = requests.post(webhook_url, json=payload, timeout=5)
            if res.status_code in (200, 204):
                st.sidebar.success("Test alert sent!")
            else:
                st.sidebar.error(f"Failed: HTTP {res.status_code}")
        except Exception as ex:
            st.sidebar.error(f"Error: {ex}")

# Trigger run button
run_btn = st.sidebar.button("🚀 Run Backtest", width="stretch")

# Cache fetched data to avoid refetching on UI tweaks unless ticker/dates change
@st.cache_data(ttl=600)
def load_data_cached(sym: str, start: str, end: str):
    return DataLoader.fetch_data(sym, start, end, use_cache=True)

# --------------------------------------------------
# Main Navigation Tabs
# --------------------------------------------------
is_multi = len(tickers) > 1

tab_names = ["📈 Performance Summary", "💼 Portfolio Analytics" if is_multi else "📊 Statistical EDA", "🤖 Machine Learning model"]
if is_multi:
    tab_names.append("📊 Statistical EDA (Asset 1)")
if forecast_toggle:
    tab_names.append("🔮 Future Projections")
    
tabs = st.tabs(tab_names)

# --------------------------------------------------
# Execution & Data Loading for Tickers
# --------------------------------------------------
all_ticker_data = {}
all_ticker_metrics = {}
all_ticker_trades = {}

try:
    for t in tickers:
        df_raw = load_data_cached(t, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
        all_ticker_data[t] = df_raw
except Exception as e:
    st.error(f"Failed to fetch data. Please check ticker symbol spelling and internet connection. Details: {e}")
    st.stop()

# --------------------------------------------------
# Calculate Strategy Results per Ticker
# --------------------------------------------------
individual_results = {}

for t in tickers:
    df_raw = all_ticker_data[t]
    
    # Run strategy model
    if strategy_key == "ml":
        if forecast_toggle:
            df_combined = generate_future_forecast(df_raw, forecast_horizon=forecast_days)
        else:
            df_combined = df_raw.copy()
            df_combined["Forecast_Flag"] = False
            
        df_indicators = compute_indicators(
            df_combined,
            short_window=strategy_params.get("short", 20),
            long_window=strategy_params.get("long", 50),
            rsi_window=strategy_params.get("rsi_window", 14),
            macd_fast=strategy_params.get("macd_fast", 12),
            macd_slow=strategy_params.get("macd_slow", 26),
            macd_signal=strategy_params.get("macd_signal", 9)
        )
        
        # We run prepare_features_and_targets on the historical slice
        df_hist_ind = df_indicators[df_indicators["Forecast_Flag"] == False]
        df_ml_ready, feature_cols, target_col = prepare_features_and_targets(
            df_hist_ind,
            predict_horizon=strategy_params["predict_horizon"],
            threshold=strategy_params["threshold"]
        )
        
        if len(df_ml_ready) >= 100:
            import os
            import joblib
            import hashlib
            import json
            
            # Construct a configuration signature hash
            config_dict = {
                "ticker": t,
                "features": sorted(feature_cols),
                "target": target_col,
                "test_size": strategy_params["test_size"],
                "data_len": len(df_ml_ready),
                "start_date": str(df_ml_ready.index[0]),
                "end_date": str(df_ml_ready.index[-1]),
                "horizon": strategy_params["predict_horizon"],
                "threshold": strategy_params["threshold"]
            }
            config_hash = hashlib.md5(json.dumps(config_dict, sort_keys=True).encode()).hexdigest()
            os.makedirs(".models", exist_ok=True)
            cache_file = f".models/{t}_{config_hash}.joblib"
            
            model_loaded = False
            if not strategy_params.get("force_retrain", False) and os.path.exists(cache_file):
                try:
                    cached_pack = joblib.load(cache_file)
                    model = cached_pack["model"]
                    ml_metrics = cached_pack["metrics"]
                    test_results = cached_pack["test_results"]
                    model_loaded = True
                    st.sidebar.info(f"Loaded cached model for {t}")
                except Exception as ex:
                    st.sidebar.warning(f"Could not load cached model for {t}: {ex}")
                    
            if not model_loaded:
                model, ml_metrics, test_results = train_ml_model(
                    df_ml_ready,
                    features=feature_cols,
                    target=target_col,
                    test_size=strategy_params["test_size"]
                )
                try:
                    joblib.dump({
                        "model": model,
                        "metrics": ml_metrics,
                        "test_results": test_results
                    }, cache_file)
                    st.sidebar.info(f"Cached trained model for {t}")
                except Exception as ex:
                    st.sidebar.warning(f"Failed to cache model to disk: {ex}")
            
            # If forecast is enabled, project future ML signals
            if forecast_toggle:
                df_future_ind = df_indicators[df_indicators["Forecast_Flag"] == True].copy()
                from features import generate_lag_features
                df_future_ind = generate_lag_features(df_future_ind)
                df_future_ind["EMA_ratio"] = df_future_ind["EMA_short"] / df_future_ind["EMA_long"]
                df_future_ind["SMA_ratio"] = df_future_ind["SMA_short"] / df_future_ind["SMA_long"]
                bb_range = df_future_ind["BB_Upper"] - df_future_ind["BB_Lower"]
                df_future_ind["BB_Position"] = np.where(bb_range > 0, (df_future_ind["Close"] - df_future_ind["BB_Lower"]) / bb_range, 0.5)
                df_future_ind["MACD_pct"] = df_future_ind["MACD"] / df_future_ind["Close"]
                df_future_ind["MACD_Hist_pct"] = df_future_ind["MACD_Hist"] / df_future_ind["Close"]
                df_future_ind["ATR_pct"] = df_future_ind["ATR"] / df_future_ind["Close"]
                
                df_future_clean = df_future_ind.dropna(subset=feature_cols).copy()
                if not df_future_clean.empty:
                    y_pred_future = model.predict(df_future_clean[feature_cols])
                    y_prob_future = model.predict_proba(df_future_clean[feature_cols])[:, 1]
                    df_future_clean["Predicted_Class"] = y_pred_future
                    df_future_clean["Predicted_Prob"] = y_prob_future
                    df_future_clean["ML_Position"] = df_future_clean["Predicted_Class"]
                    combined_test = pd.concat([test_results, df_future_clean])
                else:
                    combined_test = test_results.copy()
            else:
                combined_test = test_results.copy()
                
            combined_test["Signal"] = combined_test["ML_Position"].diff().fillna(0.0)
            
            # Backtest historical part only
            hist_test_results = combined_test[combined_test["Forecast_Flag"] == False]
            result_df_hist, trade_log, metrics = run_backtest(
                hist_test_results,
                initial_capital=initial_capital,
                transaction_cost=transaction_cost,
                stop_loss_pct=stop_loss,
                take_profit_pct=take_profit,
                trailing_stop_pct=trailing_stop
            )
            
            future_test_results = combined_test[combined_test["Forecast_Flag"] == True]
            result_df = pd.concat([result_df_hist, future_test_results])
            individual_results[t] = (result_df, trade_log, metrics, ml_metrics)
        else:
            st.warning(f"Insufficient data for machine learning model training on {t}.")
    else:
        if forecast_toggle:
            df_combined = generate_future_forecast(df_raw, forecast_horizon=forecast_days)
        else:
            df_combined = df_raw.copy()
            df_combined["Forecast_Flag"] = False
            
        df_indicators = compute_indicators(
            df_combined,
            short_window=strategy_params.get("short", 20),
            long_window=strategy_params.get("long", 50),
            rsi_window=strategy_params.get("rsi_window", 14),
            macd_fast=strategy_params.get("macd_fast", 12),
            macd_slow=strategy_params.get("macd_slow", 26),
            macd_signal=strategy_params.get("macd_signal", 9)
        )
        
        df_signals = generate_signals(
            df_indicators,
            strategy_type=strategy_key,
            rsi_lower=strategy_params.get("rsi_low", 30.0),
            rsi_upper=strategy_params.get("rsi_high", 70.0)
        )
        
        # Split history vs future
        df_hist_sig = df_signals[df_signals["Forecast_Flag"] == False]
        result_df_hist, trade_log, metrics = run_backtest(
            df_hist_sig,
            initial_capital=initial_capital,
            transaction_cost=transaction_cost,
            stop_loss_pct=stop_loss,
            take_profit_pct=take_profit,
            trailing_stop_pct=trailing_stop
        )
        
        df_future_sig = df_signals[df_signals["Forecast_Flag"] == True]
        result_df = pd.concat([result_df_hist, df_future_sig])
        individual_results[t] = (result_df, trade_log, metrics, None)

# Dispatch Webhook Alerts for Projected Signals
if forecast_toggle and webhook_url:
    for t in tickers:
        res_df, _, _, _ = individual_results[t]
        future_signals = res_df[(res_df["Forecast_Flag"] == True) & (res_df["Signal"] != 0)]
        for date_idx, row in future_signals.iterrows():
            date_str = date_idx.strftime("%Y-%m-%d")
            sig_type = "BUY" if row["Signal"] == 1 else "SELL"
            webhook_key = f"{t}_{date_str}_{sig_type}"
            if webhook_key not in st.session_state["sent_webhooks"]:
                import requests
                try:
                    payload = {
                        "text": f"🔮 **Projected Future Signal Triggered**\n"
                                f"📈 **Asset Ticker**: `{t}`\n"
                                f"📅 **Estimated Date**: `{date_str}`\n"
                                f"🔔 **Action**: `{sig_type}`\n"
                                f"💵 **Projected Price**: {currency}{row['Close']:,.2f}\n"
                                f"🎯 **Strategy Configuration**: `{strategy_type}`"
                    }
                    requests.post(webhook_url, json=payload, timeout=5)
                    st.session_state["sent_webhooks"].add(webhook_key)
                except Exception:
                    pass

# Clean up tickers list if any ML run failed to generate output
tickers = [t for t in tickers if t in individual_results]
if not tickers:
    st.error("No tickers could be successfully processed.")
    st.stop()

# --------------------------------------------------
# Tab 1: Performance Summary (Portfolio or Single Ticker)
# --------------------------------------------------
with tabs[0]:
    if not is_multi:
        # Single Asset Layout
        t = tickers[0]
        result_df, trade_log, metrics, ml_metrics = individual_results[t]
        
        st.subheader(f"📊 {t} Key Performance Metrics")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        
        ret_val = metrics['strategy_return'] * 100
        ret_class = "metric-val-pos" if ret_val >= 0 else "metric-val-neg"
        bh_val = metrics['buy_hold_return'] * 100
        bh_class = "metric-val-pos" if bh_val >= 0 else "metric-val-neg"
        sharpe_val = metrics['sharpe_ratio']
        sharpe_class = "metric-val-pos" if sharpe_val >= 1 else ("metric-val-neu" if sharpe_val >= 0 else "metric-val-neg")
        dd_val = metrics['max_drawdown'] * 100
        dd_class = "metric-val-neg" if dd_val < -15 else "metric-val-pos"
        win_val = metrics['win_rate'] * 100
        win_class = "metric-val-pos" if win_val >= 50 else "metric-val-neu"
        
        with c1:
            st.markdown(f'<div class="metric-card"><div class="{ret_class}">{ret_val:.2f}%</div><div class="metric-lbl">Strategy Return</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card"><div class="{bh_class}">{bh_val:.2f}%</div><div class="metric-lbl">Buy & Hold Return</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card"><div class="{sharpe_class}">{sharpe_val:.3f}</div><div class="metric-lbl">Sharpe Ratio</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="metric-card"><div class="{dd_class}">{dd_val:.2f}%</div><div class="metric-lbl">Max Drawdown</div></div>', unsafe_allow_html=True)
        with c5:
            st.markdown(f'<div class="metric-card"><div class="{win_class}">{win_val:.1f}%</div><div class="metric-lbl">Trade Win Rate</div></div>', unsafe_allow_html=True)
        with c6:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{metrics["total_trades"]}</div><div class="metric-lbl">Total Trades</div></div>', unsafe_allow_html=True)
            
        # Draw charts
        st.subheader("📈 Performance Visualization")
        
        has_forecast = "Forecast_Flag" in result_df.columns and result_df["Forecast_Flag"].any()
        fig_price = go.Figure()
        
        if has_forecast:
            hist_df = result_df[result_df["Forecast_Flag"] == False]
            future_df = result_df[result_df["Forecast_Flag"] == True]
            if not hist_df.empty:
                future_plot_df = pd.concat([hist_df.iloc[-1:], future_df])
            else:
                future_plot_df = future_df
                
            # Confidence Band Upper
            fig_price.add_trace(go.Scatter(
                x=future_plot_df.index, y=future_plot_df["Close_Upper"],
                line=dict(width=0), mode="lines", showlegend=False, name="Upper Bound"
            ))
            # Confidence Band Lower
            fig_price.add_trace(go.Scatter(
                x=future_plot_df.index, y=future_plot_df["Close_Lower"],
                line=dict(width=0), mode="lines", fill="tonexty",
                fillcolor="rgba(255, 0, 255, 0.06)", showlegend=True, name="95% Confidence Band"
            ))
            
            fig_price.add_trace(go.Scatter(
                x=hist_df.index, y=hist_df["Close"],
                mode="lines", name="Historical Price", line=dict(color="#00f0ff", width=2)
            ))
            fig_price.add_trace(go.Scatter(
                x=future_plot_df.index, y=future_plot_df["Close"],
                mode="lines", name=f"Forecasted Price ({forecast_days}d)", line=dict(color="#ff00ff", width=2.5, dash="dash")
            ))
        else:
            fig_price.add_trace(go.Scatter(
                x=result_df.index, y=result_df["Close"],
                mode="lines", name="Price", line=dict(color="#00f0ff", width=2)
            ))
        
        # Overlay moving averages if applicable
        if strategy_key in ("sma_crossover", "ema_crossover"):
            ma_short_col = "SMA_short" if strategy_key == "sma_crossover" else "EMA_short"
            ma_long_col = "SMA_long" if strategy_key == "sma_crossover" else "EMA_long"
            fig_price.add_trace(go.Scatter(
                x=result_df.index, y=result_df[ma_short_col],
                mode="lines", name=f"Short MA ({strategy_params['short']}d)", line=dict(color="#FF8A00", width=1.5, dash="dash")
            ))
            fig_price.add_trace(go.Scatter(
                x=result_df.index, y=result_df[ma_long_col],
                mode="lines", name=f"Long MA ({strategy_params['long']}d)", line=dict(color="#AA00FF", width=1.5, dash="dash")
            ))
            
        # Draw Signals
        if has_forecast:
            hist_buys = result_df[(result_df["Signal"] == 1) & (result_df["Forecast_Flag"] == False)]
            hist_sells = result_df[(result_df["Signal"] == -1) & (result_df["Forecast_Flag"] == False)]
            future_buys = result_df[(result_df["Signal"] == 1) & (result_df["Forecast_Flag"] == True)]
            future_sells = result_df[(result_df["Signal"] == -1) & (result_df["Forecast_Flag"] == True)]
            
            fig_price.add_trace(go.Scatter(
                x=hist_buys.index, y=hist_buys["Close"],
                mode="markers", name="Buy Signal",
                marker=dict(symbol="triangle-up", size=14, color="#00ff88", line=dict(color="#ffffff", width=1))
            ))
            fig_price.add_trace(go.Scatter(
                x=hist_sells.index, y=hist_sells["Close"],
                mode="markers", name="Sell Signal",
                marker=dict(symbol="triangle-down", size=14, color="#ff3366", line=dict(color="#ffffff", width=1))
            ))
            fig_price.add_trace(go.Scatter(
                x=future_buys.index, y=future_buys["Close"],
                mode="markers", name="🔮 Future Buy",
                marker=dict(symbol="star", size=16, color="#00ff88", line=dict(color="#ffffff", width=1.5))
            ))
            fig_price.add_trace(go.Scatter(
                x=future_sells.index, y=future_sells["Close"],
                mode="markers", name="🔮 Future Sell",
                marker=dict(symbol="star", size=16, color="#ff3366", line=dict(color="#ffffff", width=1.5))
            ))
        else:
            buys = result_df[result_df["Signal"] == 1]
            sells = result_df[result_df["Signal"] == -1]
            fig_price.add_trace(go.Scatter(
                x=buys.index, y=buys["Close"],
                mode="markers", name="Buy Signal",
                marker=dict(symbol="triangle-up", size=14, color="#00ff88", line=dict(color="#ffffff", width=1))
            ))
            fig_price.add_trace(go.Scatter(
                x=sells.index, y=sells["Close"],
                mode="markers", name="Sell Signal",
                marker=dict(symbol="triangle-down", size=14, color="#ff3366", line=dict(color="#ffffff", width=1))
            ))
            
        fig_price.update_layout(
            title=f"{t} Price & Signals Timeline", xaxis_title="Date", yaxis_title=f"Price ({'INR' if currency == '₹' else 'USD'})",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=400
        )
        st.plotly_chart(fig_price, width="stretch")
        
        # Equity curve comparison (Historical only)
        fig_equity = go.Figure()
        hist_only_df = result_df[result_df["Forecast_Flag"] == False] if "Forecast_Flag" in result_df.columns else result_df
        fig_equity.add_trace(go.Scatter(
            x=hist_only_df.index, y=hist_only_df["Strategy_Equity"],
            mode="lines", name="Strategy Equity", line=dict(color="#00ff88", width=2.5)
        ))
        fig_equity.add_trace(go.Scatter(
            x=hist_only_df.index, y=hist_only_df["BuyHold_Equity"],
            mode="lines", name="Buy & Hold Equity", line=dict(color="#8888aa", width=1.5, dash="dash")
        ))
        fig_equity.update_layout(
            title="Equity Curve Comparison", xaxis_title="Date", yaxis_title=f"Portfolio Value ({currency})",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=350
        )
        st.plotly_chart(fig_equity, width="stretch")
        
        # Grid Search results if checked
        if optimize_toggle:
            st.subheader("⚙️ Parameter Optimization Grid Search")
            with st.spinner("Running grid search optimization..."):
                df_opt_results = optimize_parameters(
                    all_ticker_data[t],
                    strategy_type=strategy_key,
                    initial_capital=initial_capital,
                    transaction_cost=transaction_cost,
                    stop_loss_pct=stop_loss,
                    take_profit_pct=take_profit,
                    trailing_stop_pct=trailing_stop
                )
                if not df_opt_results.empty:
                    st.success("Optimization search completed!")
                    st.dataframe(df_opt_results, width="stretch", height=250)
                else:
                    st.info("No grid combinations search was completed.")
                    
        # Trade Log
        st.subheader("📋 Trade Logs")
        if trade_log:
            trades_df = pd.DataFrame(trade_log)
            trades_df["pnl"] = trades_df["pnl"] * 100
            trades_df.columns = ["Entry Date", "Exit Date", f"Entry Price ({currency})", f"Exit Price ({currency})", "Trade P&L (%)", "Win", "Exit Reason"]
            
            # Format
            trades_df[f"Entry Price ({currency})"] = trades_df[f"Entry Price ({currency})"].map("{:,.2f}".format)
            trades_df[f"Exit Price ({currency})"] = trades_df[f"Exit Price ({currency})"].map("{:,.2f}".format)
            trades_df["Trade P&L (%)"] = trades_df["Trade P&L (%)"].map("{:+.2f}%".format)
            
            st.dataframe(trades_df, width="stretch", height=250)
        else:
            st.info("No trades were executed in the strategy.")
            
    else:
        # ----------------------------------------------------
        # Multi-Asset Summary Layout
        # ----------------------------------------------------
        st.subheader("💼 Combined Equal-Weighted Portfolio Performance")
        
        # Gather all returns to compute portfolio equity
        portfolio_returns = []
        bh_portfolio_returns = []
        
        # Find intersecting dates across all asset results to align returns
        common_index = None
        for t in tickers:
            res_df = individual_results[t][0]
            if common_index is None:
                common_index = res_df.index
            else:
                common_index = common_index.intersection(res_df.index)
                
        # Re-index and get returns
        for t in tickers:
            res_df = individual_results[t][0].loc[common_index]
            portfolio_returns.append(res_df["Strategy_Return"])
            bh_portfolio_returns.append(res_df["Market_Return"])
            
        # Compile equal weighted returns (mean of daily returns)
        port_ret_series = pd.DataFrame(portfolio_returns).T.mean(axis=1)
        bh_port_ret_series = pd.DataFrame(bh_portfolio_returns).T.mean(axis=1)
        
        # Calculate portfolio curves
        port_equity = initial_capital * (1.0 + port_ret_series).cumprod()
        bh_port_equity = initial_capital * (1.0 + bh_port_ret_series).cumprod()
        
        # Portfolio level metrics
        final_port_val = port_equity.iloc[-1]
        final_bh_val = bh_port_equity.iloc[-1]
        port_return = (final_port_val - initial_capital) / initial_capital
        bh_return = (final_bh_val - initial_capital) / initial_capital
        
        port_sharpe = (port_ret_series.mean() / port_ret_series.std() * np.sqrt(252)) if port_ret_series.std() != 0 else 0.0
        
        port_peak = port_equity.cummax()
        port_drawdowns = (port_equity - port_peak) / port_peak
        port_max_dd = port_drawdowns.min()
        
        total_trades_all = sum(individual_results[t][2]["total_trades"] for t in tickers)
        
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(f'<div class="metric-card"><div class="{"metric-val-pos" if port_return >= 0 else "metric-val-neg"}">{port_return*100:.2f}%</div><div class="metric-lbl">Portfolio Return</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card"><div class="{"metric-val-pos" if bh_return >= 0 else "metric-val-neg"}">{bh_return*100:.2f}%</div><div class="metric-lbl">Buy & Hold Return</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card"><div class="{"metric-val-pos" if port_sharpe >= 1 else "metric-val-neu"}">{port_sharpe:.3f}</div><div class="metric-lbl">Portfolio Sharpe</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neg">{port_max_dd*100:.2f}%</div><div class="metric-lbl">Portfolio Max DD</div></div>', unsafe_allow_html=True)
        with c5:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{total_trades_all}</div><div class="metric-lbl">Total Trades (All)</div></div>', unsafe_allow_html=True)
            
        # Plot Portfolio Curves
        fig_port = go.Figure()
        fig_port.add_trace(go.Scatter(
            x=common_index, y=port_equity,
            mode="lines", name="Portfolio Strategy Equity", line=dict(color="#00ff88", width=2.5)
        ))
        fig_port.add_trace(go.Scatter(
            x=common_index, y=bh_port_equity,
            mode="lines", name="Buy & Hold Portfolio", line=dict(color="#8888aa", width=1.5, dash="dash")
        ))
        fig_port.update_layout(
            title="Portfolio Equity Comparison (Equal Weighted Rebalanced Daily)",
            xaxis_title="Date", yaxis_title=f"Portfolio Value ({currency})",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=400
        )
        st.plotly_chart(fig_port, width="stretch")
        
        # Individual Ticker breakdown table
        st.subheader("📋 Asset Breakdown Summary")
        breakdown_rows = []
        for t in tickers:
            met = individual_results[t][2]
            breakdown_rows.append({
                "Asset Ticker": t,
                "Strategy Return": f"{met['strategy_return']*100:.2f}%",
                "Buy & Hold Return": f"{met['buy_hold_return']*100:.2f}%",
                "Sharpe Ratio": f"{met['sharpe_ratio']:.3f}",
                "Max Drawdown": f"{met['max_drawdown']*100:.2f}%",
                "Trades": met["total_trades"],
                "Win Rate": f"{met['win_rate']*100:.2f}%"
            })
        st.dataframe(pd.DataFrame(breakdown_rows), width="stretch")

# --------------------------------------------------
# Tab 2: Portfolio Analytics or Statistical EDA
# --------------------------------------------------
with tabs[1]:
    if is_multi:
        st.subheader("💼 Portfolio Diversification & Correlation Analysis")
        
        # Build returns DataFrame to run correlation matrix
        returns_df = pd.DataFrame()
        for t in tickers:
            returns_df[t] = all_ticker_data[t]["Close"].pct_change()
            
        corr_matrix = returns_df.corr()
        
        # Plot correlation heatmap
        fig_heat = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale="Viridis",
            zmin=-1, zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            hoverongaps=False
        ))
        fig_heat.update_layout(
            title="Daily Returns Correlation Heatmap",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400
        )
        st.plotly_chart(fig_heat, width="stretch")
        
        # Dynamic comparison plot of all asset strategy equities
        fig_all_eq = go.Figure()
        for t in tickers:
            res_df = individual_results[t][0]
            fig_all_eq.add_trace(go.Scatter(
                x=res_df.index, y=res_df["Strategy_Equity"],
                mode="lines", name=f"{t} Strategy"
            ))
        fig_all_eq.update_layout(
            title="Asset-Level Equity Growth Comparison",
            xaxis_title="Date", yaxis_title=f"Equity Value ({currency})",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=350
        )
        st.plotly_chart(fig_all_eq, width="stretch")
        
    else:
        # EDA for Single Asset
        t = tickers[0]
        st.subheader(f"📊 Statistical Returns Analysis for {t}")
        returns_series = all_ticker_data[t]["Close"].pct_change()
        
        stats = get_return_stats(returns_series)
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{stats["mean"]*100:+.4f}%</div><div class="metric-lbl">Mean Return (Daily)</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{stats["std"]*100:.4f}%</div><div class="metric-lbl">Daily Volatility</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{stats["skewness"]:.3f}</div><div class="metric-lbl">Skewness</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{stats["kurtosis"]:.3f}</div><div class="metric-lbl">Excess Kurtosis</div></div>', unsafe_allow_html=True)
        with c5:
            adf_res = run_adf_test(returns_series)
            status = "Stationary" if adf_res["is_stationary"] else "Non-Stationary"
            status_color = "metric-val-pos" if adf_res["is_stationary"] else "metric-val-neg"
            st.markdown(f'<div class="metric-card"><div class="{status_color}">{status}</div><div class="metric-lbl">ADF Stat test</div></div>', unsafe_allow_html=True)
            
        with st.expander("🔍 Augmented Dickey-Fuller (ADF) Test Details"):
            if "error" in adf_res:
                st.warning(f"ADF test skipped: {adf_res['error']}")
            else:
                st.write(f"**ADF Test Statistic**: {adf_res['test_statistic']:.4f}")
                st.write(f"**p-value**: {adf_res['p_value']:.4e}")
                st.write(f"**Lags Used**: {adf_res['used_lag']}")
                st.write(f"**Observations Count**: {adf_res['n_obs']}")
            
        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(plot_return_distribution(returns_series, t), width="stretch")
        with col_r:
            st.plotly_chart(plot_rolling_volatility(returns_series), width="stretch")
            
        st.plotly_chart(plot_acf_pacf(returns_series), width="stretch")

# --------------------------------------------------
# Tab 3: Machine Learning Model
# --------------------------------------------------
with tabs[2]:
    if strategy_key != "ml":
        st.info("💡 Select the **Machine Learning (Random Forest)** strategy in the sidebar to activate the ML model pipeline and see training metrics.")
    else:
        # Show diagnostics for Asset 1
        t = tickers[0]
        result_df, trade_log, metrics, ml_metrics = individual_results[t]
        
        if ml_metrics:
            st.subheader(f"🤖 Machine Learning Diagnostics (Shown for {t})")
            
            m1, m2, m3, m4 = st.columns(4)
            acc = ml_metrics["accuracy"] * 100
            prec = ml_metrics["precision"] * 100
            rec = ml_metrics["recall"] * 100
            f1 = ml_metrics["f1"] * 100
            
            with m1:
                st.markdown(f'<div class="metric-card"><div class="metric-val-pos">{acc:.1f}%</div><div class="metric-lbl">Model Accuracy</div></div>', unsafe_allow_html=True)
            with m2:
                st.markdown(f'<div class="metric-card"><div class="metric-val-pos">{prec:.1f}%</div><div class="metric-lbl">Precision (Buy Calls)</div></div>', unsafe_allow_html=True)
            with m3:
                st.markdown(f'<div class="metric-card"><div class="metric-val-pos">{rec:.1f}%</div><div class="metric-lbl">Recall (Buy Calls)</div></div>', unsafe_allow_html=True)
            with m4:
                st.markdown(f'<div class="metric-card"><div class="metric-val-pos">{f1:.1f}%</div><div class="metric-lbl">F1 Score</div></div>', unsafe_allow_html=True)
                
            c_l, c_r = st.columns([1, 1.2])
            with c_l:
                importances_dict = ml_metrics["feature_importances"]
                sorted_imp = sorted(importances_dict.items(), key=lambda x: x[1], reverse=True)
                feats, vals = zip(*sorted_imp)
                
                fig_imp = go.Figure()
                fig_imp.add_trace(go.Bar(
                    x=list(vals), y=list(feats), orientation='h',
                    marker=dict(color=list(vals), colorscale='Viridis')
                ))
                fig_imp.update_layout(
                    title="Feature Importances (Information Gain)", xaxis_title="Importance Score", yaxis_title="Feature Name",
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis=dict(autorange="reversed"), height=400
                )
                st.plotly_chart(fig_imp, width="stretch")
                
            with c_r:
                fig_prob = go.Figure()
                fig_prob.add_trace(go.Scatter(
                    x=result_df.index, y=result_df["Predicted_Prob"], mode="lines",
                    name="Buy Probability", line=dict(color="#00f0ff", width=2)
                ))
                fig_prob.add_hline(y=0.5, line_dash="dash", line_color="#8888aa", annotation_text="Threshold (0.50)")
                fig_prob.update_layout(
                    title="Model Predicted Buy Probability over Test Period", xaxis_title="Date", yaxis_title="Probability",
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis=dict(range=[0, 1]), height=400
                )
                st.plotly_chart(fig_prob, width="stretch")

# --------------------------------------------------
# Tab 4: Statistical EDA for Asset 1 (Only rendered if is_multi)
# --------------------------------------------------
if is_multi:
    with tabs[3]:
        t = tickers[0]
        st.subheader(f"📊 Statistical Returns Analysis for {t}")
        returns_series = all_ticker_data[t]["Close"].pct_change()
        
        stats = get_return_stats(returns_series)
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{stats["mean"]*100:+.4f}%</div><div class="metric-lbl">Mean Return (Daily)</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{stats["std"]*100:.4f}%</div><div class="metric-lbl">Daily Volatility</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{stats["skewness"]:.3f}</div><div class="metric-lbl">Skewness</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{stats["kurtosis"]:.3f}</div><div class="metric-lbl">Excess Kurtosis</div></div>', unsafe_allow_html=True)
        with c5:
            adf_res = run_adf_test(returns_series)
            status = "Stationary" if adf_res["is_stationary"] else "Non-Stationary"
            status_color = "metric-val-pos" if adf_res["is_stationary"] else "metric-val-neg"
            st.markdown(f'<div class="metric-card"><div class="{status_color}">{status}</div><div class="metric-lbl">ADF Stat test</div></div>', unsafe_allow_html=True)
            
        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(plot_return_distribution(returns_series, t), width="stretch")
        with col_r:
            st.plotly_chart(plot_rolling_volatility(returns_series), width="stretch")
            
        st.plotly_chart(plot_acf_pacf(returns_series), width="stretch")

# --------------------------------------------------
# Tab 5: Future Projections (Only rendered if forecast_toggle is True)
# --------------------------------------------------
if forecast_toggle:
    with tabs[-1]:
        st.subheader("🔮 Projected Future Price Trends & Buy/Sell Signals")
        st.markdown("This tab displays future projected stock price paths and hypothetical crossover trading signals based on the active strategy rules and the auto-regressive Ridge regressor.")
        
        if is_multi:
            selected_proj_ticker = st.selectbox("Select Asset to view Projections", tickers, key="proj_ticker_select")
        else:
            selected_proj_ticker = tickers[0]
            
        result_df, trade_log, metrics, ml_metrics = individual_results[selected_proj_ticker]
        
        # Calculate projection metrics
        hist_df = result_df[result_df["Forecast_Flag"] == False]
        last_hist_close = hist_df["Close"].iloc[-1] if not hist_df.empty else result_df["Close"].iloc[0]
        
        future_df = result_df[result_df["Forecast_Flag"] == True]
        last_future_close = future_df["Close"].iloc[-1] if not future_df.empty else last_hist_close
        
        expected_pct = (last_future_close - last_hist_close) / last_hist_close * 100
        expected_diff = last_future_close - last_hist_close
        
        if expected_pct >= 1.5:
            trend_lbl = "Bullish 📈"
            trend_class = "metric-val-pos"
        elif expected_pct <= -1.5:
            trend_lbl = "Bearish 📉"
            trend_class = "metric-val-neg"
        else:
            trend_lbl = "Neutral ↔️"
            trend_class = "metric-val-neu"
            
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="metric-card"><div class="{trend_class}">{trend_lbl}</div><div class="metric-lbl">Forecasted Trend</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card"><div class="{"metric-val-pos" if expected_diff >= 0 else "metric-val-neg"}">{currency}{last_future_close:,.2f}</div><div class="metric-lbl">Target Price ({forecast_days}d)</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="metric-card"><div class="{"metric-val-pos" if expected_pct >= 0 else "metric-val-neg"}">{expected_pct:+.2f}%</div><div class="metric-lbl">Projected Return</div></div>', unsafe_allow_html=True)
        with c4:
            num_future_signals = len(future_df[future_df["Signal"] != 0])
            st.markdown(f'<div class="metric-card"><div class="metric-val-neu">{num_future_signals}</div><div class="metric-lbl">Projected Triggers</div></div>', unsafe_allow_html=True)
            
        # Draw dynamic forecast graph
        fig_proj = go.Figure()
        
        # Historical price
        fig_proj.add_trace(go.Scatter(
            x=hist_df.index, y=hist_df["Close"],
            mode="lines", name="Historical Price", line=dict(color="#00f0ff", width=2)
        ))
        
        # Forecasted price
        future_plot_df = future_df.copy()
        if not hist_df.empty:
            future_plot_df = pd.concat([hist_df.iloc[-1:], future_plot_df])
            
        # Confidence Band Upper
        fig_proj.add_trace(go.Scatter(
            x=future_plot_df.index, y=future_plot_df["Close_Upper"],
            line=dict(width=0), mode="lines", showlegend=False, name="Upper Bound"
        ))
        # Confidence Band Lower
        fig_proj.add_trace(go.Scatter(
            x=future_plot_df.index, y=future_plot_df["Close_Lower"],
            line=dict(width=0), mode="lines", fill="tonexty",
            fillcolor="rgba(255, 0, 255, 0.08)", showlegend=True, name="95% Confidence Band"
        ))
        
        fig_proj.add_trace(go.Scatter(
            x=future_plot_df.index, y=future_plot_df["Close"],
            mode="lines", name=f"Forecasted Price", line=dict(color="#ff00ff", width=2.5, dash="dash")
        ))
        
        # Draw future signals
        future_buys = future_df[future_df["Signal"] == 1]
        future_sells = future_df[future_df["Signal"] == -1]
        
        fig_proj.add_trace(go.Scatter(
            x=future_buys.index, y=future_buys["Close"],
            mode="markers", name="🔮 Projected Buy",
            marker=dict(symbol="star", size=15, color="#00ff88", line=dict(color="#ffffff", width=1.5))
        ))
        fig_proj.add_trace(go.Scatter(
            x=future_sells.index, y=future_sells["Close"],
            mode="markers", name="🔮 Projected Sell",
            marker=dict(symbol="star", size=15, color="#ff3366", line=dict(color="#ffffff", width=1.5))
        ))
        
        fig_proj.update_layout(
            title=f"Detailed {selected_proj_ticker} {forecast_days}-Day Forecast & Confidence Intervals",
            xaxis_title="Date", yaxis_title=f"Price ({'INR' if currency == '₹' else 'USD'})",
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=450
        )
        st.plotly_chart(fig_proj, width="stretch")
        
        # Projected Trade Logs
        st.subheader("📋 Projected Future Trade Log")
        future_signals = future_df[future_df["Signal"] != 0].copy()
        if not future_signals.empty:
            future_sig_df = pd.DataFrame(index=future_signals.index)
            future_sig_df["Signal Date"] = future_sig_df.index.strftime("%Y-%m-%d")
            future_sig_df["Trigger Type"] = np.where(future_signals["Signal"] == 1, "🔮 BUY", "🔮 SELL")
            future_sig_df[f"Projected Price ({currency})"] = future_signals["Close"].map("{:,.2f}".format)
            future_sig_df[f"Upper Boundary ({currency})"] = future_signals["Close_Upper"].map("{:,.2f}".format)
            future_sig_df[f"Lower Boundary ({currency})"] = future_signals["Close_Lower"].map("{:,.2f}".format)
            
            if strategy_key == "ml":
                future_sig_df["Predictive Confidence"] = future_signals["Predicted_Prob"].map(lambda val: f"{val*100:.1f}%" if pd.notna(val) else "N/A")
                
            st.dataframe(future_sig_df, width="stretch")
        else:
            st.info(f"No buy/sell crossover triggers are projected in the next {forecast_days} business days based on the '{strategy_type}' model configuration.")
