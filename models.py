from __future__ import annotations

import pandas as pd
import numpy as np
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from features import compute_indicators, generate_lag_features

logger = logging.getLogger(__name__)

def prepare_features_and_targets(
    df: pd.DataFrame,
    predict_horizon: int = 5,
    threshold: float = 0.01
) -> tuple[pd.DataFrame, list[str], str]:
    """
    Prepares a clean dataframe with engineered features and a binary target variable.
    Target: 1 if future price in 'predict_horizon' days increases by 'threshold'%, else 0.
    """
    # 1. First ensure basic technical and lag features are present
    df = compute_indicators(df)
    df = generate_lag_features(df)
    
    # 2. Add relative/normalized features to avoid unit bias
    df["EMA_ratio"] = df["EMA_short"] / df["EMA_long"]
    df["SMA_ratio"] = df["SMA_short"] / df["SMA_long"]
    
    # Bollinger Bands position normalized between 0 (Lower Band) and 1 (Upper Band)
    bb_range = df["BB_Upper"] - df["BB_Lower"]
    df["BB_Position"] = np.where(
        bb_range > 0, 
        (df["Close"] - df["BB_Lower"]) / bb_range, 
        0.5
    )
    
    # Normalized MACD (as a % of Close price)
    df["MACD_pct"] = df["MACD"] / df["Close"]
    df["MACD_Hist_pct"] = df["MACD_Hist"] / df["Close"]
    
    # Volatility normalized by ATR
    df["ATR_pct"] = df["ATR"] / df["Close"]
    
    # Feature columns list
    feature_cols = [
        "RSI", "BB_Position", "MACD_pct", "MACD_Hist_pct", 
        "EMA_ratio", "SMA_ratio", "ATR_pct",
        "Return_Lag_1", "Return_Lag_2", "Return_Lag_3", "Return_Lag_5",
        "Vol_10d", "Vol_20d"
    ]
    
    if "Volume_Ratio" in df.columns:
        feature_cols.append("Volume_Ratio")
        
    # 3. Create target
    # Forward return over N days
    future_return = df["Close"].shift(-predict_horizon) / df["Close"] - 1.0
    target_col = f"Target_{predict_horizon}d"
    df[target_col] = (future_return > threshold).astype(int)
    
    # Drop rows with NaNs in features or target (due to shift)
    df_clean = df.dropna(subset=feature_cols + [target_col])
    
    return df_clean, feature_cols, target_col


def train_ml_model(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    test_size: float = 0.2
) -> tuple[RandomForestClassifier, dict[str, any], pd.DataFrame]:
    """
    Trains a Random Forest classifier using a sequential Time-Series split.
    Returns the trained model, evaluation metrics, and a dataframe of test set predictions.
    """
    X = df[features]
    y = df[target]
    
    # Sequential Split (No random shuffling to prevent data leakage in time series)
    split_idx = int(len(df) * (1 - test_size))
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    logger.info("Training ML Model: Train samples=%d, Test samples=%d", len(X_train), len(X_test))
    
    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        random_state=42,
        min_samples_leaf=5
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
    
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    }
    
    # Save test results
    test_results = df.iloc[split_idx:].copy()
    test_results["Predicted_Class"] = y_pred
    test_results["Predicted_Prob"] = y_prob
    
    # Generate Trading Signals from predictions
    # Buy (1) when Prediction goes from 0 to 1
    # Sell (-1) when Prediction goes from 1 to 0
    test_results["ML_Position"] = test_results["Predicted_Class"]
    # Signals are position changes
    test_results["Signal"] = test_results["ML_Position"].diff().fillna(0.0)
    # Ensure correct Buy (1) vs Sell (-1) values
    # If ML_Position goes 0 -> 1: Signal is 1
    # If ML_Position goes 1 -> 0: Signal is -1
    
    # Calculate feature importances
    importances = model.feature_importances_
    metrics["feature_importances"] = dict(zip(features, [float(x) for x in importances]))
    
    return model, metrics, test_results


def generate_future_forecast(
    df: pd.DataFrame,
    forecast_horizon: int = 30
) -> pd.DataFrame:
    """
    Fits an auto-regressive Ridge regression model to extrapolate the price trend,
    recursively forecasts close prices for the next 'forecast_horizon' business days,
    and calculates statistical 95% confidence bands based on historical volatility.
    Returns the combined dataframe containing both history and future forecast.
    """
    from sklearn.linear_model import Ridge
    
    df = df.copy()
    df["Forecast_Flag"] = False
    df["Close_Upper"] = df["Close"]
    df["Close_Lower"] = df["Close"]
    
    # Calculate historical daily standard deviation of percentage returns for volatility
    daily_vol = df["Close"].pct_change().std()
    if pd.isna(daily_vol) or daily_vol == 0:
        daily_vol = 0.015 # Fallback to 1.5% daily volatility
        
    last_close = df["Close"].iloc[-1]
    
    # 1. Prepare training data for auto-regressive model
    df_reg = pd.DataFrame(index=df.index)
    df_reg["Close"] = df["Close"]
    df_reg["Time_Index"] = np.arange(len(df))
    
    # Lags
    df_reg["Lag_1"] = df_reg["Close"].shift(1)
    df_reg["Lag_2"] = df_reg["Close"].shift(2)
    df_reg["Lag_3"] = df_reg["Close"].shift(3)
    df_reg["Lag_5"] = df_reg["Close"].shift(5)
    
    # Moving Averages
    df_reg["MA_10"] = df_reg["Close"].rolling(10).mean()
    df_reg["MA_20"] = df_reg["Close"].rolling(20).mean()
    
    # Seasonality
    df_reg["DayOfWeek"] = df_reg.index.dayofweek
    df_reg["Month"] = df_reg.index.month
    
    features = ["Time_Index", "Lag_1", "Lag_2", "Lag_3", "Lag_5", "MA_10", "MA_20", "DayOfWeek", "Month"]
    df_clean = df_reg.dropna()
    
    X = df_clean[features]
    y = df_clean["Close"]
    
    # Fit the regressor
    reg = Ridge(alpha=1.0)
    reg.fit(X, y)
    
    # 2. Recursive forecasting loop
    last_date = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=forecast_horizon)
    
    # Maintain a sliding window of close prices to calculate features dynamically
    current_prices = df["Close"].tolist()
    time_index = len(df)
    
    forecasted_prices = []
    upper_bounds = []
    lower_bounds = []
    
    for t_step, date in enumerate(future_dates, start=1):
        # Calculate features on the fly
        lag1 = current_prices[-1]
        lag2 = current_prices[-2]
        lag3 = current_prices[-3]
        lag5 = current_prices[-5]
        
        ma10 = np.mean(current_prices[-10:])
        ma20 = np.mean(current_prices[-20:])
        
        day_of_week = date.dayofweek
        month = date.month
        
        pred_input = pd.DataFrame([{
            "Time_Index": time_index,
            "Lag_1": lag1,
            "Lag_2": lag2,
            "Lag_3": lag3,
            "Lag_5": lag5,
            "MA_10": ma10,
            "MA_20": ma20,
            "DayOfWeek": day_of_week,
            "Month": month
        }])
        
        pred_val = float(reg.predict(pred_input[features])[0])
        pred_val = max(pred_val, 0.01)
        
        # Calculate standard error growing with sqrt(t)
        std_err = last_close * daily_vol * np.sqrt(t_step)
        
        forecasted_prices.append(pred_val)
        upper_bounds.append(pred_val + 1.96 * std_err)
        lower_bounds.append(max(pred_val - 1.96 * std_err, 0.01))
        
        current_prices.append(pred_val)
        time_index += 1
        
    # 3. Construct future dataframe
    future_df = pd.DataFrame(index=future_dates)
    future_df["Close"] = forecasted_prices
    future_df["Close_Upper"] = upper_bounds
    future_df["Close_Lower"] = lower_bounds
    
    # Approximate OHLC based on close price to preserve columns
    future_df["Open"] = future_df["Close"]
    future_df["High"] = future_df["Close_Upper"] # High set to upper projection bound
    future_df["Low"] = future_df["Close_Lower"]   # Low set to lower projection bound
    
    if "Volume" in df.columns:
        future_df["Volume"] = df["Volume"].mean()
    future_df["Forecast_Flag"] = True
    
    # Combine history and future
    combined_df = pd.concat([df, future_df])
    return combined_df

