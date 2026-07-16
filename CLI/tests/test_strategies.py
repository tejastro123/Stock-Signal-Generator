import pandas as pd
import pytest
from config import StrategyConfig
from strategies import (
    get_strategy,
    SMACrossoverStrategy,
    EMACrossoverStrategy,
    RSIStrategy,
    MACDStrategy,
    BollingerBandsStrategy,
    IchimokuCloudStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    CompositeStrategy,
)

def test_sma_crossover_strategy():
    strategy = SMACrossoverStrategy(short_window=5, long_window=10)
    
    # Test golden cross (short MA crosses above long MA)
    df = pd.DataFrame({
        "SMA_short": [10.0, 10.0, 12.0, 15.0],
        "SMA_long":  [11.0, 11.0, 11.5, 11.0]
    })
    res = strategy.generate_signals(df)
    assert res["Signal"].iloc[0] == 0
    assert res["Signal"].iloc[1] == 0
    # Crosses above on index 2 (12.0 > 11.5)
    assert res["Signal"].iloc[2] == 1
    # Remains above on index 3 (no crossover today) -> 0
    assert res["Signal"].iloc[3] == 0

    # Test death cross (short MA crosses below long MA)
    df2 = pd.DataFrame({
        "SMA_short": [15.0, 15.0, 10.0, 9.0],
        "SMA_long":  [11.0, 11.0, 11.5, 12.0]
    })
    res2 = strategy.generate_signals(df2)
    # Crosses below on index 2 (10.0 < 11.5)
    assert res2["Signal"].iloc[2] == -1


def test_rsi_strategy():
    strategy = RSIStrategy(rsi_lower=30.0, rsi_upper=70.0)
    
    # Buy when RSI crosses below rsi_lower
    df = pd.DataFrame({
        "RSI": [35.0, 31.0, 28.0, 25.0]
    })
    res = strategy.generate_signals(df)
    # Crosses below 30 at index 2 (28.0 < 30.0)
    assert res["Signal"].iloc[2] == 1
    assert res["Signal"].iloc[3] == 0

    # Sell when RSI crosses above rsi_upper
    df2 = pd.DataFrame({
        "RSI": [65.0, 69.0, 72.0, 75.0]
    })
    res2 = strategy.generate_signals(df2)
    # Crosses above 70 at index 2 (72.0 > 70.0)
    assert res2["Signal"].iloc[2] == -1


def test_macd_strategy():
    strategy = MACDStrategy()
    df = pd.DataFrame({
        "MACD":        [1.0, 1.0, 1.2, 1.1],
        "MACD_Signal": [1.1, 1.1, 1.15, 1.12]
    })
    # MACD crosses above MACD_Signal at index 2 (1.2 > 1.15)
    res = strategy.generate_signals(df)
    assert res["Signal"].iloc[2] == 1

    # MACD crosses below MACD_Signal at index 3 (1.1 < 1.12)
    assert res["Signal"].iloc[3] == -1


def test_bollinger_bands_strategy():
    strategy = BollingerBandsStrategy()
    df = pd.DataFrame({
        "Close":    [10.0, 9.5, 8.8, 10.2, 11.5, 12.5],
        "BB_Lower": [9.0,  9.0, 9.0, 9.0,  9.0,  9.0],
        "BB_Upper": [12.0, 12.0, 12.0, 12.0, 12.0, 12.0]
    })
    res = strategy.generate_signals(df)
    # Cross below lower band at index 2 (8.8 < 9.0)
    assert res["Signal"].iloc[2] == 1
    # Cross above upper band at index 5 (12.5 > 12.0)
    assert res["Signal"].iloc[5] == -1


def test_ichimoku_cloud_strategy():
    strategy = IchimokuCloudStrategy()
    df = pd.DataFrame({
        "Close":         [105.0, 106.0, 107.0, 90.0, 88.0, 85.0],
        "Tenkan_sen":    [100.0, 101.0, 103.0, 95.0, 93.0, 90.0],
        "Kijun_sen":     [101.0, 101.0, 102.0, 94.0, 94.0, 92.0],
        "Senkou_Span_A": [98.0,  98.0,  98.0,  93.0, 93.0, 93.0],
        "Senkou_Span_B": [99.0,  99.0,  99.0,  92.0, 92.0, 92.0]
    })
    res = strategy.generate_signals(df)
    
    # Index 2: Close (107) > Span A (98) & Span B (99) -> Above Cloud.
    # Tenkan (103) crosses above Kijun (102) -> Buy signal (1)
    assert res["Signal"].iloc[2] == 1

    # Index 5: Close (85) < Span A (93) & Span B (92) -> Below Cloud.
    # Tenkan (90) crosses below Kijun (92): prev Tenkan (93) >= prev Kijun (94)?
    # 93 >= 94 is False, so no cross. We need Tenkan >= Kijun at prev bar.
    # Fix: make Tenkan[4] = 95 (>= Kijun[4] = 94) so cross below happens at index 5
    df2 = pd.DataFrame({
        "Close":         [105.0, 106.0, 107.0, 90.0, 88.0, 85.0],
        "Tenkan_sen":    [100.0, 101.0, 103.0, 95.0, 95.0, 90.0],
        "Kijun_sen":     [101.0, 101.0, 102.0, 94.0, 94.0, 92.0],
        "Senkou_Span_A": [98.0,  98.0,  98.0,  93.0, 93.0, 93.0],
        "Senkou_Span_B": [99.0,  99.0,  99.0,  92.0, 92.0, 92.0]
    })
    res2 = strategy.generate_signals(df2)
    assert res2["Signal"].iloc[5] == -1


def test_mean_reversion_strategy():
    strategy = MeanReversionStrategy(threshold=2.0)
    df = pd.DataFrame({
        "MR_ZScore": [-1.8, -2.1, -1.9, 1.8, 2.2, 1.9]
    })
    res = strategy.generate_signals(df)
    # Z-score crosses below -2.0 at index 1 -> Buy (1)
    assert res["Signal"].iloc[1] == 1
    # Z-score crosses above 2.0 at index 4 -> Sell (-1)
    assert res["Signal"].iloc[4] == -1


def test_momentum_strategy():
    strategy = MomentumStrategy()
    df = pd.DataFrame({
        "Momentum_ROC": [-0.5, 0.2, 0.4, -0.1]
    })
    res = strategy.generate_signals(df)
    # ROC crosses above 0 at index 1 -> Buy (1)
    assert res["Signal"].iloc[1] == 1
    # ROC crosses below 0 at index 3 -> Sell (-1)
    assert res["Signal"].iloc[3] == -1


def test_composite_strategy():
    sma = SMACrossoverStrategy(5, 10)
    rsi = RSIStrategy(30.0, 70.0)
    
    # Test AND composition
    comp_and = CompositeStrategy([sma, rsi], "AND")
    df = pd.DataFrame({
        "SMA_short": [10.0, 12.0, 15.0],
        "SMA_long":  [11.0, 11.5, 11.0],
        "RSI":       [35.0, 28.0, 25.0]
    })
    res = comp_and.generate_signals(df)
    # SMA cross above at index 1 (12.0 > 11.5)
    # RSI cross below 30 at index 1 (28.0 < 30.0)
    # Both active -> Buy (1)
    assert res["Signal"].iloc[1] == 1

    # Test OR composition
    comp_or = CompositeStrategy([sma, rsi], "OR")
    df2 = pd.DataFrame({
        "SMA_short": [10.0, 10.5, 11.0],
        "SMA_long":  [11.0, 11.0, 11.0],
        "RSI":       [35.0, 28.0, 29.0]
    })
    res2 = comp_or.generate_signals(df2)
    # SMA crossover did not happen (10.5 < 11.0)
    # RSI crossover did happen (28.0 < 30.0)
    # Since OR is used -> Buy (1)
    assert res2["Signal"].iloc[1] == 1


def test_get_strategy_factory():
    cfg = StrategyConfig(strategy_type="sma_crossover", short_window=10, long_window=30)
    strat = get_strategy(cfg)
    assert isinstance(strat, SMACrossoverStrategy)
    assert strat.short_window == 10
    assert strat.long_window == 30

    cfg_composite = StrategyConfig(strategy_type="composite:sma_crossover,rsi")
    strat_comp = get_strategy(cfg_composite)
    assert isinstance(strat_comp, CompositeStrategy)
    assert strat_comp.operation == "AND"
    assert len(strat_comp.strategies) == 2
    assert isinstance(strat_comp.strategies[0], SMACrossoverStrategy)
    assert isinstance(strat_comp.strategies[1], RSIStrategy)

    with pytest.raises(ValueError) as excinfo:
        get_strategy(StrategyConfig(strategy_type="unknown_strat"))
    assert "Unknown strategy type" in str(excinfo.value)


def test_ema_crossover_factory():
    cfg = StrategyConfig(strategy_type="ema_crossover", short_window=8, long_window=21)
    strat = get_strategy(cfg)
    assert isinstance(strat, EMACrossoverStrategy)
    assert strat.short_window == 8
    assert strat.long_window == 21


def test_rsi_factory():
    cfg = StrategyConfig(strategy_type="rsi", rsi_lower=25.0, rsi_upper=75.0)
    strat = get_strategy(cfg)
    assert isinstance(strat, RSIStrategy)
    assert strat.rsi_lower == 25.0
    assert strat.rsi_upper == 75.0


def test_macd_factory():
    cfg = StrategyConfig(strategy_type="macd")
    assert isinstance(get_strategy(cfg), MACDStrategy)


def test_bollinger_bands_factory():
    cfg = StrategyConfig(strategy_type="bollinger_bands")
    assert isinstance(get_strategy(cfg), BollingerBandsStrategy)


def test_ichimoku_factory():
    cfg = StrategyConfig(strategy_type="ichimoku")
    assert isinstance(get_strategy(cfg), IchimokuCloudStrategy)


def test_mean_reversion_factory():
    cfg = StrategyConfig(strategy_type="mean_reversion", mr_threshold=2.5)
    strat = get_strategy(cfg)
    assert isinstance(strat, MeanReversionStrategy)
    assert strat.threshold == 2.5


def test_momentum_factory():
    cfg = StrategyConfig(strategy_type="momentum")
    assert isinstance(get_strategy(cfg), MomentumStrategy)


def test_sma_missing_column_raises():
    strategy = SMACrossoverStrategy()
    df = pd.DataFrame({"Close": [10, 11, 12]})
    with pytest.raises(KeyError, match="SMA_short"):
        strategy.generate_signals(df)


def test_rsi_missing_column_raises():
    strategy = RSIStrategy()
    df = pd.DataFrame({"Close": [10, 11, 12]})
    with pytest.raises(KeyError, match="RSI"):
        strategy.generate_signals(df)


def test_macd_missing_column_raises():
    strategy = MACDStrategy()
    df = pd.DataFrame({"Close": [10, 11, 12]})
    with pytest.raises(KeyError, match="MACD"):
        strategy.generate_signals(df)


def test_bollinger_missing_column_raises():
    strategy = BollingerBandsStrategy()
    df = pd.DataFrame({"Close": [10, 11, 12]})
    with pytest.raises(KeyError, match="Missing Bollinger"):
        strategy.generate_signals(df)


def test_ichimoku_missing_column_raises():
    strategy = IchimokuCloudStrategy()
    df = pd.DataFrame({"Close": [10, 11, 12]})
    with pytest.raises(KeyError, match="Missing Ichimoku"):
        strategy.generate_signals(df)


def test_mean_reversion_missing_column_raises():
    strategy = MeanReversionStrategy()
    df = pd.DataFrame({"Close": [10, 11, 12]})
    with pytest.raises(KeyError, match="MR_ZScore"):
        strategy.generate_signals(df)


def test_momentum_missing_column_raises():
    strategy = MomentumStrategy()
    df = pd.DataFrame({"Close": [10, 11, 12]})
    with pytest.raises(KeyError, match="Momentum_ROC"):
        strategy.generate_signals(df)


def test_composite_empty_strategies():
    comp = CompositeStrategy([], "AND")
    df = pd.DataFrame({"Close": [10, 11, 12]})
    res = comp.generate_signals(df)
    assert (res["Signal"] == 0).all()


def test_ema_crossover_signals():
    strategy = EMACrossoverStrategy(short_window=5, long_window=10)
    df = pd.DataFrame({
        "EMA_short": [10.0, 10.0, 12.0, 15.0],
        "EMA_long":  [11.0, 11.0, 11.5, 11.0]
    })
    res = strategy.generate_signals(df)
    assert res["Signal"].iloc[2] == 1  # golden cross
