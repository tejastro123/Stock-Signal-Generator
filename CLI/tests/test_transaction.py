import pytest
from transaction import (
    PercentageFeeModel,
    FlatFeeModel,
    TieredFeeModel,
    FixedSlippageModel,
    VolatilityBasedSlippageModel,
    get_fee_model,
    get_slippage_model,
)


class TestPercentageFeeModel:
    def test_basic_calculation(self):
        model = PercentageFeeModel(rate=0.001)
        assert model.calculate_fee(10000.0) == pytest.approx(10.0)

    def test_zero_rate(self):
        model = PercentageFeeModel(rate=0.0)
        assert model.calculate_fee(10000.0) == 0.0

    def test_zero_value(self):
        model = PercentageFeeModel(rate=0.001)
        assert model.calculate_fee(0.0) == 0.0

    def test_custom_rate(self):
        model = PercentageFeeModel(rate=0.05)
        assert model.calculate_fee(200.0) == pytest.approx(10.0)


class TestFlatFeeModel:
    def test_flat_fee(self):
        model = FlatFeeModel(flat_fee=5.0)
        assert model.calculate_fee(100.0) == 5.0
        assert model.calculate_fee(100000.0) == 5.0

    def test_zero_fee(self):
        model = FlatFeeModel(flat_fee=0.0)
        assert model.calculate_fee(500.0) == 0.0


class TestTieredFeeModel:
    def test_small_trade(self):
        model = TieredFeeModel()
        # < $1000: 0.2% = $1.0 minimum
        assert model.calculate_fee(500.0) == 1.0
        # $999 * 0.002 = $1.998
        assert model.calculate_fee(999.0) == pytest.approx(1.998)

    def test_medium_trade(self):
        model = TieredFeeModel()
        # $1k-$10k: 0.1%
        assert model.calculate_fee(5000.0) == pytest.approx(5.0)

    def test_large_trade(self):
        model = TieredFeeModel()
        # >= $10k: 0.05%
        assert model.calculate_fee(50000.0) == pytest.approx(25.0)

    def test_minimum_fee_enforced(self):
        model = TieredFeeModel()
        # $100 * 0.002 = $0.20 < $1.00 minimum
        assert model.calculate_fee(100.0) == 1.0

    def test_boundary_values(self):
        model = TieredFeeModel()
        assert model.calculate_fee(1000.0) == pytest.approx(1.0)
        assert model.calculate_fee(10000.0) == pytest.approx(5.0)


class TestFixedSlippageModel:
    def test_default_slippage(self):
        model = FixedSlippageModel()
        assert model.calculate_slippage(100.0) == pytest.approx(0.0005)

    def test_custom_coef(self):
        model = FixedSlippageModel(coef=0.01)
        assert model.calculate_slippage(100.0) == pytest.approx(0.01)

    def test_ignores_volatility(self):
        model = FixedSlippageModel(coef=0.001)
        assert model.calculate_slippage(100.0, daily_volatility=0.5) == pytest.approx(0.001)


class TestVolatilityBasedSlippageModel:
    def test_with_volatility(self):
        model = VolatilityBasedSlippageModel(coef=0.1)
        assert model.calculate_slippage(100.0, daily_volatility=0.02) == pytest.approx(0.002)

    def test_zero_volatility_uses_default(self):
        model = VolatilityBasedSlippageModel(coef=0.1)
        assert model.calculate_slippage(100.0, daily_volatility=0.0) == pytest.approx(0.001)

    def test_high_volatility(self):
        model = VolatilityBasedSlippageModel(coef=0.5)
        assert model.calculate_slippage(100.0, daily_volatility=0.05) == pytest.approx(0.025)


class TestGetFeeModel:
    def test_percentage(self):
        model = get_fee_model("percentage", 0.002)
        assert isinstance(model, PercentageFeeModel)
        assert model.rate == 0.002

    def test_flat(self):
        model = get_fee_model("flat", 10.0)
        assert isinstance(model, FlatFeeModel)
        assert model.flat_fee == 10.0

    def test_tiered(self):
        model = get_fee_model("tiered", 0.0)
        assert isinstance(model, TieredFeeModel)

    def test_unknown_type(self):
        with pytest.raises(ValueError, match="Unknown fee type"):
            get_fee_model("invalid", 0.0)

    def test_case_insensitive(self):
        model = get_fee_model("FLAT", 3.0)
        assert isinstance(model, FlatFeeModel)


class TestGetSlippageModel:
    def test_fixed(self):
        model = get_slippage_model("fixed", 0.001)
        assert isinstance(model, FixedSlippageModel)

    def test_volatility_based(self):
        model = get_slippage_model("volatility_based", 0.2)
        assert isinstance(model, VolatilityBasedSlippageModel)

    def test_unknown_type(self):
        with pytest.raises(ValueError, match="Unknown slippage type"):
            get_slippage_model("invalid", 0.0)

    def test_case_insensitive(self):
        model = get_slippage_model("FIXED", 0.005)
        assert isinstance(model, FixedSlippageModel)
        assert model.coef == 0.005
