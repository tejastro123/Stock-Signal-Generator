"""Transaction cost and slippage models for realistic backtesting."""

from __future__ import annotations

from abc import ABC, abstractmethod


class FeeModel(ABC):
    """Abstract base class representing a transaction fee model."""

    @abstractmethod
    def calculate_fee(self, trade_value: float) -> float:
        """Calculates transaction fee for a given trade value.

        Args:
            trade_value: Cash value of the trade.

        Returns:
            Fee amount in base currency.
        """
        pass


class PercentageFeeModel(FeeModel):
    """Transaction fee based on a fixed percentage of trade size."""

    def __init__(self, rate: float = 0.001) -> None:
        """Initializes the PercentageFeeModel.

        Args:
            rate: Percentage rate (e.g. 0.001 = 0.1%).
        """
        self.rate = rate

    def calculate_fee(self, trade_value: float) -> float:
        """Calculates fee as trade value * rate."""
        return trade_value * self.rate


class FlatFeeModel(FeeModel):
    """Flat transaction fee per executed trade."""

    def __init__(self, flat_fee: float = 5.0) -> None:
        """Initializes the FlatFeeModel.

        Args:
            flat_fee: Flat currency amount per trade.
        """
        self.flat_fee = flat_fee

    def calculate_fee(self, trade_value: float) -> float:
        """Calculates fee as the flat fee amount."""
        return self.flat_fee


class TieredFeeModel(FeeModel):
    """Tiered transaction fee model based on trade size.

    - Value < $1,000: 0.2%
    - Value >= $1,000 and < $10,000: 0.1%
    - Value >= $10,000: 0.05%
    - Minimum fee: $1.00
    """

    def calculate_fee(self, trade_value: float) -> float:
        """Calculates fee according to trade value tiers."""
        if trade_value < 1000.0:
            rate = 0.002
        elif trade_value < 10000.0:
            rate = 0.001
        else:
            rate = 0.0005
        return max(1.0, trade_value * rate)


class SlippageModel(ABC):
    """Abstract base class representing a slippage model."""

    @abstractmethod
    def calculate_slippage(self, price: float, daily_volatility: float = 0.0) -> float:
        """Calculates price slippage percentage.

        Args:
            price: Asset close price.
            daily_volatility: Rolling daily return volatility of the asset.

        Returns:
            Slippage rate as a fraction of price (e.g. 0.0005 = 0.05%).
        """
        pass


class FixedSlippageModel(SlippageModel):
    """Slippage modeling using a fixed percentage impact."""

    def __init__(self, coef: float = 0.0005) -> None:
        """Initializes the FixedSlippageModel.

        Args:
            coef: Fixed slippage coefficient (e.g., 0.0005 = 0.05%).
        """
        self.coef = coef

    def calculate_slippage(self, price: float, daily_volatility: float = 0.0) -> float:
        """Calculates slippage rate."""
        return self.coef


class VolatilityBasedSlippageModel(SlippageModel):
    """Slippage modeling using daily volatility-based scaling.

    Slippage increases during periods of high market volatility.
    """

    def __init__(self, coef: float = 0.1) -> None:
        """Initializes the VolatilityBasedSlippageModel.

        Args:
            coef: Multiplier coefficient for daily volatility.
        """
        self.coef = coef

    def calculate_slippage(self, price: float, daily_volatility: float = 0.0) -> float:
        """Calculates slippage scaled by asset volatility."""
        vol = daily_volatility if daily_volatility > 0 else 0.01
        return self.coef * vol


def get_fee_model(fee_type: str, fee_value: float) -> FeeModel:
    """Helper factory for FeeModel.

    Args:
        fee_type: Type of transaction fees ("percentage", "flat", "tiered").
        fee_value: Coefficient or flat rate for fees.

    Returns:
        Concrete FeeModel subclass instance.
    """
    ftype = fee_type.lower().strip()
    if ftype == "percentage":
        return PercentageFeeModel(fee_value)
    elif ftype == "flat":
        return FlatFeeModel(fee_value)
    elif ftype == "tiered":
        return TieredFeeModel()
    else:
        raise ValueError(f"Unknown fee type: {fee_type}")


def get_slippage_model(slippage_type: str, slippage_coef: float) -> SlippageModel:
    """Helper factory for SlippageModel.

    Args:
        slippage_type: Type of slippage model ("fixed", "volatility_based").
        slippage_coef: Coefficient value for calculations.

    Returns:
        Concrete SlippageModel subclass instance.
    """
    stype = slippage_type.lower().strip()
    if stype == "fixed":
        return FixedSlippageModel(slippage_coef)
    elif stype == "volatility_based":
        return VolatilityBasedSlippageModel(slippage_coef)
    else:
        raise ValueError(f"Unknown slippage type: {slippage_type}")
