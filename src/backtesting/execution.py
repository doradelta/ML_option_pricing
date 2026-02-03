"""
Execution Simulation

Realistic order execution with slippage and commission models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
from abc import ABC, abstractmethod


@dataclass
class OrderResult:
    """Result of an order execution."""
    success: bool
    fill_price: float
    slippage: float
    commission: float
    timestamp: datetime
    message: str = ""
    
    @property
    def total_cost(self) -> float:
        """Total execution cost including slippage and commission."""
        return self.slippage + self.commission


class SlippageModel(ABC):
    """
    Abstract base class for slippage models.
    """
    
    @abstractmethod
    def calculate_slippage(
        self,
        price: float,
        quantity: int,
        side: str,  # 'buy' or 'sell'
        bid: float,
        ask: float,
        **kwargs
    ) -> float:
        """
        Calculate slippage for an order.
        
        Args:
            price: Requested price
            quantity: Order quantity
            side: Order side ('buy' or 'sell')
            bid: Current bid price
            ask: Current ask price
            **kwargs: Additional parameters
        
        Returns:
            Slippage amount (positive = cost)
        """
        pass


class FixedSlippageModel(SlippageModel):
    """
    Fixed slippage per contract.
    """
    
    def __init__(self, slippage_per_contract: float = 0.05):
        """
        Initialize FixedSlippageModel.
        
        Args:
            slippage_per_contract: Fixed slippage per contract
        """
        self.slippage_per_contract = slippage_per_contract
    
    def calculate_slippage(
        self,
        price: float,
        quantity: int,
        side: str,
        bid: float,
        ask: float,
        **kwargs
    ) -> float:
        """Calculate fixed slippage."""
        return self.slippage_per_contract * quantity * 100


class SpreadSlippageModel(SlippageModel):
    """
    Slippage based on bid-ask spread.
    """
    
    def __init__(
        self,
        spread_fraction: float = 0.5,
        min_slippage: float = 0.01,
        max_slippage: float = 0.50
    ):
        """
        Initialize SpreadSlippageModel.
        
        Args:
            spread_fraction: Fraction of spread to pay (0.5 = mid)
            min_slippage: Minimum slippage per contract
            max_slippage: Maximum slippage per contract
        """
        self.spread_fraction = spread_fraction
        self.min_slippage = min_slippage
        self.max_slippage = max_slippage
    
    def calculate_slippage(
        self,
        price: float,
        quantity: int,
        side: str,
        bid: float,
        ask: float,
        **kwargs
    ) -> float:
        """Calculate slippage based on spread."""
        spread = ask - bid
        mid = (bid + ask) / 2
        
        if side == 'buy':
            # Pay fraction of spread above mid
            fill_price = mid + spread * self.spread_fraction
            slippage_per_contract = max(0, fill_price - mid)
        else:
            # Receive fraction of spread below mid
            fill_price = mid - spread * self.spread_fraction
            slippage_per_contract = max(0, mid - fill_price)
        
        # Apply bounds
        slippage_per_contract = np.clip(
            slippage_per_contract,
            self.min_slippage,
            self.max_slippage
        )
        
        return slippage_per_contract * quantity * 100


class VolumeSlippageModel(SlippageModel):
    """
    Slippage model that accounts for volume impact.
    """
    
    def __init__(
        self,
        base_slippage: float = 0.02,
        volume_impact: float = 0.001,
        volatility_factor: float = 0.5
    ):
        """
        Initialize VolumeSlippageModel.
        
        Args:
            base_slippage: Base slippage per contract
            volume_impact: Impact per unit of volume used
            volatility_factor: Additional slippage per unit of IV
        """
        self.base_slippage = base_slippage
        self.volume_impact = volume_impact
        self.volatility_factor = volatility_factor
    
    def calculate_slippage(
        self,
        price: float,
        quantity: int,
        side: str,
        bid: float,
        ask: float,
        **kwargs
    ) -> float:
        """Calculate slippage with volume impact."""
        volume = kwargs.get('volume', 100)
        open_interest = kwargs.get('open_interest', 1000)
        iv = kwargs.get('iv', 0.20)
        
        # Base slippage
        slippage = self.base_slippage
        
        # Volume impact (higher if order is large relative to volume)
        if volume > 0:
            volume_fraction = quantity / volume
            slippage += self.volume_impact * volume_fraction
        
        # Volatility impact
        slippage += self.volatility_factor * (iv - 0.20)
        
        # Spread impact
        spread = ask - bid
        slippage += spread * 0.3
        
        return max(slippage, 0.01) * quantity * 100


class CommissionModel(ABC):
    """
    Abstract base class for commission models.
    """
    
    @abstractmethod
    def calculate_commission(
        self,
        quantity: int,
        price: float,
        **kwargs
    ) -> float:
        """
        Calculate commission for an order.
        
        Args:
            quantity: Number of contracts
            price: Contract price
            **kwargs: Additional parameters
        
        Returns:
            Commission amount
        """
        pass


class PerContractCommission(CommissionModel):
    """
    Fixed commission per contract.
    """
    
    def __init__(
        self,
        commission_per_contract: float = 0.65,
        minimum_commission: float = 1.00,
        regulatory_fee: float = 0.02
    ):
        """
        Initialize PerContractCommission.
        
        Args:
            commission_per_contract: Commission per contract
            minimum_commission: Minimum commission per order
            regulatory_fee: Per-contract regulatory fee
        """
        self.commission_per_contract = commission_per_contract
        self.minimum_commission = minimum_commission
        self.regulatory_fee = regulatory_fee
    
    def calculate_commission(
        self,
        quantity: int,
        price: float,
        **kwargs
    ) -> float:
        """Calculate per-contract commission."""
        base_commission = self.commission_per_contract * quantity
        fees = self.regulatory_fee * quantity
        total = max(base_commission + fees, self.minimum_commission)
        return total


class TieredCommission(CommissionModel):
    """
    Tiered commission based on volume.
    """
    
    def __init__(
        self,
        tiers: List[Tuple[int, float]] = None
    ):
        """
        Initialize TieredCommission.
        
        Args:
            tiers: List of (volume_threshold, rate) tuples
        """
        if tiers is None:
            self.tiers = [
                (0, 0.65),
                (100, 0.50),
                (500, 0.35),
                (1000, 0.25)
            ]
        else:
            self.tiers = sorted(tiers, key=lambda x: x[0])
    
    def calculate_commission(
        self,
        quantity: int,
        price: float,
        monthly_volume: int = 0,
        **kwargs
    ) -> float:
        """Calculate tiered commission."""
        # Find applicable tier
        rate = self.tiers[0][1]
        for threshold, tier_rate in self.tiers:
            if monthly_volume >= threshold:
                rate = tier_rate
        
        return rate * quantity


class ZeroCommission(CommissionModel):
    """
    Zero commission model (for fee-free brokers).
    """
    
    def __init__(self, regulatory_fee: float = 0.02):
        """
        Initialize ZeroCommission.
        
        Args:
            regulatory_fee: Per-contract regulatory fee (always applies)
        """
        self.regulatory_fee = regulatory_fee
    
    def calculate_commission(
        self,
        quantity: int,
        price: float,
        **kwargs
    ) -> float:
        """Calculate zero commission with regulatory fees."""
        return self.regulatory_fee * quantity


class ExecutionSimulator:
    """
    Simulates realistic order execution.
    """
    
    def __init__(
        self,
        slippage_model: SlippageModel = None,
        commission_model: CommissionModel = None,
        fill_probability: float = 0.95,
        partial_fill_enabled: bool = True
    ):
        """
        Initialize ExecutionSimulator.
        
        Args:
            slippage_model: Model for calculating slippage
            commission_model: Model for calculating commissions
            fill_probability: Probability of order being filled
            partial_fill_enabled: Whether partial fills are allowed
        """
        self.slippage_model = slippage_model or SpreadSlippageModel()
        self.commission_model = commission_model or PerContractCommission()
        self.fill_probability = fill_probability
        self.partial_fill_enabled = partial_fill_enabled
        
        self.execution_history: List[Dict[str, Any]] = []
    
    def execute_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        bid: float,
        ask: float,
        timestamp: datetime,
        order_type: str = 'market',
        limit_price: float = None,
        **kwargs
    ) -> OrderResult:
        """
        Execute an order.
        
        Args:
            symbol: Option symbol
            side: 'buy' or 'sell'
            quantity: Number of contracts
            price: Mid price
            bid: Bid price
            ask: Ask price
            timestamp: Execution timestamp
            order_type: 'market' or 'limit'
            limit_price: Limit price (for limit orders)
            **kwargs: Additional parameters
        
        Returns:
            OrderResult object
        """
        # Check if order fills
        if np.random.random() > self.fill_probability:
            return OrderResult(
                success=False,
                fill_price=0,
                slippage=0,
                commission=0,
                timestamp=timestamp,
                message="Order not filled"
            )
        
        # Calculate slippage
        slippage = self.slippage_model.calculate_slippage(
            price, quantity, side, bid, ask, **kwargs
        )
        
        # Calculate fill price
        if side == 'buy':
            fill_price = price + slippage / (quantity * 100)
            # Check limit
            if order_type == 'limit' and limit_price:
                if fill_price > limit_price:
                    return OrderResult(
                        success=False,
                        fill_price=0,
                        slippage=0,
                        commission=0,
                        timestamp=timestamp,
                        message="Limit price exceeded"
                    )
        else:
            fill_price = price - slippage / (quantity * 100)
            # Check limit
            if order_type == 'limit' and limit_price:
                if fill_price < limit_price:
                    return OrderResult(
                        success=False,
                        fill_price=0,
                        slippage=0,
                        commission=0,
                        timestamp=timestamp,
                        message="Limit price not reached"
                    )
        
        # Calculate commission
        commission = self.commission_model.calculate_commission(
            quantity, fill_price, **kwargs
        )
        
        # Record execution
        result = OrderResult(
            success=True,
            fill_price=fill_price,
            slippage=slippage,
            commission=commission,
            timestamp=timestamp,
            message="Order filled"
        )
        
        self.execution_history.append({
            'timestamp': timestamp,
            'symbol': symbol,
            'side': side,
            'quantity': quantity,
            'requested_price': price,
            'fill_price': fill_price,
            'slippage': slippage,
            'commission': commission,
            'order_type': order_type
        })
        
        return result
    
    def execute_spread(
        self,
        legs: List[Dict[str, Any]],
        timestamp: datetime,
        **kwargs
    ) -> List[OrderResult]:
        """
        Execute a multi-leg spread order.
        
        Args:
            legs: List of leg dictionaries with order details
            timestamp: Execution timestamp
            **kwargs: Additional parameters
        
        Returns:
            List of OrderResult objects
        """
        results = []
        
        for leg in legs:
            result = self.execute_order(
                symbol=leg['symbol'],
                side=leg['side'],
                quantity=leg['quantity'],
                price=leg['price'],
                bid=leg.get('bid', leg['price'] * 0.99),
                ask=leg.get('ask', leg['price'] * 1.01),
                timestamp=timestamp,
                order_type=leg.get('order_type', 'market'),
                limit_price=leg.get('limit_price'),
                **kwargs
            )
            results.append(result)
        
        return results
    
    def get_execution_summary(self) -> Dict[str, Any]:
        """Get summary of execution statistics."""
        if not self.execution_history:
            return {}
        
        df = pd.DataFrame(self.execution_history)
        
        return {
            'total_orders': len(df),
            'total_slippage': df['slippage'].sum(),
            'total_commission': df['commission'].sum(),
            'avg_slippage': df['slippage'].mean(),
            'avg_commission': df['commission'].mean(),
            'total_execution_cost': df['slippage'].sum() + df['commission'].sum()
        }
    
    def get_execution_history(self) -> pd.DataFrame:
        """Get execution history as DataFrame."""
        return pd.DataFrame(self.execution_history)
