"""
Position Management

Classes for managing options positions and legs.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime, date
from enum import Enum


class OptionType(Enum):
    CALL = 'call'
    PUT = 'put'


class PositionSide(Enum):
    LONG = 'long'
    SHORT = 'short'


@dataclass
class OptionLeg:
    """
    Represents a single option leg in a strategy.
    """
    symbol: str
    option_type: OptionType
    strike: float
    expiration: date
    side: PositionSide
    quantity: int
    entry_price: float
    
    # Greeks at entry
    entry_delta: float = 0.0
    entry_gamma: float = 0.0
    entry_theta: float = 0.0
    entry_vega: float = 0.0
    
    # Current values
    current_price: float = 0.0
    current_delta: float = 0.0
    current_gamma: float = 0.0
    current_theta: float = 0.0
    current_vega: float = 0.0
    
    # Additional info
    iv_at_entry: float = 0.0
    underlying_at_entry: float = 0.0
    
    @property
    def is_long(self) -> bool:
        return self.side == PositionSide.LONG
    
    @property
    def is_call(self) -> bool:
        return self.option_type == OptionType.CALL
    
    @property
    def unrealized_pnl(self) -> float:
        """Calculate unrealized P&L for this leg."""
        multiplier = 1 if self.is_long else -1
        price_diff = self.current_price - self.entry_price
        return price_diff * self.quantity * 100 * multiplier
    
    @property
    def days_to_expiry(self) -> int:
        """Days until expiration."""
        if isinstance(self.expiration, datetime):
            exp_date = self.expiration.date()
        else:
            exp_date = self.expiration
        return (exp_date - date.today()).days
    
    def update_greeks(
        self,
        delta: float,
        gamma: float,
        theta: float,
        vega: float
    ) -> None:
        """Update current Greeks."""
        multiplier = 1 if self.is_long else -1
        self.current_delta = delta * multiplier * self.quantity
        self.current_gamma = gamma * multiplier * self.quantity
        self.current_theta = theta * multiplier * self.quantity
        self.current_vega = vega * multiplier * self.quantity
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'symbol': self.symbol,
            'type': self.option_type.value,
            'strike': self.strike,
            'expiration': str(self.expiration),
            'side': self.side.value,
            'quantity': self.quantity,
            'entry_price': self.entry_price,
            'current_price': self.current_price,
            'unrealized_pnl': self.unrealized_pnl,
            'delta': self.current_delta,
            'gamma': self.current_gamma,
            'theta': self.current_theta,
            'vega': self.current_vega
        }


@dataclass
class Position:
    """
    Represents a complete options position (strategy).
    """
    position_id: str
    symbol: str
    strategy_name: str
    legs: List[OptionLeg]
    entry_time: datetime
    
    # Position metadata
    initial_margin: float = 0.0
    maintenance_margin: float = 0.0
    max_loss: float = 0.0
    max_profit: float = 0.0
    
    # Entry conditions
    underlying_at_entry: float = 0.0
    iv_at_entry: float = 0.0
    vix_at_entry: float = 0.0
    
    # Exit info
    exit_time: Optional[datetime] = None
    exit_reason: Optional[str] = None
    realized_pnl: float = 0.0
    
    # Status
    is_open: bool = True
    
    @property
    def net_delta(self) -> float:
        """Total position delta."""
        return sum(leg.current_delta for leg in self.legs)
    
    @property
    def net_gamma(self) -> float:
        """Total position gamma."""
        return sum(leg.current_gamma for leg in self.legs)
    
    @property
    def net_theta(self) -> float:
        """Total position theta."""
        return sum(leg.current_theta for leg in self.legs)
    
    @property
    def net_vega(self) -> float:
        """Total position vega."""
        return sum(leg.current_vega for leg in self.legs)
    
    @property
    def unrealized_pnl(self) -> float:
        """Total unrealized P&L."""
        return sum(leg.unrealized_pnl for leg in self.legs)
    
    @property
    def total_cost(self) -> float:
        """Total cost to enter position."""
        total = 0
        for leg in self.legs:
            if leg.is_long:
                total += leg.entry_price * leg.quantity * 100
            else:
                total -= leg.entry_price * leg.quantity * 100
        return total
    
    @property
    def min_dte(self) -> int:
        """Minimum DTE across all legs."""
        return min(leg.days_to_expiry for leg in self.legs)
    
    def update_prices(
        self,
        prices: Dict[str, float]
    ) -> None:
        """
        Update current prices for all legs.
        
        Args:
            prices: Dict mapping option identifiers to prices
        """
        for leg in self.legs:
            key = f"{leg.option_type.value}_{leg.strike}_{leg.expiration}"
            if key in prices:
                leg.current_price = prices[key]
    
    def close_position(
        self,
        exit_time: datetime,
        exit_reason: str,
        exit_prices: Dict[str, float]
    ) -> float:
        """
        Close the position.
        
        Args:
            exit_time: Time of exit
            exit_reason: Reason for exit
            exit_prices: Exit prices for each leg
        
        Returns:
            Realized P&L
        """
        self.update_prices(exit_prices)
        self.realized_pnl = self.unrealized_pnl
        self.exit_time = exit_time
        self.exit_reason = exit_reason
        self.is_open = False
        return self.realized_pnl
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'position_id': self.position_id,
            'symbol': self.symbol,
            'strategy': self.strategy_name,
            'entry_time': str(self.entry_time),
            'exit_time': str(self.exit_time) if self.exit_time else None,
            'is_open': self.is_open,
            'legs': [leg.to_dict() for leg in self.legs],
            'net_delta': self.net_delta,
            'net_gamma': self.net_gamma,
            'net_theta': self.net_theta,
            'net_vega': self.net_vega,
            'unrealized_pnl': self.unrealized_pnl,
            'realized_pnl': self.realized_pnl,
            'total_cost': self.total_cost,
            'min_dte': self.min_dte
        }


class PositionManager:
    """
    Manages multiple positions and tracks portfolio Greeks.
    """
    
    def __init__(
        self,
        initial_capital: float = 100000,
        max_positions: int = 10,
        max_delta_exposure: float = 100,
        max_position_size: float = 0.1
    ):
        """
        Initialize PositionManager.
        
        Args:
            initial_capital: Starting capital
            max_positions: Maximum number of open positions
            max_delta_exposure: Maximum net portfolio delta
            max_position_size: Maximum single position size as fraction of capital
        """
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.max_positions = max_positions
        self.max_delta_exposure = max_delta_exposure
        self.max_position_size = max_position_size
        
        self.positions: Dict[str, Position] = {}
        self.closed_positions: List[Position] = []
        self.position_history: List[Dict[str, Any]] = []
        
        self._position_counter = 0
    
    @property
    def open_positions(self) -> List[Position]:
        """Get list of open positions."""
        return [p for p in self.positions.values() if p.is_open]
    
    @property
    def portfolio_delta(self) -> float:
        """Total portfolio delta."""
        return sum(p.net_delta for p in self.open_positions)
    
    @property
    def portfolio_gamma(self) -> float:
        """Total portfolio gamma."""
        return sum(p.net_gamma for p in self.open_positions)
    
    @property
    def portfolio_theta(self) -> float:
        """Total portfolio theta."""
        return sum(p.net_theta for p in self.open_positions)
    
    @property
    def portfolio_vega(self) -> float:
        """Total portfolio vega."""
        return sum(p.net_vega for p in self.open_positions)
    
    @property
    def portfolio_value(self) -> float:
        """Total portfolio value including unrealized P&L."""
        unrealized = sum(p.unrealized_pnl for p in self.open_positions)
        return self.current_capital + unrealized
    
    @property
    def margin_used(self) -> float:
        """Total margin in use."""
        return sum(p.initial_margin for p in self.open_positions)
    
    @property
    def available_margin(self) -> float:
        """Available margin for new positions."""
        return self.current_capital - self.margin_used
    
    def can_open_position(
        self,
        margin_required: float,
        position_delta: float
    ) -> Tuple[bool, str]:
        """
        Check if a new position can be opened.
        
        Args:
            margin_required: Margin for new position
            position_delta: Delta of new position
        
        Returns:
            Tuple of (can_open, reason)
        """
        # Check number of positions
        if len(self.open_positions) >= self.max_positions:
            return False, "Maximum positions reached"
        
        # Check margin
        if margin_required > self.available_margin:
            return False, "Insufficient margin"
        
        # Check position size
        if margin_required > self.current_capital * self.max_position_size:
            return False, "Position too large"
        
        # Check delta exposure
        new_delta = self.portfolio_delta + position_delta
        if abs(new_delta) > self.max_delta_exposure:
            return False, "Would exceed delta exposure limit"
        
        return True, "OK"
    
    def open_position(
        self,
        symbol: str,
        strategy_name: str,
        legs: List[OptionLeg],
        entry_time: datetime,
        underlying_price: float,
        iv: float = 0.0,
        vix: float = 0.0
    ) -> Optional[Position]:
        """
        Open a new position.
        
        Args:
            symbol: Underlying symbol
            strategy_name: Name of strategy
            legs: List of option legs
            entry_time: Entry timestamp
            underlying_price: Current underlying price
            iv: Current IV
            vix: Current VIX
        
        Returns:
            Position object or None if cannot open
        """
        # Generate position ID
        self._position_counter += 1
        position_id = f"{symbol}_{strategy_name}_{self._position_counter}"
        
        # Calculate margin (simplified)
        margin = self._calculate_margin(legs, underlying_price)
        
        # Calculate position delta
        position_delta = sum(leg.current_delta for leg in legs)
        
        # Check if we can open
        can_open, reason = self.can_open_position(margin, position_delta)
        if not can_open:
            print(f"Cannot open position: {reason}")
            return None
        
        # Create position
        position = Position(
            position_id=position_id,
            symbol=symbol,
            strategy_name=strategy_name,
            legs=legs,
            entry_time=entry_time,
            initial_margin=margin,
            underlying_at_entry=underlying_price,
            iv_at_entry=iv,
            vix_at_entry=vix
        )
        
        # Calculate max profit/loss
        position.max_profit, position.max_loss = self._calculate_max_pnl(legs, underlying_price)
        
        # Store position
        self.positions[position_id] = position
        
        # Record in history
        self.position_history.append({
            'time': entry_time,
            'action': 'open',
            'position_id': position_id,
            'strategy': strategy_name,
            'capital': self.current_capital,
            'portfolio_value': self.portfolio_value
        })
        
        return position
    
    def close_position(
        self,
        position_id: str,
        exit_time: datetime,
        exit_reason: str,
        exit_prices: Dict[str, float],
        commission: float = 0.0
    ) -> float:
        """
        Close a position.
        
        Args:
            position_id: Position to close
            exit_time: Exit timestamp
            exit_reason: Reason for closing
            exit_prices: Exit prices for legs
            commission: Total commission for closing
        
        Returns:
            Realized P&L
        """
        if position_id not in self.positions:
            raise ValueError(f"Position not found: {position_id}")
        
        position = self.positions[position_id]
        
        # Close and get P&L
        pnl = position.close_position(exit_time, exit_reason, exit_prices)
        pnl -= commission
        
        # Update capital
        self.current_capital += pnl
        
        # Move to closed
        self.closed_positions.append(position)
        
        # Record in history
        self.position_history.append({
            'time': exit_time,
            'action': 'close',
            'position_id': position_id,
            'reason': exit_reason,
            'pnl': pnl,
            'capital': self.current_capital,
            'portfolio_value': self.portfolio_value
        })
        
        return pnl
    
    def _calculate_margin(
        self,
        legs: List[OptionLeg],
        underlying_price: float
    ) -> float:
        """
        Calculate margin requirement for position.
        
        Uses simplified margin calculation.
        """
        margin = 0
        
        # Group legs by type
        long_calls = [l for l in legs if l.is_call and l.is_long]
        short_calls = [l for l in legs if l.is_call and not l.is_long]
        long_puts = [l for l in legs if not l.is_call and l.is_long]
        short_puts = [l for l in legs if not l.is_call and not l.is_long]
        
        # Cost of long options
        for leg in long_calls + long_puts:
            margin += leg.entry_price * leg.quantity * 100
        
        # Margin for naked shorts
        for leg in short_calls:
            # Covered if there's a matching long call
            covered = any(l.strike <= leg.strike for l in long_calls)
            if not covered:
                # Naked call margin: 20% of underlying + premium
                margin += (0.20 * underlying_price + leg.entry_price) * leg.quantity * 100
            else:
                # Spread margin: max loss
                matching_long = min((l for l in long_calls if l.strike <= leg.strike), 
                                   key=lambda x: x.strike)
                margin += (matching_long.strike - leg.strike) * leg.quantity * 100
        
        for leg in short_puts:
            # Covered if there's a matching long put
            covered = any(l.strike >= leg.strike for l in long_puts)
            if not covered:
                # Naked put margin: 20% of strike + premium
                margin += (0.20 * leg.strike + leg.entry_price) * leg.quantity * 100
            else:
                # Spread margin: max loss
                matching_long = max((l for l in long_puts if l.strike >= leg.strike),
                                   key=lambda x: x.strike)
                margin += (matching_long.strike - leg.strike) * leg.quantity * 100
        
        return max(margin, 0)
    
    def _calculate_max_pnl(
        self,
        legs: List[OptionLeg],
        underlying_price: float
    ) -> Tuple[float, float]:
        """
        Calculate maximum profit and loss for position.
        
        Returns:
            Tuple of (max_profit, max_loss)
        """
        # Simulate payoff at different prices
        prices = np.linspace(underlying_price * 0.5, underlying_price * 1.5, 100)
        payoffs = []
        
        for price in prices:
            payoff = 0
            for leg in legs:
                if leg.is_call:
                    intrinsic = max(price - leg.strike, 0)
                else:
                    intrinsic = max(leg.strike - price, 0)
                
                multiplier = 1 if leg.is_long else -1
                leg_pnl = (intrinsic - leg.entry_price) * multiplier * leg.quantity * 100
                payoff += leg_pnl
            
            payoffs.append(payoff)
        
        max_profit = max(payoffs)
        max_loss = min(payoffs)
        
        return max_profit, max_loss
    
    def update_positions(
        self,
        current_time: datetime,
        prices: Dict[str, float],
        greeks: Dict[str, Dict[str, float]] = None
    ) -> None:
        """
        Update all positions with current market data.
        
        Args:
            current_time: Current timestamp
            prices: Current option prices
            greeks: Current Greeks for each option
        """
        for position in self.open_positions:
            position.update_prices(prices)
            
            if greeks:
                for leg in position.legs:
                    key = f"{leg.option_type.value}_{leg.strike}_{leg.expiration}"
                    if key in greeks:
                        g = greeks[key]
                        leg.update_greeks(
                            g.get('delta', 0),
                            g.get('gamma', 0),
                            g.get('theta', 0),
                            g.get('vega', 0)
                        )
    
    def get_positions_dataframe(self) -> pd.DataFrame:
        """Get all positions as DataFrame."""
        data = [p.to_dict() for p in self.positions.values()]
        return pd.DataFrame(data)
    
    def get_history_dataframe(self) -> pd.DataFrame:
        """Get position history as DataFrame."""
        return pd.DataFrame(self.position_history)
    
    def get_portfolio_summary(self) -> Dict[str, Any]:
        """Get portfolio summary."""
        return {
            'initial_capital': self.initial_capital,
            'current_capital': self.current_capital,
            'portfolio_value': self.portfolio_value,
            'unrealized_pnl': self.portfolio_value - self.current_capital,
            'open_positions': len(self.open_positions),
            'closed_positions': len(self.closed_positions),
            'margin_used': self.margin_used,
            'available_margin': self.available_margin,
            'portfolio_delta': self.portfolio_delta,
            'portfolio_gamma': self.portfolio_gamma,
            'portfolio_theta': self.portfolio_theta,
            'portfolio_vega': self.portfolio_vega
        }
