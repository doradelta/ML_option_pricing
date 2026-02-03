"""
Payoff Diagram Generator

Creates static and animated payoff diagrams for all option strategies
covered in Natenberg's "Option Volatility and Pricing".
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Callable
from enum import Enum


class OptionType(Enum):
    """Option type enumeration."""
    CALL = "call"
    PUT = "put"


class PositionType(Enum):
    """Position type enumeration."""
    LONG = "long"
    SHORT = "short"


@dataclass
class OptionLeg:
    """Represents a single option leg in a strategy."""
    option_type: OptionType
    position_type: PositionType
    strike: float
    premium: float
    quantity: int = 1
    expiration_days: int = 30
    
    def payoff_at_expiry(self, spot_prices: np.ndarray) -> np.ndarray:
        """Calculate payoff at expiration for a range of spot prices."""
        if self.option_type == OptionType.CALL:
            intrinsic = np.maximum(spot_prices - self.strike, 0)
        else:  # PUT
            intrinsic = np.maximum(self.strike - spot_prices, 0)
        
        if self.position_type == PositionType.LONG:
            payoff = intrinsic - self.premium
        else:  # SHORT
            payoff = self.premium - intrinsic
        
        return payoff * self.quantity
    
    def payoff_before_expiry(
        self, 
        spot_prices: np.ndarray, 
        days_remaining: int,
        volatility: float = 0.25,
        risk_free_rate: float = 0.05
    ) -> np.ndarray:
        """Calculate estimated payoff before expiration using Black-Scholes."""
        from scipy.stats import norm
        
        if days_remaining <= 0:
            return self.payoff_at_expiry(spot_prices)
        
        T = days_remaining / 365.0
        
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            d1 = (np.log(spot_prices / self.strike) + 
                  (risk_free_rate + 0.5 * volatility**2) * T) / (volatility * np.sqrt(T))
            d2 = d1 - volatility * np.sqrt(T)
            
            if self.option_type == OptionType.CALL:
                option_value = (spot_prices * norm.cdf(d1) - 
                               self.strike * np.exp(-risk_free_rate * T) * norm.cdf(d2))
            else:  # PUT
                option_value = (self.strike * np.exp(-risk_free_rate * T) * norm.cdf(-d2) - 
                               spot_prices * norm.cdf(-d1))
        
        # Handle edge cases
        option_value = np.nan_to_num(option_value, nan=0.0, posinf=0.0, neginf=0.0)
        
        if self.position_type == PositionType.LONG:
            payoff = option_value - self.premium
        else:  # SHORT
            payoff = self.premium - option_value
        
        return payoff * self.quantity


@dataclass
class StockLeg:
    """Represents a stock position in a strategy."""
    position_type: PositionType
    entry_price: float
    quantity: int = 100
    
    def payoff(self, spot_prices: np.ndarray) -> np.ndarray:
        """Calculate payoff for stock position."""
        if self.position_type == PositionType.LONG:
            return (spot_prices - self.entry_price) * self.quantity
        else:  # SHORT
            return (self.entry_price - spot_prices) * self.quantity


@dataclass
class StrategyPayoff:
    """
    Represents a complete options strategy with multiple legs.
    """
    name: str
    description: str
    option_legs: List[OptionLeg] = field(default_factory=list)
    stock_legs: List[StockLeg] = field(default_factory=list)
    
    def total_payoff_at_expiry(self, spot_prices: np.ndarray) -> np.ndarray:
        """Calculate total strategy payoff at expiration."""
        total = np.zeros_like(spot_prices)
        
        for leg in self.option_legs:
            total += leg.payoff_at_expiry(spot_prices)
        
        for leg in self.stock_legs:
            total += leg.payoff(spot_prices)
        
        return total
    
    def total_payoff_before_expiry(
        self, 
        spot_prices: np.ndarray, 
        days_remaining: int,
        volatility: float = 0.25,
        risk_free_rate: float = 0.05
    ) -> np.ndarray:
        """Calculate total strategy payoff before expiration."""
        total = np.zeros_like(spot_prices)
        
        for leg in self.option_legs:
            total += leg.payoff_before_expiry(
                spot_prices, days_remaining, volatility, risk_free_rate
            )
        
        for leg in self.stock_legs:
            total += leg.payoff(spot_prices)
        
        return total
    
    def max_profit(self, spot_prices: np.ndarray) -> float:
        """Calculate maximum possible profit."""
        payoff = self.total_payoff_at_expiry(spot_prices)
        return float(np.max(payoff))
    
    def max_loss(self, spot_prices: np.ndarray) -> float:
        """Calculate maximum possible loss."""
        payoff = self.total_payoff_at_expiry(spot_prices)
        return float(np.min(payoff))
    
    def breakeven_points(self, spot_prices: np.ndarray) -> List[float]:
        """Find breakeven points where payoff crosses zero."""
        payoff = self.total_payoff_at_expiry(spot_prices)
        
        # Find sign changes
        sign_changes = np.where(np.diff(np.signbit(payoff)))[0]
        
        breakevens = []
        for idx in sign_changes:
            # Linear interpolation to find exact breakeven
            x1, x2 = spot_prices[idx], spot_prices[idx + 1]
            y1, y2 = payoff[idx], payoff[idx + 1]
            breakeven = x1 - y1 * (x2 - x1) / (y2 - y1)
            breakevens.append(float(breakeven))
        
        return breakevens
    
    def net_premium(self) -> float:
        """Calculate net premium paid/received."""
        total = 0.0
        for leg in self.option_legs:
            if leg.position_type == PositionType.LONG:
                total -= leg.premium * leg.quantity
            else:
                total += leg.premium * leg.quantity
        return total


class PayoffDiagram:
    """Generates payoff diagrams for option strategies."""
    
    def __init__(
        self,
        underlying_price: float = 100.0,
        price_range_pct: float = 0.30,
        num_points: int = 500
    ):
        """
        Initialize PayoffDiagram generator.
        
        Args:
            underlying_price: Current price of underlying asset
            price_range_pct: Range of prices to plot as percentage of underlying
            num_points: Number of price points for calculations
        """
        self.underlying_price = underlying_price
        self.price_range_pct = price_range_pct
        self.num_points = num_points
        self._spot_prices = None
    
    @property
    def spot_prices(self) -> np.ndarray:
        """Get array of spot prices for calculations."""
        if self._spot_prices is None:
            low = self.underlying_price * (1 - self.price_range_pct)
            high = self.underlying_price * (1 + self.price_range_pct)
            self._spot_prices = np.linspace(low, high, self.num_points)
        return self._spot_prices
    
    def calculate_greeks(
        self, 
        leg: OptionLeg, 
        spot_price: float,
        volatility: float = 0.25,
        risk_free_rate: float = 0.05,
        days_remaining: int = 30
    ) -> Dict[str, float]:
        """Calculate option Greeks for a single leg."""
        from scipy.stats import norm
        
        T = days_remaining / 365.0
        
        if T <= 0:
            # At expiration
            if leg.option_type == OptionType.CALL:
                delta = 1.0 if spot_price > leg.strike else 0.0
            else:
                delta = -1.0 if spot_price < leg.strike else 0.0
            
            if leg.position_type == PositionType.SHORT:
                delta = -delta
                
            return {
                "delta": delta * leg.quantity,
                "gamma": 0.0,
                "theta": 0.0,
                "vega": 0.0,
                "rho": 0.0
            }
        
        d1 = (np.log(spot_price / leg.strike) + 
              (risk_free_rate + 0.5 * volatility**2) * T) / (volatility * np.sqrt(T))
        d2 = d1 - volatility * np.sqrt(T)
        
        # Delta
        if leg.option_type == OptionType.CALL:
            delta = norm.cdf(d1)
        else:
            delta = norm.cdf(d1) - 1
        
        # Gamma (same for calls and puts)
        gamma = norm.pdf(d1) / (spot_price * volatility * np.sqrt(T))
        
        # Theta
        common_term = -(spot_price * norm.pdf(d1) * volatility) / (2 * np.sqrt(T))
        if leg.option_type == OptionType.CALL:
            theta = (common_term - 
                    risk_free_rate * leg.strike * np.exp(-risk_free_rate * T) * norm.cdf(d2))
        else:
            theta = (common_term + 
                    risk_free_rate * leg.strike * np.exp(-risk_free_rate * T) * norm.cdf(-d2))
        theta = theta / 365  # Daily theta
        
        # Vega (same for calls and puts)
        vega = spot_price * np.sqrt(T) * norm.pdf(d1) / 100  # Per 1% vol change
        
        # Rho
        if leg.option_type == OptionType.CALL:
            rho = leg.strike * T * np.exp(-risk_free_rate * T) * norm.cdf(d2) / 100
        else:
            rho = -leg.strike * T * np.exp(-risk_free_rate * T) * norm.cdf(-d2) / 100
        
        # Adjust for position direction
        multiplier = 1 if leg.position_type == PositionType.LONG else -1
        
        return {
            "delta": delta * multiplier * leg.quantity,
            "gamma": gamma * multiplier * leg.quantity,
            "theta": theta * multiplier * leg.quantity,
            "vega": vega * multiplier * leg.quantity,
            "rho": rho * multiplier * leg.quantity
        }
    
    def strategy_greeks(
        self,
        strategy: StrategyPayoff,
        volatility: float = 0.25,
        risk_free_rate: float = 0.05,
        days_remaining: int = 30
    ) -> Dict[str, float]:
        """Calculate aggregate Greeks for entire strategy."""
        total_greeks = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0, "rho": 0.0}
        
        for leg in strategy.option_legs:
            leg_greeks = self.calculate_greeks(
                leg, self.underlying_price, volatility, risk_free_rate, days_remaining
            )
            for greek, value in leg_greeks.items():
                total_greeks[greek] += value
        
        # Add stock delta
        for leg in strategy.stock_legs:
            delta = leg.quantity / 100  # Normalize to per-share delta
            if leg.position_type == PositionType.SHORT:
                delta = -delta
            total_greeks["delta"] += delta
        
        return total_greeks


# =============================================================================
# STRATEGY FACTORY - Creates all strategies from Natenberg's book
# =============================================================================

class StrategyFactory:
    """Factory for creating all option strategies from Natenberg's book."""
    
    def __init__(self, underlying_price: float = 100.0):
        self.S = underlying_price
    
    # =========================================================================
    # BASIC STRATEGIES
    # =========================================================================
    
    def long_call(self, strike: float = None, premium: float = None) -> StrategyPayoff:
        """Long Call - Bullish directional bet."""
        strike = strike or self.S
        premium = premium or self._estimate_premium(strike, OptionType.CALL)
        
        return StrategyPayoff(
            name="Long Call",
            description="Bullish strategy with unlimited profit potential and limited risk.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, strike, premium)
            ]
        )
    
    def short_call(self, strike: float = None, premium: float = None) -> StrategyPayoff:
        """Short Call - Bearish/Neutral with income."""
        strike = strike or self.S * 1.05
        premium = premium or self._estimate_premium(strike, OptionType.CALL)
        
        return StrategyPayoff(
            name="Short Call",
            description="Bearish/Neutral strategy. Collect premium with unlimited risk.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, strike, premium)
            ]
        )
    
    def long_put(self, strike: float = None, premium: float = None) -> StrategyPayoff:
        """Long Put - Bearish directional bet."""
        strike = strike or self.S
        premium = premium or self._estimate_premium(strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Long Put",
            description="Bearish strategy with large profit potential and limited risk.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.LONG, strike, premium)
            ]
        )
    
    def short_put(self, strike: float = None, premium: float = None) -> StrategyPayoff:
        """Short Put - Bullish/Neutral with income."""
        strike = strike or self.S * 0.95
        premium = premium or self._estimate_premium(strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Short Put",
            description="Bullish/Neutral strategy. Collect premium with downside risk.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.SHORT, strike, premium)
            ]
        )
    
    def covered_call(
        self, 
        call_strike: float = None, 
        call_premium: float = None,
        stock_entry: float = None
    ) -> StrategyPayoff:
        """Covered Call - Income strategy on long stock."""
        call_strike = call_strike or self.S * 1.05
        call_premium = call_premium or self._estimate_premium(call_strike, OptionType.CALL)
        stock_entry = stock_entry or self.S
        
        return StrategyPayoff(
            name="Covered Call",
            description="Long stock + short call. Generate income with capped upside.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, call_strike, call_premium)
            ],
            stock_legs=[
                StockLeg(PositionType.LONG, stock_entry, 100)
            ]
        )
    
    def protective_put(
        self, 
        put_strike: float = None, 
        put_premium: float = None,
        stock_entry: float = None
    ) -> StrategyPayoff:
        """Protective Put - Hedge long stock position."""
        put_strike = put_strike or self.S * 0.95
        put_premium = put_premium or self._estimate_premium(put_strike, OptionType.PUT)
        stock_entry = stock_entry or self.S
        
        return StrategyPayoff(
            name="Protective Put",
            description="Long stock + long put. Insurance against downside.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.LONG, put_strike, put_premium)
            ],
            stock_legs=[
                StockLeg(PositionType.LONG, stock_entry, 100)
            ]
        )
    
    # =========================================================================
    # VERTICAL SPREADS
    # =========================================================================
    
    def bull_call_spread(
        self, 
        lower_strike: float = None, 
        upper_strike: float = None
    ) -> StrategyPayoff:
        """Bull Call Spread - Bullish with defined risk/reward."""
        lower_strike = lower_strike or self.S * 0.97
        upper_strike = upper_strike or self.S * 1.03
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.CALL)
        upper_premium = self._estimate_premium(upper_strike, OptionType.CALL)
        
        return StrategyPayoff(
            name="Bull Call Spread",
            description="Buy lower strike call, sell higher strike call. Bullish with capped profit.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, lower_strike, lower_premium),
                OptionLeg(OptionType.CALL, PositionType.SHORT, upper_strike, upper_premium)
            ]
        )
    
    def bear_call_spread(
        self, 
        lower_strike: float = None, 
        upper_strike: float = None
    ) -> StrategyPayoff:
        """Bear Call Spread (Credit Call Spread) - Bearish credit spread."""
        lower_strike = lower_strike or self.S * 1.02
        upper_strike = upper_strike or self.S * 1.08
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.CALL)
        upper_premium = self._estimate_premium(upper_strike, OptionType.CALL)
        
        return StrategyPayoff(
            name="Bear Call Spread",
            description="Sell lower strike call, buy higher strike call. Bearish credit spread.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, lower_strike, lower_premium),
                OptionLeg(OptionType.CALL, PositionType.LONG, upper_strike, upper_premium)
            ]
        )
    
    def bull_put_spread(
        self, 
        lower_strike: float = None, 
        upper_strike: float = None
    ) -> StrategyPayoff:
        """Bull Put Spread (Credit Put Spread) - Bullish credit spread."""
        lower_strike = lower_strike or self.S * 0.92
        upper_strike = upper_strike or self.S * 0.98
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.PUT)
        upper_premium = self._estimate_premium(upper_strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Bull Put Spread",
            description="Sell higher strike put, buy lower strike put. Bullish credit spread.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.SHORT, upper_strike, upper_premium),
                OptionLeg(OptionType.PUT, PositionType.LONG, lower_strike, lower_premium)
            ]
        )
    
    def bear_put_spread(
        self, 
        lower_strike: float = None, 
        upper_strike: float = None
    ) -> StrategyPayoff:
        """Bear Put Spread - Bearish with defined risk/reward."""
        lower_strike = lower_strike or self.S * 0.97
        upper_strike = upper_strike or self.S * 1.03
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.PUT)
        upper_premium = self._estimate_premium(upper_strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Bear Put Spread",
            description="Buy higher strike put, sell lower strike put. Bearish with capped profit.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.LONG, upper_strike, upper_premium),
                OptionLeg(OptionType.PUT, PositionType.SHORT, lower_strike, lower_premium)
            ]
        )
    
    # =========================================================================
    # VOLATILITY STRATEGIES
    # =========================================================================
    
    def long_straddle(
        self, 
        strike: float = None
    ) -> StrategyPayoff:
        """Long Straddle - Profit from large move in either direction."""
        strike = strike or self.S
        
        call_premium = self._estimate_premium(strike, OptionType.CALL)
        put_premium = self._estimate_premium(strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Long Straddle",
            description="Buy ATM call and put. Profit from large move in either direction.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, strike, call_premium),
                OptionLeg(OptionType.PUT, PositionType.LONG, strike, put_premium)
            ]
        )
    
    def short_straddle(
        self, 
        strike: float = None
    ) -> StrategyPayoff:
        """Short Straddle - Profit from low volatility."""
        strike = strike or self.S
        
        call_premium = self._estimate_premium(strike, OptionType.CALL)
        put_premium = self._estimate_premium(strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Short Straddle",
            description="Sell ATM call and put. Profit from low volatility, unlimited risk.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, strike, call_premium),
                OptionLeg(OptionType.PUT, PositionType.SHORT, strike, put_premium)
            ]
        )
    
    def long_strangle(
        self, 
        put_strike: float = None, 
        call_strike: float = None
    ) -> StrategyPayoff:
        """Long Strangle - Cheaper than straddle, needs bigger move."""
        put_strike = put_strike or self.S * 0.95
        call_strike = call_strike or self.S * 1.05
        
        call_premium = self._estimate_premium(call_strike, OptionType.CALL)
        put_premium = self._estimate_premium(put_strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Long Strangle",
            description="Buy OTM call and put. Cheaper than straddle but needs larger move.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, call_strike, call_premium),
                OptionLeg(OptionType.PUT, PositionType.LONG, put_strike, put_premium)
            ]
        )
    
    def short_strangle(
        self, 
        put_strike: float = None, 
        call_strike: float = None
    ) -> StrategyPayoff:
        """Short Strangle - Income strategy with wider profit zone."""
        put_strike = put_strike or self.S * 0.95
        call_strike = call_strike or self.S * 1.05
        
        call_premium = self._estimate_premium(call_strike, OptionType.CALL)
        put_premium = self._estimate_premium(put_strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Short Strangle",
            description="Sell OTM call and put. Wider profit zone than straddle, unlimited risk.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, call_strike, call_premium),
                OptionLeg(OptionType.PUT, PositionType.SHORT, put_strike, put_premium)
            ]
        )
    
    # =========================================================================
    # COMPLEX STRATEGIES - BUTTERFLIES & CONDORS
    # =========================================================================
    
    def long_call_butterfly(
        self, 
        lower_strike: float = None,
        middle_strike: float = None,
        upper_strike: float = None
    ) -> StrategyPayoff:
        """Long Call Butterfly - Profit if price stays near middle strike."""
        lower_strike = lower_strike or self.S * 0.95
        middle_strike = middle_strike or self.S
        upper_strike = upper_strike or self.S * 1.05
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.CALL)
        middle_premium = self._estimate_premium(middle_strike, OptionType.CALL)
        upper_premium = self._estimate_premium(upper_strike, OptionType.CALL)
        
        return StrategyPayoff(
            name="Long Call Butterfly",
            description="Buy 1 lower call, sell 2 middle calls, buy 1 upper call. Max profit at middle strike.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, lower_strike, lower_premium, 1),
                OptionLeg(OptionType.CALL, PositionType.SHORT, middle_strike, middle_premium, 2),
                OptionLeg(OptionType.CALL, PositionType.LONG, upper_strike, upper_premium, 1)
            ]
        )
    
    def long_put_butterfly(
        self, 
        lower_strike: float = None,
        middle_strike: float = None,
        upper_strike: float = None
    ) -> StrategyPayoff:
        """Long Put Butterfly - Same payoff as call butterfly, constructed with puts."""
        lower_strike = lower_strike or self.S * 0.95
        middle_strike = middle_strike or self.S
        upper_strike = upper_strike or self.S * 1.05
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.PUT)
        middle_premium = self._estimate_premium(middle_strike, OptionType.PUT)
        upper_premium = self._estimate_premium(upper_strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Long Put Butterfly",
            description="Buy 1 lower put, sell 2 middle puts, buy 1 upper put. Max profit at middle strike.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.LONG, lower_strike, lower_premium, 1),
                OptionLeg(OptionType.PUT, PositionType.SHORT, middle_strike, middle_premium, 2),
                OptionLeg(OptionType.PUT, PositionType.LONG, upper_strike, upper_premium, 1)
            ]
        )
    
    def iron_butterfly(
        self, 
        lower_strike: float = None,
        middle_strike: float = None,
        upper_strike: float = None
    ) -> StrategyPayoff:
        """Iron Butterfly - Credit version of butterfly spread."""
        lower_strike = lower_strike or self.S * 0.95
        middle_strike = middle_strike or self.S
        upper_strike = upper_strike or self.S * 1.05
        
        lower_put_premium = self._estimate_premium(lower_strike, OptionType.PUT)
        middle_put_premium = self._estimate_premium(middle_strike, OptionType.PUT)
        middle_call_premium = self._estimate_premium(middle_strike, OptionType.CALL)
        upper_call_premium = self._estimate_premium(upper_strike, OptionType.CALL)
        
        return StrategyPayoff(
            name="Iron Butterfly",
            description="Short straddle with protective wings. Credit spread with defined risk.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.LONG, lower_strike, lower_put_premium),
                OptionLeg(OptionType.PUT, PositionType.SHORT, middle_strike, middle_put_premium),
                OptionLeg(OptionType.CALL, PositionType.SHORT, middle_strike, middle_call_premium),
                OptionLeg(OptionType.CALL, PositionType.LONG, upper_strike, upper_call_premium)
            ]
        )
    
    def long_call_condor(
        self, 
        strike1: float = None,
        strike2: float = None,
        strike3: float = None,
        strike4: float = None
    ) -> StrategyPayoff:
        """Long Call Condor - Wider profit zone than butterfly."""
        strike1 = strike1 or self.S * 0.92
        strike2 = strike2 or self.S * 0.97
        strike3 = strike3 or self.S * 1.03
        strike4 = strike4 or self.S * 1.08
        
        premium1 = self._estimate_premium(strike1, OptionType.CALL)
        premium2 = self._estimate_premium(strike2, OptionType.CALL)
        premium3 = self._estimate_premium(strike3, OptionType.CALL)
        premium4 = self._estimate_premium(strike4, OptionType.CALL)
        
        return StrategyPayoff(
            name="Long Call Condor",
            description="Buy lowest call, sell 2 middle calls, buy highest call. Wider profit zone.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, strike1, premium1),
                OptionLeg(OptionType.CALL, PositionType.SHORT, strike2, premium2),
                OptionLeg(OptionType.CALL, PositionType.SHORT, strike3, premium3),
                OptionLeg(OptionType.CALL, PositionType.LONG, strike4, premium4)
            ]
        )
    
    def iron_condor(
        self, 
        put_lower: float = None,
        put_upper: float = None,
        call_lower: float = None,
        call_upper: float = None
    ) -> StrategyPayoff:
        """Iron Condor - Popular income strategy with defined risk."""
        put_lower = put_lower or self.S * 0.90
        put_upper = put_upper or self.S * 0.95
        call_lower = call_lower or self.S * 1.05
        call_upper = call_upper or self.S * 1.10
        
        put_lower_premium = self._estimate_premium(put_lower, OptionType.PUT)
        put_upper_premium = self._estimate_premium(put_upper, OptionType.PUT)
        call_lower_premium = self._estimate_premium(call_lower, OptionType.CALL)
        call_upper_premium = self._estimate_premium(call_upper, OptionType.CALL)
        
        return StrategyPayoff(
            name="Iron Condor",
            description="Bull put spread + bear call spread. Profit from low volatility with defined risk.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.LONG, put_lower, put_lower_premium),
                OptionLeg(OptionType.PUT, PositionType.SHORT, put_upper, put_upper_premium),
                OptionLeg(OptionType.CALL, PositionType.SHORT, call_lower, call_lower_premium),
                OptionLeg(OptionType.CALL, PositionType.LONG, call_upper, call_upper_premium)
            ]
        )
    
    # =========================================================================
    # RATIO STRATEGIES
    # =========================================================================
    
    def call_ratio_spread(
        self, 
        lower_strike: float = None,
        upper_strike: float = None,
        ratio: int = 2
    ) -> StrategyPayoff:
        """Call Ratio Spread - Buy 1, sell multiple at higher strike."""
        lower_strike = lower_strike or self.S
        upper_strike = upper_strike or self.S * 1.05
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.CALL)
        upper_premium = self._estimate_premium(upper_strike, OptionType.CALL)
        
        return StrategyPayoff(
            name="Call Ratio Spread",
            description=f"Buy 1 lower call, sell {ratio} upper calls. Neutral to mildly bullish.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, lower_strike, lower_premium, 1),
                OptionLeg(OptionType.CALL, PositionType.SHORT, upper_strike, upper_premium, ratio)
            ]
        )
    
    def put_ratio_spread(
        self, 
        lower_strike: float = None,
        upper_strike: float = None,
        ratio: int = 2
    ) -> StrategyPayoff:
        """Put Ratio Spread - Sell multiple at lower strike, buy 1 at higher."""
        lower_strike = lower_strike or self.S * 0.95
        upper_strike = upper_strike or self.S
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.PUT)
        upper_premium = self._estimate_premium(upper_strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Put Ratio Spread",
            description=f"Buy 1 upper put, sell {ratio} lower puts. Neutral to mildly bearish.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.LONG, upper_strike, upper_premium, 1),
                OptionLeg(OptionType.PUT, PositionType.SHORT, lower_strike, lower_premium, ratio)
            ]
        )
    
    def call_backspread(
        self, 
        lower_strike: float = None,
        upper_strike: float = None,
        ratio: int = 2
    ) -> StrategyPayoff:
        """Call Backspread - Sell 1, buy multiple at higher strike."""
        lower_strike = lower_strike or self.S * 0.97
        upper_strike = upper_strike or self.S * 1.03
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.CALL)
        upper_premium = self._estimate_premium(upper_strike, OptionType.CALL)
        
        return StrategyPayoff(
            name="Call Backspread",
            description=f"Sell 1 lower call, buy {ratio} upper calls. Unlimited upside potential.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, lower_strike, lower_premium, 1),
                OptionLeg(OptionType.CALL, PositionType.LONG, upper_strike, upper_premium, ratio)
            ]
        )
    
    def put_backspread(
        self, 
        lower_strike: float = None,
        upper_strike: float = None,
        ratio: int = 2
    ) -> StrategyPayoff:
        """Put Backspread - Buy multiple at lower strike, sell 1 at higher."""
        lower_strike = lower_strike or self.S * 0.97
        upper_strike = upper_strike or self.S * 1.03
        
        lower_premium = self._estimate_premium(lower_strike, OptionType.PUT)
        upper_premium = self._estimate_premium(upper_strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Put Backspread",
            description=f"Sell 1 upper put, buy {ratio} lower puts. Large downside profit potential.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.SHORT, upper_strike, upper_premium, 1),
                OptionLeg(OptionType.PUT, PositionType.LONG, lower_strike, lower_premium, ratio)
            ]
        )
    
    # =========================================================================
    # SYNTHETIC POSITIONS
    # =========================================================================
    
    def synthetic_long_stock(
        self, 
        strike: float = None
    ) -> StrategyPayoff:
        """Synthetic Long Stock - Replicate stock with options."""
        strike = strike or self.S
        
        call_premium = self._estimate_premium(strike, OptionType.CALL)
        put_premium = self._estimate_premium(strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Synthetic Long Stock",
            description="Long call + short put at same strike. Mimics owning 100 shares.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, strike, call_premium),
                OptionLeg(OptionType.PUT, PositionType.SHORT, strike, put_premium)
            ]
        )
    
    def synthetic_short_stock(
        self, 
        strike: float = None
    ) -> StrategyPayoff:
        """Synthetic Short Stock - Replicate short stock with options."""
        strike = strike or self.S
        
        call_premium = self._estimate_premium(strike, OptionType.CALL)
        put_premium = self._estimate_premium(strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Synthetic Short Stock",
            description="Short call + long put at same strike. Mimics shorting 100 shares.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, strike, call_premium),
                OptionLeg(OptionType.PUT, PositionType.LONG, strike, put_premium)
            ]
        )
    
    def conversion(
        self, 
        strike: float = None,
        stock_entry: float = None
    ) -> StrategyPayoff:
        """Conversion - Arbitrage position (long stock + synthetic short)."""
        strike = strike or self.S
        stock_entry = stock_entry or self.S
        
        call_premium = self._estimate_premium(strike, OptionType.CALL)
        put_premium = self._estimate_premium(strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Conversion",
            description="Long stock + long put + short call. Risk-free arbitrage if mispriced.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.LONG, strike, put_premium),
                OptionLeg(OptionType.CALL, PositionType.SHORT, strike, call_premium)
            ],
            stock_legs=[
                StockLeg(PositionType.LONG, stock_entry, 100)
            ]
        )
    
    def reversal(
        self, 
        strike: float = None,
        stock_entry: float = None
    ) -> StrategyPayoff:
        """Reversal - Opposite of conversion."""
        strike = strike or self.S
        stock_entry = stock_entry or self.S
        
        call_premium = self._estimate_premium(strike, OptionType.CALL)
        put_premium = self._estimate_premium(strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Reversal",
            description="Short stock + long call + short put. Risk-free arbitrage if mispriced.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.LONG, strike, call_premium),
                OptionLeg(OptionType.PUT, PositionType.SHORT, strike, put_premium)
            ],
            stock_legs=[
                StockLeg(PositionType.SHORT, stock_entry, 100)
            ]
        )
    
    def box_spread(
        self, 
        lower_strike: float = None,
        upper_strike: float = None
    ) -> StrategyPayoff:
        """Box Spread - Risk-free arbitrage position."""
        lower_strike = lower_strike or self.S * 0.95
        upper_strike = upper_strike or self.S * 1.05
        
        lower_call_premium = self._estimate_premium(lower_strike, OptionType.CALL)
        upper_call_premium = self._estimate_premium(upper_strike, OptionType.CALL)
        lower_put_premium = self._estimate_premium(lower_strike, OptionType.PUT)
        upper_put_premium = self._estimate_premium(upper_strike, OptionType.PUT)
        
        return StrategyPayoff(
            name="Box Spread",
            description="Bull call spread + bear put spread. Synthetic bond / arbitrage.",
            option_legs=[
                # Bull call spread
                OptionLeg(OptionType.CALL, PositionType.LONG, lower_strike, lower_call_premium),
                OptionLeg(OptionType.CALL, PositionType.SHORT, upper_strike, upper_call_premium),
                # Bear put spread
                OptionLeg(OptionType.PUT, PositionType.LONG, upper_strike, upper_put_premium),
                OptionLeg(OptionType.PUT, PositionType.SHORT, lower_strike, lower_put_premium)
            ]
        )
    
    # =========================================================================
    # TIME SPREADS
    # =========================================================================
    
    def calendar_call_spread(
        self, 
        strike: float = None,
        front_days: int = 30,
        back_days: int = 60
    ) -> StrategyPayoff:
        """Calendar Call Spread - Profit from time decay differential."""
        strike = strike or self.S
        
        # Front month (shorter expiry) - sell
        front_premium = self._estimate_premium(strike, OptionType.CALL, days=front_days)
        # Back month (longer expiry) - buy  
        back_premium = self._estimate_premium(strike, OptionType.CALL, days=back_days)
        
        return StrategyPayoff(
            name="Calendar Call Spread",
            description="Sell near-term call, buy longer-term call. Profit from time decay difference.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, strike, front_premium, 1, front_days),
                OptionLeg(OptionType.CALL, PositionType.LONG, strike, back_premium, 1, back_days)
            ]
        )
    
    def calendar_put_spread(
        self, 
        strike: float = None,
        front_days: int = 30,
        back_days: int = 60
    ) -> StrategyPayoff:
        """Calendar Put Spread - Same concept with puts."""
        strike = strike or self.S
        
        front_premium = self._estimate_premium(strike, OptionType.PUT, days=front_days)
        back_premium = self._estimate_premium(strike, OptionType.PUT, days=back_days)
        
        return StrategyPayoff(
            name="Calendar Put Spread",
            description="Sell near-term put, buy longer-term put. Profit from time decay difference.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.SHORT, strike, front_premium, 1, front_days),
                OptionLeg(OptionType.PUT, PositionType.LONG, strike, back_premium, 1, back_days)
            ]
        )
    
    def diagonal_call_spread(
        self, 
        front_strike: float = None,
        back_strike: float = None,
        front_days: int = 30,
        back_days: int = 60
    ) -> StrategyPayoff:
        """Diagonal Call Spread - Calendar + vertical combined."""
        front_strike = front_strike or self.S * 1.05  # OTM short
        back_strike = back_strike or self.S  # ATM long
        
        front_premium = self._estimate_premium(front_strike, OptionType.CALL, days=front_days)
        back_premium = self._estimate_premium(back_strike, OptionType.CALL, days=back_days)
        
        return StrategyPayoff(
            name="Diagonal Call Spread",
            description="Sell OTM short-term call, buy ATM longer-term call. Directional + time decay.",
            option_legs=[
                OptionLeg(OptionType.CALL, PositionType.SHORT, front_strike, front_premium, 1, front_days),
                OptionLeg(OptionType.CALL, PositionType.LONG, back_strike, back_premium, 1, back_days)
            ]
        )
    
    def diagonal_put_spread(
        self, 
        front_strike: float = None,
        back_strike: float = None,
        front_days: int = 30,
        back_days: int = 60
    ) -> StrategyPayoff:
        """Diagonal Put Spread - Calendar + vertical combined with puts."""
        front_strike = front_strike or self.S * 0.95  # OTM short
        back_strike = back_strike or self.S  # ATM long
        
        front_premium = self._estimate_premium(front_strike, OptionType.PUT, days=front_days)
        back_premium = self._estimate_premium(back_strike, OptionType.PUT, days=back_days)
        
        return StrategyPayoff(
            name="Diagonal Put Spread",
            description="Sell OTM short-term put, buy ATM longer-term put. Directional + time decay.",
            option_legs=[
                OptionLeg(OptionType.PUT, PositionType.SHORT, front_strike, front_premium, 1, front_days),
                OptionLeg(OptionType.PUT, PositionType.LONG, back_strike, back_premium, 1, back_days)
            ]
        )
    
    # =========================================================================
    # HELPER METHODS
    # =========================================================================
    
    def _estimate_premium(
        self, 
        strike: float, 
        option_type: OptionType,
        days: int = 30,
        volatility: float = 0.25,
        risk_free_rate: float = 0.05
    ) -> float:
        """Estimate option premium using Black-Scholes."""
        from scipy.stats import norm
        
        T = days / 365.0
        S = self.S
        K = strike
        r = risk_free_rate
        sigma = volatility
        
        if T <= 0:
            if option_type == OptionType.CALL:
                return max(S - K, 0)
            else:
                return max(K - S, 0)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == OptionType.CALL:
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        
        return round(price, 2)
    
    def get_all_strategies(self) -> Dict[str, StrategyPayoff]:
        """Return all available strategies."""
        return {
            # Basic
            "long_call": self.long_call(),
            "short_call": self.short_call(),
            "long_put": self.long_put(),
            "short_put": self.short_put(),
            "covered_call": self.covered_call(),
            "protective_put": self.protective_put(),
            
            # Vertical Spreads
            "bull_call_spread": self.bull_call_spread(),
            "bear_call_spread": self.bear_call_spread(),
            "bull_put_spread": self.bull_put_spread(),
            "bear_put_spread": self.bear_put_spread(),
            
            # Volatility
            "long_straddle": self.long_straddle(),
            "short_straddle": self.short_straddle(),
            "long_strangle": self.long_strangle(),
            "short_strangle": self.short_strangle(),
            
            # Complex
            "long_call_butterfly": self.long_call_butterfly(),
            "long_put_butterfly": self.long_put_butterfly(),
            "iron_butterfly": self.iron_butterfly(),
            "long_call_condor": self.long_call_condor(),
            "iron_condor": self.iron_condor(),
            
            # Ratio
            "call_ratio_spread": self.call_ratio_spread(),
            "put_ratio_spread": self.put_ratio_spread(),
            "call_backspread": self.call_backspread(),
            "put_backspread": self.put_backspread(),
            
            # Synthetic
            "synthetic_long_stock": self.synthetic_long_stock(),
            "synthetic_short_stock": self.synthetic_short_stock(),
            "conversion": self.conversion(),
            "reversal": self.reversal(),
            "box_spread": self.box_spread(),
            
            # Time Spreads
            "calendar_call_spread": self.calendar_call_spread(),
            "calendar_put_spread": self.calendar_put_spread(),
            "diagonal_call_spread": self.diagonal_call_spread(),
            "diagonal_put_spread": self.diagonal_put_spread()
        }
