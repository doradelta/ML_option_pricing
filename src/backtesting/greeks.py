"""
Greeks Monitoring

Track and manage Greeks exposure during backtesting.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
import warnings


@dataclass
class GreeksSnapshot:
    """Snapshot of position Greeks at a point in time."""
    timestamp: datetime
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float = 0.0
    
    # Dollar Greeks
    dollar_delta: float = 0.0
    dollar_gamma: float = 0.0
    dollar_theta: float = 0.0
    dollar_vega: float = 0.0
    
    # Context
    underlying_price: float = 0.0
    iv: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp,
            'delta': self.delta,
            'gamma': self.gamma,
            'theta': self.theta,
            'vega': self.vega,
            'rho': self.rho,
            'dollar_delta': self.dollar_delta,
            'dollar_gamma': self.dollar_gamma,
            'dollar_theta': self.dollar_theta,
            'dollar_vega': self.dollar_vega,
            'underlying_price': self.underlying_price,
            'iv': self.iv
        }


@dataclass
class GreeksRisk:
    """Risk limits for Greeks exposure."""
    max_delta: float = 100.0
    max_gamma: float = 50.0
    max_theta: float = -100.0  # Daily theta decay limit
    max_vega: float = 500.0
    
    # Delta hedging
    delta_hedge_threshold: float = 20.0  # Hedge when |delta| > threshold
    delta_hedge_target: float = 0.0  # Target delta after hedge
    
    # Gamma scalping
    gamma_scalp_threshold: float = 0.5  # % move to trigger scalp
    
    def is_within_limits(
        self,
        delta: float,
        gamma: float,
        theta: float,
        vega: float
    ) -> Tuple[bool, List[str]]:
        """
        Check if Greeks are within risk limits.
        
        Returns:
            Tuple of (within_limits, list of violations)
        """
        violations = []
        
        if abs(delta) > self.max_delta:
            violations.append(f"Delta {delta:.1f} exceeds limit {self.max_delta:.1f}")
        
        if abs(gamma) > self.max_gamma:
            violations.append(f"Gamma {gamma:.1f} exceeds limit {self.max_gamma:.1f}")
        
        if theta < self.max_theta:  # More negative than limit
            violations.append(f"Theta {theta:.1f} exceeds limit {self.max_theta:.1f}")
        
        if abs(vega) > self.max_vega:
            violations.append(f"Vega {vega:.1f} exceeds limit {self.max_vega:.1f}")
        
        return len(violations) == 0, violations
    
    def should_delta_hedge(self, delta: float) -> bool:
        """Check if delta hedging is needed."""
        return abs(delta) > self.delta_hedge_threshold


class GreeksMonitor:
    """
    Monitors and manages Greeks exposure over time.
    """
    
    def __init__(
        self,
        risk_limits: GreeksRisk = None,
        record_interval: int = 1  # Record every N updates
    ):
        """
        Initialize GreeksMonitor.
        
        Args:
            risk_limits: GreeksRisk limits configuration
            record_interval: How often to record snapshots
        """
        self.risk_limits = risk_limits or GreeksRisk()
        self.record_interval = record_interval
        
        self.history: List[GreeksSnapshot] = []
        self.alerts: List[Dict[str, Any]] = []
        self.hedge_actions: List[Dict[str, Any]] = []
        
        self._update_count = 0
    
    def update(
        self,
        timestamp: datetime,
        delta: float,
        gamma: float,
        theta: float,
        vega: float,
        rho: float = 0.0,
        underlying_price: float = 0.0,
        iv: float = 0.0
    ) -> Optional[Dict[str, Any]]:
        """
        Update Greeks monitor with current values.
        
        Args:
            timestamp: Current timestamp
            delta: Current delta
            gamma: Current gamma
            theta: Current theta
            vega: Current vega
            rho: Current rho
            underlying_price: Current underlying price
            iv: Current implied volatility
        
        Returns:
            Alert dictionary if limits exceeded, None otherwise
        """
        self._update_count += 1
        
        # Calculate dollar Greeks
        dollar_delta = delta * underlying_price
        dollar_gamma = gamma * underlying_price ** 2 / 100
        dollar_theta = theta  # Already in dollars
        dollar_vega = vega * iv / 100 if iv > 0 else vega
        
        # Create snapshot
        snapshot = GreeksSnapshot(
            timestamp=timestamp,
            delta=delta,
            gamma=gamma,
            theta=theta,
            vega=vega,
            rho=rho,
            dollar_delta=dollar_delta,
            dollar_gamma=dollar_gamma,
            dollar_theta=dollar_theta,
            dollar_vega=dollar_vega,
            underlying_price=underlying_price,
            iv=iv
        )
        
        # Record if interval reached
        if self._update_count % self.record_interval == 0:
            self.history.append(snapshot)
        
        # Check risk limits
        within_limits, violations = self.risk_limits.is_within_limits(
            delta, gamma, theta, vega
        )
        
        if not within_limits:
            alert = {
                'timestamp': timestamp,
                'type': 'limit_breach',
                'violations': violations,
                'greeks': snapshot.to_dict()
            }
            self.alerts.append(alert)
            return alert
        
        return None
    
    def check_delta_hedge_needed(
        self,
        delta: float,
        underlying_price: float
    ) -> Optional[Dict[str, Any]]:
        """
        Check if delta hedging is needed and calculate hedge.
        
        Args:
            delta: Current position delta
            underlying_price: Current underlying price
        
        Returns:
            Hedge action dictionary or None
        """
        if not self.risk_limits.should_delta_hedge(delta):
            return None
        
        # Calculate shares needed to hedge
        target_delta = self.risk_limits.delta_hedge_target
        hedge_delta = target_delta - delta
        shares_needed = int(hedge_delta * 100)  # 100 shares per delta
        
        if shares_needed == 0:
            return None
        
        action = {
            'type': 'delta_hedge',
            'current_delta': delta,
            'target_delta': target_delta,
            'shares_needed': shares_needed,
            'side': 'buy' if shares_needed > 0 else 'sell',
            'underlying_price': underlying_price,
            'notional_value': abs(shares_needed) * underlying_price
        }
        
        self.hedge_actions.append(action)
        return action
    
    def calculate_pnl_attribution(
        self,
        price_change: float,
        iv_change: float,
        time_passed: float,  # In days
        rate_change: float = 0.0
    ) -> Dict[str, float]:
        """
        Calculate P&L attribution to each Greek.
        
        Args:
            price_change: Change in underlying price
            iv_change: Change in implied volatility (points)
            time_passed: Time passed in days
            rate_change: Change in interest rate (points)
        
        Returns:
            Dictionary of P&L by Greek
        """
        if not self.history:
            return {}
        
        latest = self.history[-1]
        
        # First-order approximations
        delta_pnl = latest.delta * price_change * 100
        gamma_pnl = 0.5 * latest.gamma * price_change ** 2 * 100
        theta_pnl = latest.theta * time_passed
        vega_pnl = latest.vega * iv_change
        rho_pnl = latest.rho * rate_change
        
        total_pnl = delta_pnl + gamma_pnl + theta_pnl + vega_pnl + rho_pnl
        
        return {
            'delta_pnl': delta_pnl,
            'gamma_pnl': gamma_pnl,
            'theta_pnl': theta_pnl,
            'vega_pnl': vega_pnl,
            'rho_pnl': rho_pnl,
            'total_pnl': total_pnl,
            'explained_pnl': delta_pnl + gamma_pnl + theta_pnl + vega_pnl + rho_pnl
        }
    
    def get_greeks_summary(self) -> Dict[str, Any]:
        """Get summary of Greeks over time."""
        if not self.history:
            return {}
        
        df = pd.DataFrame([s.to_dict() for s in self.history])
        
        return {
            'current_delta': df['delta'].iloc[-1],
            'current_gamma': df['gamma'].iloc[-1],
            'current_theta': df['theta'].iloc[-1],
            'current_vega': df['vega'].iloc[-1],
            'avg_delta': df['delta'].mean(),
            'avg_gamma': df['gamma'].mean(),
            'max_abs_delta': df['delta'].abs().max(),
            'max_abs_gamma': df['gamma'].abs().max(),
            'total_theta_decay': df['theta'].sum(),
            'delta_std': df['delta'].std(),
            'n_alerts': len(self.alerts),
            'n_hedges': len(self.hedge_actions)
        }
    
    def get_history_dataframe(self) -> pd.DataFrame:
        """Get Greeks history as DataFrame."""
        return pd.DataFrame([s.to_dict() for s in self.history])
    
    def get_alerts_dataframe(self) -> pd.DataFrame:
        """Get alerts as DataFrame."""
        return pd.DataFrame(self.alerts)
    
    def calculate_gamma_pnl(
        self,
        price_path: np.ndarray,
        avg_gamma: float = None
    ) -> float:
        """
        Calculate theoretical gamma P&L from price path.
        
        Args:
            price_path: Array of prices
            avg_gamma: Average gamma (uses historical if None)
        
        Returns:
            Gamma P&L
        """
        if avg_gamma is None:
            if not self.history:
                return 0.0
            avg_gamma = np.mean([s.gamma for s in self.history])
        
        # Sum of squared returns
        returns = np.diff(price_path)
        gamma_pnl = 0.5 * avg_gamma * np.sum(returns ** 2) * 100
        
        return gamma_pnl
    
    def suggest_adjustment(
        self,
        position_type: str,
        current_greeks: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Suggest position adjustment based on Greeks.
        
        Args:
            position_type: Type of options position
            current_greeks: Current Greek values
        
        Returns:
            Adjustment suggestion
        """
        suggestions = []
        
        delta = current_greeks.get('delta', 0)
        gamma = current_greeks.get('gamma', 0)
        theta = current_greeks.get('theta', 0)
        vega = current_greeks.get('vega', 0)
        
        # Delta adjustment
        if abs(delta) > self.risk_limits.max_delta * 0.8:
            if delta > 0:
                suggestions.append({
                    'greek': 'delta',
                    'action': 'reduce_long_delta',
                    'options': ['sell_calls', 'buy_puts', 'short_stock']
                })
            else:
                suggestions.append({
                    'greek': 'delta',
                    'action': 'reduce_short_delta',
                    'options': ['buy_calls', 'sell_puts', 'buy_stock']
                })
        
        # Gamma adjustment
        if abs(gamma) > self.risk_limits.max_gamma * 0.8:
            if gamma > 0:
                suggestions.append({
                    'greek': 'gamma',
                    'action': 'reduce_long_gamma',
                    'options': ['sell_straddle', 'sell_strangle', 'iron_condor']
                })
            else:
                suggestions.append({
                    'greek': 'gamma',
                    'action': 'reduce_short_gamma',
                    'options': ['buy_straddle', 'buy_strangle', 'close_short_options']
                })
        
        # Theta adjustment
        if theta < self.risk_limits.max_theta * 0.8:
            suggestions.append({
                'greek': 'theta',
                'action': 'reduce_theta_decay',
                'options': ['close_long_options', 'add_short_options', 'calendar_spread']
            })
        
        # Vega adjustment
        if abs(vega) > self.risk_limits.max_vega * 0.8:
            if vega > 0:
                suggestions.append({
                    'greek': 'vega',
                    'action': 'reduce_long_vega',
                    'options': ['sell_options', 'vix_put', 'ratio_spread']
                })
            else:
                suggestions.append({
                    'greek': 'vega',
                    'action': 'reduce_short_vega',
                    'options': ['buy_options', 'vix_call', 'close_short_options']
                })
        
        return {
            'position_type': position_type,
            'current_greeks': current_greeks,
            'suggestions': suggestions,
            'n_adjustments_needed': len(suggestions)
        }


class BlackScholesGreeks:
    """
    Calculate option Greeks using Black-Scholes model.
    """
    
    @staticmethod
    def calculate(
        spot: float,
        strike: float,
        time_to_expiry: float,  # In years
        volatility: float,
        rate: float,
        option_type: str = 'call'
    ) -> Dict[str, float]:
        """
        Calculate all Greeks for an option.
        
        Args:
            spot: Underlying price
            strike: Strike price
            time_to_expiry: Time to expiry in years
            volatility: Implied volatility (annualized)
            rate: Risk-free rate (annualized)
            option_type: 'call' or 'put'
        
        Returns:
            Dictionary of Greek values
        """
        from scipy.stats import norm
        
        if time_to_expiry <= 0:
            # At or past expiration
            if option_type == 'call':
                intrinsic = max(spot - strike, 0)
                delta = 1.0 if spot > strike else 0.0
            else:
                intrinsic = max(strike - spot, 0)
                delta = -1.0 if spot < strike else 0.0
            
            return {
                'price': intrinsic,
                'delta': delta,
                'gamma': 0.0,
                'theta': 0.0,
                'vega': 0.0,
                'rho': 0.0
            }
        
        sqrt_t = np.sqrt(time_to_expiry)
        
        d1 = (np.log(spot / strike) + (rate + 0.5 * volatility ** 2) * time_to_expiry) / (volatility * sqrt_t)
        d2 = d1 - volatility * sqrt_t
        
        # Standard normal PDF and CDF
        n_d1 = norm.cdf(d1)
        n_d2 = norm.cdf(d2)
        n_d1_neg = norm.cdf(-d1)
        n_d2_neg = norm.cdf(-d2)
        pdf_d1 = norm.pdf(d1)
        
        # Option price
        discount = np.exp(-rate * time_to_expiry)
        
        if option_type == 'call':
            price = spot * n_d1 - strike * discount * n_d2
            delta = n_d1
            rho = strike * time_to_expiry * discount * n_d2 / 100
        else:
            price = strike * discount * n_d2_neg - spot * n_d1_neg
            delta = n_d1 - 1
            rho = -strike * time_to_expiry * discount * n_d2_neg / 100
        
        # Common Greeks
        gamma = pdf_d1 / (spot * volatility * sqrt_t)
        
        theta_term1 = -(spot * pdf_d1 * volatility) / (2 * sqrt_t)
        if option_type == 'call':
            theta_term2 = -rate * strike * discount * n_d2
        else:
            theta_term2 = rate * strike * discount * n_d2_neg
        theta = (theta_term1 + theta_term2) / 365  # Daily theta
        
        vega = spot * pdf_d1 * sqrt_t / 100  # Per 1% vol change
        
        return {
            'price': price,
            'delta': delta,
            'gamma': gamma,
            'theta': theta,
            'vega': vega,
            'rho': rho
        }
    
    @staticmethod
    def calculate_iv(
        option_price: float,
        spot: float,
        strike: float,
        time_to_expiry: float,
        rate: float,
        option_type: str = 'call',
        max_iterations: int = 100,
        tolerance: float = 1e-6
    ) -> float:
        """
        Calculate implied volatility using Newton-Raphson.
        
        Args:
            option_price: Market option price
            spot: Underlying price
            strike: Strike price
            time_to_expiry: Time to expiry in years
            rate: Risk-free rate
            option_type: 'call' or 'put'
            max_iterations: Maximum iterations
            tolerance: Convergence tolerance
        
        Returns:
            Implied volatility
        """
        # Initial guess
        iv = 0.30
        
        for _ in range(max_iterations):
            greeks = BlackScholesGreeks.calculate(
                spot, strike, time_to_expiry, iv, rate, option_type
            )
            
            price_diff = greeks['price'] - option_price
            
            if abs(price_diff) < tolerance:
                return iv
            
            vega = greeks['vega'] * 100  # Convert back from percentage
            
            if vega < 1e-8:
                break
            
            iv -= price_diff / vega
            iv = max(0.01, min(iv, 5.0))  # Bound IV
        
        warnings.warn("IV calculation did not converge")
        return iv
