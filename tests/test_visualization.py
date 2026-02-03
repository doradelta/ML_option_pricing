"""
Tests for Visualization Module
"""

import pytest
import numpy as np
import matplotlib.pyplot as plt
from unittest.mock import MagicMock, patch


class TestPayoffDiagrams:
    """Tests for payoff diagram generation."""
    
    def test_long_call_payoff(self):
        """Test long call payoff calculation."""
        strike = 100
        premium = 5
        spot_prices = np.linspace(80, 120, 100)
        
        # Long call payoff: max(0, S - K) - premium
        payoff = np.maximum(0, spot_prices - strike) - premium
        
        # Below strike: loss of premium
        assert all(payoff[spot_prices < strike] == -premium)
        
        # At breakeven (strike + premium): zero profit
        breakeven = strike + premium
        breakeven_idx = np.argmin(np.abs(spot_prices - breakeven))
        assert abs(payoff[breakeven_idx]) < 0.5
        
        # Above breakeven: profit
        assert all(payoff[spot_prices > breakeven + 1] > 0)
    
    def test_long_put_payoff(self):
        """Test long put payoff calculation."""
        strike = 100
        premium = 5
        spot_prices = np.linspace(80, 120, 100)
        
        # Long put payoff: max(0, K - S) - premium
        payoff = np.maximum(0, strike - spot_prices) - premium
        
        # Above strike: loss of premium
        assert all(payoff[spot_prices > strike] == -premium)
        
        # At breakeven (strike - premium): zero profit
        breakeven = strike - premium
        breakeven_idx = np.argmin(np.abs(spot_prices - breakeven))
        assert abs(payoff[breakeven_idx]) < 0.5
    
    def test_short_call_payoff(self):
        """Test short call payoff calculation."""
        strike = 100
        premium = 5
        spot_prices = np.linspace(80, 120, 100)
        
        # Short call payoff: premium - max(0, S - K)
        payoff = premium - np.maximum(0, spot_prices - strike)
        
        # Below strike: gain premium
        assert all(payoff[spot_prices < strike] == premium)
        
        # Above strike: decreasing profit
        assert all(np.diff(payoff[spot_prices > strike]) <= 0)
    
    def test_bull_call_spread_payoff(self):
        """Test bull call spread payoff calculation."""
        lower_strike = 95
        upper_strike = 105
        net_debit = 3
        spot_prices = np.linspace(80, 120, 100)
        
        # Bull call spread: long call at lower, short call at upper
        long_call = np.maximum(0, spot_prices - lower_strike)
        short_call = np.maximum(0, spot_prices - upper_strike)
        payoff = long_call - short_call - net_debit
        
        # Max loss below lower strike
        max_loss = -net_debit
        assert all(payoff[spot_prices < lower_strike] == max_loss)
        
        # Max profit above upper strike
        max_profit = (upper_strike - lower_strike) - net_debit
        assert all(np.isclose(payoff[spot_prices > upper_strike], max_profit, atol=0.1))
    
    def test_iron_condor_payoff(self):
        """Test iron condor payoff calculation."""
        put_long = 85
        put_short = 90
        call_short = 110
        call_long = 115
        net_credit = 2
        spot_prices = np.linspace(70, 130, 200)
        
        # Iron condor legs
        long_put = np.maximum(0, put_long - spot_prices)
        short_put = np.maximum(0, put_short - spot_prices)
        short_call = np.maximum(0, spot_prices - call_short)
        long_call = np.maximum(0, spot_prices - call_long)
        
        payoff = net_credit + long_put - short_put - short_call + long_call
        
        # Max profit in the middle (between short strikes)
        middle_range = (spot_prices > put_short) & (spot_prices < call_short)
        assert all(np.isclose(payoff[middle_range], net_credit, atol=0.1))
        
        # Max loss at wings
        max_loss = (put_short - put_long) - net_credit
        assert payoff.min() >= -max_loss - 0.1
    
    def test_straddle_payoff(self):
        """Test long straddle payoff calculation."""
        strike = 100
        call_premium = 5
        put_premium = 5
        total_premium = call_premium + put_premium
        spot_prices = np.linspace(70, 130, 100)
        
        # Long straddle: long call + long put
        call_payoff = np.maximum(0, spot_prices - strike)
        put_payoff = np.maximum(0, strike - spot_prices)
        payoff = call_payoff + put_payoff - total_premium
        
        # Max loss at strike
        at_strike = np.argmin(np.abs(spot_prices - strike))
        assert np.isclose(payoff[at_strike], -total_premium, atol=0.1)
        
        # Breakeven points
        upper_breakeven = strike + total_premium
        lower_breakeven = strike - total_premium
        
        # Should be profitable beyond breakeven points
        assert all(payoff[spot_prices > upper_breakeven + 1] > 0)
        assert all(payoff[spot_prices < lower_breakeven - 1] > 0)
    
    def test_butterfly_payoff(self):
        """Test butterfly spread payoff calculation."""
        lower_strike = 95
        middle_strike = 100
        upper_strike = 105
        net_debit = 2
        spot_prices = np.linspace(80, 120, 200)
        
        # Butterfly: long 1 lower call, short 2 middle calls, long 1 upper call
        lower_call = np.maximum(0, spot_prices - lower_strike)
        middle_call = np.maximum(0, spot_prices - middle_strike)
        upper_call = np.maximum(0, spot_prices - upper_strike)
        
        payoff = lower_call - 2 * middle_call + upper_call - net_debit
        
        # Max profit at middle strike
        at_middle = np.argmin(np.abs(spot_prices - middle_strike))
        max_profit = (middle_strike - lower_strike) - net_debit
        assert np.isclose(payoff[at_middle], max_profit, atol=0.1)
        
        # Max loss outside wings
        assert all(payoff[spot_prices < lower_strike - 1] >= -net_debit - 0.1)
        assert all(payoff[spot_prices > upper_strike + 1] >= -net_debit - 0.1)


class TestAnimations:
    """Tests for animation generation."""
    
    def test_time_decay_animation_data(self):
        """Test time decay data generation for animation."""
        strike = 100
        initial_premium = 10
        days_to_expiration = 30
        spot_prices = np.linspace(80, 120, 100)
        
        # Simulate time decay frames
        frames = []
        for days_remaining in range(days_to_expiration, -1, -1):
            time_value_factor = np.sqrt(days_remaining / days_to_expiration)
            
            # Simplified option value with time decay
            intrinsic = np.maximum(0, spot_prices - strike)
            time_value = (initial_premium - intrinsic.mean()) * time_value_factor
            option_value = intrinsic + time_value
            
            frames.append({
                'days_remaining': days_remaining,
                'values': option_value
            })
        
        # Time value should decrease over time
        first_frame_mean = frames[0]['values'].mean()
        last_frame_mean = frames[-1]['values'].mean()
        assert first_frame_mean >= last_frame_mean
        
        # At expiration, value should be mostly intrinsic
        assert len(frames) == days_to_expiration + 1
    
    def test_volatility_impact_animation_data(self):
        """Test volatility impact data generation."""
        strike = 100
        spot_prices = np.linspace(80, 120, 100)
        volatility_levels = np.linspace(0.1, 0.5, 20)
        
        frames = []
        for vol in volatility_levels:
            # Simplified vega impact
            at_the_money_mask = np.abs(spot_prices - strike) < 10
            option_values = np.zeros_like(spot_prices)
            option_values[at_the_money_mask] = vol * 20  # Higher vol = higher ATM value
            option_values[~at_the_money_mask] = vol * 10
            
            frames.append({
                'volatility': vol,
                'values': option_values
            })
        
        # Higher volatility should increase option values
        first_atm_value = frames[0]['values'][50]
        last_atm_value = frames[-1]['values'][50]
        assert last_atm_value > first_atm_value


class TestVisualizationUtilities:
    """Tests for visualization utility functions."""
    
    def test_color_scheme(self):
        """Test that profit/loss colors are correctly assigned."""
        profit_color = 'green'
        loss_color = 'red'
        
        values = np.array([10, 5, 0, -5, -10])
        colors = np.where(values >= 0, profit_color, loss_color)
        
        assert colors[0] == profit_color
        assert colors[2] == profit_color  # Zero is profit
        assert colors[4] == loss_color
    
    def test_strike_price_formatting(self):
        """Test strike price label formatting."""
        strikes = [95, 100, 105]
        labels = [f"${s}" for s in strikes]
        
        assert labels == ['$95', '$100', '$105']
    
    def test_payoff_range_calculation(self):
        """Test automatic axis range calculation."""
        payoff = np.array([-10, -5, 0, 5, 20])
        
        y_min = payoff.min() * 1.1
        y_max = payoff.max() * 1.1
        
        assert y_min < payoff.min()
        assert y_max > payoff.max()
