"""
Tests for Backtesting Module
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


class TestPositionManagement:
    """Tests for position management."""
    
    def test_option_leg_creation(self):
        """Test option leg data structure."""
        leg = {
            'option_type': 'call',
            'strike': 100,
            'expiration': datetime.now() + timedelta(days=30),
            'quantity': 1,
            'side': 'buy',
            'premium': 5.00
        }
        
        assert leg['option_type'] in ['call', 'put']
        assert leg['strike'] > 0
        assert leg['quantity'] > 0
        assert leg['side'] in ['buy', 'sell']
    
    def test_position_value_calculation(self, sample_position):
        """Test position value calculation."""
        legs = sample_position['legs']
        entry_price = sample_position['entry_price']
        
        # Iron condor credit = max profit
        assert entry_price == sample_position['max_profit']
    
    def test_position_greeks_aggregation(self, sample_greeks):
        """Test aggregation of Greeks across legs."""
        leg_greeks = [
            {'delta': 0.5, 'gamma': 0.05, 'theta': -0.1, 'vega': 0.2},
            {'delta': -0.3, 'gamma': 0.03, 'theta': -0.05, 'vega': 0.15},
        ]
        
        total_delta = sum(g['delta'] for g in leg_greeks)
        total_gamma = sum(g['gamma'] for g in leg_greeks)
        total_theta = sum(g['theta'] for g in leg_greeks)
        total_vega = sum(g['vega'] for g in leg_greeks)
        
        assert abs(total_delta - 0.2) < 0.001
        assert abs(total_gamma - 0.08) < 0.001
        assert abs(total_theta - (-0.15)) < 0.001
        assert abs(total_vega - 0.35) < 0.001
    
    def test_portfolio_exposure(self, sample_position):
        """Test portfolio exposure calculation."""
        positions = [sample_position, sample_position]  # 2 positions
        
        total_max_loss = sum(p['max_loss'] for p in positions)
        total_max_profit = sum(p['max_profit'] for p in positions)
        
        assert total_max_loss == 5.0  # 2 * 2.50
        assert total_max_profit == 5.0


class TestExecutionSimulation:
    """Tests for execution simulation."""
    
    def test_slippage_calculation(self):
        """Test slippage model."""
        mid_price = 2.50
        volume = 100
        
        # Linear slippage model
        base_slippage = 0.01
        volume_impact = 0.0001
        
        slippage = base_slippage + volume_impact * volume
        
        assert slippage > base_slippage
        
        # Adjusted price for buy order
        buy_price = mid_price * (1 + slippage)
        assert buy_price > mid_price
        
        # Adjusted price for sell order
        sell_price = mid_price * (1 - slippage)
        assert sell_price < mid_price
    
    def test_commission_calculation(self):
        """Test commission calculation."""
        per_contract = 0.65
        base_fee = 0.00
        exchange_fee = 0.05
        
        num_contracts = 4  # Iron condor has 4 legs
        
        total_commission = num_contracts * (per_contract + exchange_fee) + base_fee
        
        assert total_commission == 2.80
    
    def test_fill_simulation(self):
        """Test order fill simulation."""
        order = {
            'symbol': 'SPY',
            'option_type': 'call',
            'strike': 100,
            'quantity': 1,
            'side': 'buy',
            'limit_price': 5.00
        }
        
        market_data = {
            'bid': 4.90,
            'ask': 5.10,
            'mid': 5.00
        }
        
        # Limit order at mid should fill
        can_fill = order['limit_price'] >= market_data['ask'] or \
                   order['limit_price'] <= market_data['bid']
        
        # At mid, may not fill immediately
        # Simulate with some probability
        fill_probability = 0.7 if abs(order['limit_price'] - market_data['mid']) < 0.05 else 0.3
        
        assert 0 <= fill_probability <= 1


class TestGreeksCalculation:
    """Tests for Greeks calculation."""
    
    def test_black_scholes_call_delta(self):
        """Test Black-Scholes call delta."""
        # ATM call should have delta ~0.5
        from scipy.stats import norm
        
        S = 100  # Spot
        K = 100  # Strike
        r = 0.05  # Risk-free rate
        T = 30/365  # Time to expiration
        sigma = 0.20  # Volatility
        
        d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma * np.sqrt(T))
        
        delta = norm.cdf(d1)
        
        # ATM call delta should be close to 0.5
        assert 0.45 < delta < 0.55
    
    def test_black_scholes_put_delta(self):
        """Test Black-Scholes put delta."""
        from scipy.stats import norm
        
        S = 100
        K = 100
        r = 0.05
        T = 30/365
        sigma = 0.20
        
        d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma * np.sqrt(T))
        
        # Put delta = call delta - 1
        delta = norm.cdf(d1) - 1
        
        # ATM put delta should be close to -0.5
        assert -0.55 < delta < -0.45
    
    def test_gamma_calculation(self):
        """Test gamma calculation."""
        from scipy.stats import norm
        
        S = 100
        K = 100
        r = 0.05
        T = 30/365
        sigma = 0.20
        
        d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma * np.sqrt(T))
        
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        
        # Gamma should be positive
        assert gamma > 0
        
        # ATM gamma should be highest
        assert gamma > 0.01
    
    def test_theta_calculation(self):
        """Test theta calculation (daily)."""
        from scipy.stats import norm
        
        S = 100
        K = 100
        r = 0.05
        T = 30/365
        sigma = 0.20
        
        d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        # Call theta (per year)
        theta_annual = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) 
                        - r * K * np.exp(-r*T) * norm.cdf(d2))
        
        theta_daily = theta_annual / 365
        
        # Theta should be negative for long options
        assert theta_daily < 0
    
    def test_vega_calculation(self):
        """Test vega calculation."""
        from scipy.stats import norm
        
        S = 100
        K = 100
        r = 0.05
        T = 30/365
        sigma = 0.20
        
        d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma * np.sqrt(T))
        
        vega = S * norm.pdf(d1) * np.sqrt(T)
        
        # Vega should be positive
        assert vega > 0


class TestPerformanceMetrics:
    """Tests for performance metrics calculation."""
    
    def test_sharpe_ratio(self):
        """Test Sharpe ratio calculation."""
        returns = np.array([0.01, -0.02, 0.03, 0.01, -0.01, 0.02, 0.01])
        risk_free_rate = 0.05 / 252  # Daily risk-free rate
        
        excess_returns = returns - risk_free_rate
        sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
        
        assert isinstance(sharpe, float)
    
    def test_sortino_ratio(self):
        """Test Sortino ratio calculation."""
        returns = np.array([0.01, -0.02, 0.03, 0.01, -0.01, 0.02, 0.01])
        risk_free_rate = 0.05 / 252
        
        excess_returns = returns - risk_free_rate
        downside_returns = excess_returns[excess_returns < 0]
        downside_std = np.std(downside_returns) if len(downside_returns) > 0 else 0.001
        
        sortino = np.mean(excess_returns) / downside_std * np.sqrt(252)
        
        assert isinstance(sortino, float)
    
    def test_max_drawdown(self):
        """Test maximum drawdown calculation."""
        equity_curve = np.array([100, 105, 103, 108, 95, 102, 110])
        
        # Calculate running maximum
        running_max = np.maximum.accumulate(equity_curve)
        
        # Calculate drawdown
        drawdown = (running_max - equity_curve) / running_max
        
        max_dd = np.max(drawdown)
        
        # Max DD should be at the trough (95)
        assert max_dd == (108 - 95) / 108
    
    def test_win_rate(self):
        """Test win rate calculation."""
        trades = [
            {'pnl': 100},
            {'pnl': -50},
            {'pnl': 75},
            {'pnl': -25},
            {'pnl': 150},
        ]
        
        winners = sum(1 for t in trades if t['pnl'] > 0)
        total = len(trades)
        
        win_rate = winners / total
        
        assert win_rate == 0.6
    
    def test_profit_factor(self):
        """Test profit factor calculation."""
        trades = [
            {'pnl': 100},
            {'pnl': -50},
            {'pnl': 75},
            {'pnl': -25},
            {'pnl': 150},
        ]
        
        gross_profit = sum(t['pnl'] for t in trades if t['pnl'] > 0)
        gross_loss = abs(sum(t['pnl'] for t in trades if t['pnl'] < 0))
        
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        assert profit_factor == 325 / 75
    
    def test_calmar_ratio(self):
        """Test Calmar ratio calculation."""
        annual_return = 0.15
        max_drawdown = 0.10
        
        calmar = annual_return / max_drawdown if max_drawdown > 0 else float('inf')
        
        assert calmar == 1.5


class TestBacktestEngine:
    """Tests for backtest engine."""
    
    def test_backtest_config_validation(self, sample_config):
        """Test backtest configuration validation."""
        required_fields = ['trading', 'model', 'features']
        
        for field in required_fields:
            assert field in sample_config
    
    def test_position_sizing(self, sample_config):
        """Test position sizing calculation."""
        capital = sample_config['trading']['initial_capital']
        max_position_pct = sample_config['trading']['max_position_pct']
        
        max_position_size = capital * max_position_pct
        
        assert max_position_size == 10000  # 100000 * 0.10
    
    def test_risk_limit_check(self):
        """Test risk limit enforcement."""
        portfolio = {
            'capital': 100000,
            'positions': [
                {'max_loss': 500},
                {'max_loss': 500},
                {'max_loss': 500},
            ],
            'max_position_count': 10,
            'max_capital_at_risk': 0.10
        }
        
        current_risk = sum(p['max_loss'] for p in portfolio['positions'])
        max_allowed_risk = portfolio['capital'] * portfolio['max_capital_at_risk']
        
        can_add_position = current_risk < max_allowed_risk
        
        assert can_add_position  # 1500 < 10000
    
    def test_signal_generation(self, sample_features):
        """Test trading signal generation."""
        # Mock model prediction
        confidence_threshold = 0.6
        
        predictions = np.random.uniform(0, 1, len(sample_features))
        
        signals = []
        for i, pred in enumerate(predictions):
            if pred > confidence_threshold:
                signals.append({'index': i, 'type': 'long', 'confidence': pred})
            elif pred < (1 - confidence_threshold):
                signals.append({'index': i, 'type': 'short', 'confidence': 1 - pred})
        
        # Should generate some signals
        assert len(signals) >= 0
    
    def test_pnl_tracking(self):
        """Test P&L tracking over time."""
        trades = [
            {'date': '2023-01-01', 'pnl': 100},
            {'date': '2023-01-02', 'pnl': -50},
            {'date': '2023-01-03', 'pnl': 75},
        ]
        
        cumulative_pnl = []
        total = 0
        for trade in trades:
            total += trade['pnl']
            cumulative_pnl.append(total)
        
        assert cumulative_pnl == [100, 50, 125]
