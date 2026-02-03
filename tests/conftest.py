"""
Pytest Configuration and Fixtures
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any


@pytest.fixture
def sample_ohlcv_data() -> pd.DataFrame:
    """Generate sample OHLCV data for testing."""
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    
    # Generate realistic price movements
    base_price = 100
    returns = np.random.normal(0.0005, 0.02, len(dates))
    prices = base_price * np.cumprod(1 + returns)
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices * (1 + np.random.uniform(-0.005, 0.005, len(dates))),
        'high': prices * (1 + np.random.uniform(0, 0.02, len(dates))),
        'low': prices * (1 - np.random.uniform(0, 0.02, len(dates))),
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, len(dates))
    })
    
    # Ensure high > low
    data['high'] = data[['open', 'high', 'close']].max(axis=1) * 1.001
    data['low'] = data[['open', 'low', 'close']].min(axis=1) * 0.999
    
    return data.set_index('date')


@pytest.fixture
def sample_options_chain() -> pd.DataFrame:
    """Generate sample options chain data."""
    np.random.seed(42)
    
    spot_price = 100
    strikes = np.arange(85, 116, 5)
    expirations = [7, 14, 30, 45, 60]
    
    rows = []
    for dte in expirations:
        for strike in strikes:
            # Generate realistic option data
            moneyness = strike / spot_price
            base_iv = 0.25 + 0.1 * (moneyness - 1) ** 2  # Volatility smile
            
            for option_type in ['call', 'put']:
                rows.append({
                    'symbol': 'SPY',
                    'expiration': datetime.now() + timedelta(days=dte),
                    'strike': strike,
                    'option_type': option_type,
                    'bid': max(0.01, np.random.uniform(0.5, 5)),
                    'ask': max(0.02, np.random.uniform(0.6, 5.5)),
                    'last': max(0.01, np.random.uniform(0.55, 5.25)),
                    'volume': np.random.randint(0, 5000),
                    'open_interest': np.random.randint(100, 50000),
                    'implied_volatility': base_iv + np.random.uniform(-0.02, 0.02),
                    'delta': np.random.uniform(-0.9, 0.9),
                    'gamma': np.random.uniform(0, 0.1),
                    'theta': np.random.uniform(-0.1, 0),
                    'vega': np.random.uniform(0, 0.5),
                    'dte': dte
                })
    
    return pd.DataFrame(rows)


@pytest.fixture
def sample_iv_surface() -> pd.DataFrame:
    """Generate sample IV surface data."""
    np.random.seed(42)
    
    strikes = np.arange(0.8, 1.21, 0.05)  # Moneyness
    expirations = [7, 14, 30, 45, 60, 90, 180]
    
    rows = []
    for dte in expirations:
        for strike in strikes:
            # Generate volatility surface with smile and term structure
            base_iv = 0.20
            smile = 0.15 * (strike - 1) ** 2  # Smile effect
            term = 0.02 * np.log(dte / 30)  # Term structure
            
            iv = base_iv + smile + term + np.random.uniform(-0.01, 0.01)
            
            rows.append({
                'moneyness': strike,
                'dte': dte,
                'implied_volatility': max(0.05, iv)
            })
    
    return pd.DataFrame(rows)


@pytest.fixture
def sample_features() -> pd.DataFrame:
    """Generate sample feature data."""
    np.random.seed(42)
    n_samples = 100
    
    return pd.DataFrame({
        # Volatility features
        'realized_vol_20': np.random.uniform(0.1, 0.4, n_samples),
        'iv_percentile': np.random.uniform(0, 100, n_samples),
        'iv_rv_ratio': np.random.uniform(0.5, 2.0, n_samples),
        'skew': np.random.uniform(-0.3, 0.1, n_samples),
        
        # Price action features
        'rsi_14': np.random.uniform(20, 80, n_samples),
        'macd_signal': np.random.uniform(-2, 2, n_samples),
        'bb_position': np.random.uniform(0, 1, n_samples),
        
        # Options flow features
        'put_call_ratio': np.random.uniform(0.5, 2.0, n_samples),
        'unusual_volume': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
        
        # Labels
        'direction': np.random.choice([-1, 0, 1], n_samples),
        'volatility_regime': np.random.choice([0, 1, 2], n_samples)
    })


@pytest.fixture
def sample_position() -> Dict[str, Any]:
    """Generate sample options position."""
    return {
        'symbol': 'SPY',
        'strategy': 'iron_condor',
        'legs': [
            {
                'option_type': 'put',
                'strike': 95,
                'expiration': datetime.now() + timedelta(days=30),
                'quantity': 1,
                'side': 'sell'
            },
            {
                'option_type': 'put',
                'strike': 90,
                'expiration': datetime.now() + timedelta(days=30),
                'quantity': 1,
                'side': 'buy'
            },
            {
                'option_type': 'call',
                'strike': 105,
                'expiration': datetime.now() + timedelta(days=30),
                'quantity': 1,
                'side': 'sell'
            },
            {
                'option_type': 'call',
                'strike': 110,
                'expiration': datetime.now() + timedelta(days=30),
                'quantity': 1,
                'side': 'buy'
            }
        ],
        'entry_price': 2.50,
        'max_profit': 2.50,
        'max_loss': 2.50,
        'entry_date': datetime.now()
    }


@pytest.fixture
def sample_greeks() -> Dict[str, float]:
    """Generate sample Greeks."""
    return {
        'delta': 0.05,
        'gamma': 0.02,
        'theta': -0.15,
        'vega': 0.10,
        'rho': 0.01
    }


@pytest.fixture
def sample_config() -> Dict[str, Any]:
    """Generate sample configuration."""
    return {
        'model': {
            'type': 'xgboost',
            'n_estimators': 100,
            'learning_rate': 0.1,
            'max_depth': 5
        },
        'trading': {
            'initial_capital': 100000,
            'max_position_pct': 0.10,
            'stop_loss_pct': 0.50
        },
        'features': {
            'volatility_windows': [5, 10, 20],
            'rsi_period': 14,
            'macd_fast': 12,
            'macd_slow': 26
        }
    }
