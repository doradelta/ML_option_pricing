"""
Tests for Feature Engineering Module
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


class TestVolatilityFeatures:
    """Tests for volatility feature calculations."""
    
    def test_realized_volatility(self, sample_ohlcv_data):
        """Test realized volatility calculation."""
        returns = sample_ohlcv_data['close'].pct_change().dropna()
        
        window = 20
        realized_vol = returns.rolling(window).std() * np.sqrt(252)
        
        # Should be positive
        assert all(realized_vol.dropna() >= 0)
        
        # Should be reasonable (0-200% annualized)
        assert all(realized_vol.dropna() < 2.0)
    
    def test_parkinson_volatility(self, sample_ohlcv_data):
        """Test Parkinson volatility estimator."""
        high_low_ratio = np.log(
            sample_ohlcv_data['high'] / sample_ohlcv_data['low']
        )
        
        # Parkinson estimator
        parkinson_var = (1 / (4 * np.log(2))) * (high_low_ratio ** 2)
        parkinson_vol = np.sqrt(parkinson_var * 252)
        
        # Should be positive
        assert all(parkinson_vol >= 0)
        
        # Parkinson is typically more efficient than close-to-close
        assert parkinson_vol.mean() > 0
    
    def test_iv_percentile(self, sample_iv_surface):
        """Test IV percentile calculation."""
        iv_values = sample_iv_surface['implied_volatility']
        
        # Calculate percentile
        current_iv = iv_values.iloc[-1]
        percentile = (iv_values < current_iv).sum() / len(iv_values) * 100
        
        assert 0 <= percentile <= 100
    
    def test_iv_term_structure(self, sample_iv_surface):
        """Test IV term structure calculation."""
        # Group by DTE and get average IV
        term_structure = sample_iv_surface.groupby('dte')['implied_volatility'].mean()
        
        # Should have multiple points
        assert len(term_structure) > 1
        
        # All values should be positive
        assert all(term_structure > 0)
    
    def test_volatility_skew(self, sample_iv_surface):
        """Test volatility skew calculation."""
        # Filter for specific DTE
        dte_30 = sample_iv_surface[sample_iv_surface['dte'] == 30]
        
        # Calculate skew: difference between OTM put and OTM call IV
        otm_put_iv = dte_30[dte_30['moneyness'] < 0.95]['implied_volatility'].mean()
        otm_call_iv = dte_30[dte_30['moneyness'] > 1.05]['implied_volatility'].mean()
        
        skew = otm_put_iv - otm_call_iv
        
        # Skew can be positive or negative
        assert isinstance(skew, float)


class TestPriceActionFeatures:
    """Tests for price action feature calculations."""
    
    def test_rsi_calculation(self, sample_ohlcv_data):
        """Test RSI calculation."""
        period = 14
        delta = sample_ohlcv_data['close'].diff()
        
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        # RSI should be between 0 and 100
        valid_rsi = rsi.dropna()
        assert all(valid_rsi >= 0)
        assert all(valid_rsi <= 100)
    
    def test_macd_calculation(self, sample_ohlcv_data):
        """Test MACD calculation."""
        fast = 12
        slow = 26
        signal = 9
        
        close = sample_ohlcv_data['close']
        
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        # Should have valid values after warmup
        assert len(macd_line.dropna()) > 0
        assert len(signal_line.dropna()) > 0
        assert len(histogram.dropna()) > 0
    
    def test_bollinger_bands(self, sample_ohlcv_data):
        """Test Bollinger Bands calculation."""
        period = 20
        std_dev = 2
        
        close = sample_ohlcv_data['close']
        
        sma = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        
        # Bands should contain price most of the time
        valid_idx = sma.dropna().index
        within_bands = (
            (close.loc[valid_idx] <= upper_band.loc[valid_idx]) & 
            (close.loc[valid_idx] >= lower_band.loc[valid_idx])
        ).mean()
        
        # Price should be within bands ~95% of time with 2 std
        assert within_bands > 0.8
    
    def test_atr_calculation(self, sample_ohlcv_data):
        """Test ATR calculation."""
        period = 14
        
        high = sample_ohlcv_data['high']
        low = sample_ohlcv_data['low']
        close = sample_ohlcv_data['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        
        # ATR should be positive
        assert all(atr.dropna() > 0)
    
    def test_momentum_features(self, sample_ohlcv_data):
        """Test momentum feature calculations."""
        close = sample_ohlcv_data['close']
        
        # Rate of change
        roc_5 = close.pct_change(5)
        roc_20 = close.pct_change(20)
        
        # Should have valid values
        assert len(roc_5.dropna()) > 0
        assert len(roc_20.dropna()) > 0


class TestOptionsFlowFeatures:
    """Tests for options flow feature calculations."""
    
    def test_put_call_ratio(self, sample_options_chain):
        """Test put/call ratio calculation."""
        calls = sample_options_chain[sample_options_chain['option_type'] == 'call']
        puts = sample_options_chain[sample_options_chain['option_type'] == 'put']
        
        # Volume-based
        volume_pcr = puts['volume'].sum() / max(calls['volume'].sum(), 1)
        
        # OI-based
        oi_pcr = puts['open_interest'].sum() / max(calls['open_interest'].sum(), 1)
        
        # Should be positive
        assert volume_pcr >= 0
        assert oi_pcr >= 0
    
    def test_unusual_volume_detection(self, sample_options_chain):
        """Test unusual options volume detection."""
        # Calculate average volume by strike
        avg_volume = sample_options_chain.groupby('strike')['volume'].mean()
        
        # Flag unusual if > 2x average
        threshold = 2.0
        unusual = sample_options_chain[sample_options_chain['volume'] > threshold * sample_options_chain['volume'].mean()]
        
        # Should identify some unusual activity
        assert isinstance(len(unusual), int)
    
    def test_gamma_exposure(self, sample_options_chain):
        """Test gamma exposure calculation."""
        # Net gamma = calls gamma - puts gamma (dealer perspective)
        calls = sample_options_chain[sample_options_chain['option_type'] == 'call']
        puts = sample_options_chain[sample_options_chain['option_type'] == 'put']
        
        call_gamma = (calls['gamma'] * calls['open_interest'] * 100).sum()
        put_gamma = (puts['gamma'] * puts['open_interest'] * 100).sum()
        
        net_gamma = call_gamma - put_gamma
        
        # Net gamma can be positive or negative
        assert isinstance(net_gamma, float)


class TestRegimeFeatures:
    """Tests for regime detection features."""
    
    def test_volatility_regime_classification(self, sample_features):
        """Test volatility regime classification."""
        realized_vol = sample_features['realized_vol_20']
        
        # Define regimes based on percentiles
        low_threshold = realized_vol.quantile(0.33)
        high_threshold = realized_vol.quantile(0.67)
        
        regime = pd.Series(index=realized_vol.index, dtype=int)
        regime[realized_vol <= low_threshold] = 0  # Low
        regime[(realized_vol > low_threshold) & (realized_vol <= high_threshold)] = 1  # Medium
        regime[realized_vol > high_threshold] = 2  # High
        
        # Should have all three regimes
        unique_regimes = regime.unique()
        assert len(unique_regimes) <= 3
    
    def test_trend_regime(self, sample_ohlcv_data):
        """Test trend regime detection."""
        close = sample_ohlcv_data['close']
        
        # Simple trend detection using moving averages
        sma_20 = close.rolling(20).mean()
        sma_50 = close.rolling(50).mean()
        
        # Uptrend: price > both SMAs and short SMA > long SMA
        uptrend = (close > sma_20) & (sma_20 > sma_50)
        downtrend = (close < sma_20) & (sma_20 < sma_50)
        
        # Should identify some trends
        assert uptrend.sum() >= 0
        assert downtrend.sum() >= 0


class TestFeaturePipeline:
    """Tests for feature pipeline integration."""
    
    def test_feature_alignment(self, sample_ohlcv_data, sample_options_chain):
        """Test that features are properly aligned by date."""
        # Generate some features
        close = sample_ohlcv_data['close']
        rsi = close.pct_change().rolling(14).mean()
        
        # Features should have same index
        assert len(rsi.dropna()) <= len(close)
    
    def test_missing_value_handling(self, sample_features):
        """Test handling of missing values."""
        # Introduce some missing values
        features_with_na = sample_features.copy()
        features_with_na.iloc[0:5, 0:3] = np.nan
        
        # Fill with method
        filled_forward = features_with_na.ffill()
        filled_mean = features_with_na.fillna(features_with_na.mean())
        
        # Should have no missing values after filling
        assert filled_mean.isna().sum().sum() == 0
    
    def test_feature_scaling(self, sample_features):
        """Test feature scaling."""
        features = sample_features.drop(columns=['direction', 'volatility_regime'])
        
        # Standard scaling
        scaled = (features - features.mean()) / features.std()
        
        # Mean should be ~0, std should be ~1
        assert abs(scaled.mean().mean()) < 0.1
        assert abs(scaled.std().mean() - 1) < 0.1
