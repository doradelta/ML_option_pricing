"""
Market Regime Features

Identifies market regimes using various methods:
- VIX-based regimes
- Trend regimes
- Correlation regimes
- Hidden Markov Models
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass
from enum import Enum


class MarketRegime(Enum):
    """Market regime classifications."""
    CRISIS = "crisis"
    HIGH_VOL = "high_volatility"
    NORMAL = "normal"
    LOW_VOL = "low_volatility"
    COMPLACENT = "complacent"


class TrendRegime(Enum):
    """Trend regime classifications."""
    STRONG_UPTREND = "strong_uptrend"
    UPTREND = "uptrend"
    RANGING = "ranging"
    DOWNTREND = "downtrend"
    STRONG_DOWNTREND = "strong_downtrend"


@dataclass
class RegimeConfig:
    """Configuration for regime detection."""
    vix_crisis_threshold: float = 35.0
    vix_high_threshold: float = 25.0
    vix_low_threshold: float = 15.0
    vix_complacent_threshold: float = 12.0
    trend_lookback: int = 50
    correlation_lookback: int = 60


class RegimeFeatures:
    """Computes market regime features."""
    
    def __init__(self, config: RegimeConfig = None):
        """
        Initialize RegimeFeatures.
        
        Args:
            config: RegimeConfig object
        """
        self.config = config or RegimeConfig()
    
    def compute_all(
        self,
        price_df: pd.DataFrame,
        vix_df: Optional[pd.DataFrame] = None,
        spy_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Compute all regime features.
        
        Args:
            price_df: Underlying price DataFrame
            vix_df: VIX price DataFrame
            spy_df: SPY price DataFrame (for correlation)
        
        Returns:
            DataFrame with all regime features
        """
        df = price_df.copy()
        
        # VIX-based regime
        if vix_df is not None:
            df = self.compute_vix_regime(df, vix_df)
        
        # Trend regime
        df = self.compute_trend_regime(df)
        
        # Volatility regime (from price action)
        df = self.compute_volatility_regime(df)
        
        # Correlation regime
        if spy_df is not None:
            df = self.compute_correlation_regime(df, spy_df)
        
        # Market breadth (if sector data available)
        df = self.compute_momentum_regime(df)
        
        # Combined regime score
        df = self.compute_composite_regime(df)
        
        return df
    
    def compute_vix_regime(
        self,
        df: pd.DataFrame,
        vix_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute VIX-based market regime.
        
        Args:
            df: Price DataFrame
            vix_df: VIX DataFrame
        
        Returns:
            DataFrame with VIX regime features
        """
        df = df.copy()
        
        # Merge VIX data
        if 'timestamp' in df.columns and 'timestamp' in vix_df.columns:
            vix_series = vix_df.set_index('timestamp')['close']
            df['vix'] = df['timestamp'].map(vix_series)
        elif 'close' in vix_df.columns:
            # Assume aligned data
            df['vix'] = vix_df['close'].values[:len(df)]
        else:
            return df
        
        # VIX level classification
        conditions = [
            df['vix'] >= self.config.vix_crisis_threshold,
            df['vix'] >= self.config.vix_high_threshold,
            df['vix'] >= self.config.vix_low_threshold,
            df['vix'] >= self.config.vix_complacent_threshold,
            df['vix'] < self.config.vix_complacent_threshold
        ]
        choices = [
            MarketRegime.CRISIS.value,
            MarketRegime.HIGH_VOL.value,
            MarketRegime.NORMAL.value,
            MarketRegime.LOW_VOL.value,
            MarketRegime.COMPLACENT.value
        ]
        df['vix_regime'] = np.select(conditions, choices, default=MarketRegime.NORMAL.value)
        
        # Numeric encoding
        regime_map = {
            MarketRegime.CRISIS.value: 4,
            MarketRegime.HIGH_VOL.value: 3,
            MarketRegime.NORMAL.value: 2,
            MarketRegime.LOW_VOL.value: 1,
            MarketRegime.COMPLACENT.value: 0
        }
        df['vix_regime_numeric'] = df['vix_regime'].map(regime_map)
        
        # VIX percentile
        df['vix_percentile'] = df['vix'].rolling(252).apply(
            lambda x: (x.iloc[-1] > x[:-1]).mean() * 100 if len(x) > 1 else 50
        )
        
        # VIX term structure (if VIX3M available)
        # Would need additional data
        
        # VIX rate of change
        df['vix_roc_5d'] = df['vix'].pct_change(5) * 100
        df['vix_roc_21d'] = df['vix'].pct_change(21) * 100
        
        # VIX spike detection
        df['vix_spike'] = (df['vix_roc_5d'] > 30).astype(int)
        df['vix_crush'] = (df['vix_roc_5d'] < -20).astype(int)
        
        return df
    
    def compute_trend_regime(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute trend-based regime.
        
        Args:
            df: Price DataFrame
        
        Returns:
            DataFrame with trend regime features
        """
        df = df.copy()
        
        # Calculate SMAs if not present
        for period in [20, 50, 200]:
            col = f'sma_{period}'
            if col not in df.columns:
                df[col] = df['close'].rolling(period).mean()
        
        # Trend classification
        conditions = [
            # Strong uptrend: Price > SMA50 > SMA200, SMA50 rising
            (df['close'] > df['sma_50']) & 
            (df['sma_50'] > df['sma_200']) &
            (df['sma_50'] > df['sma_50'].shift(5)),
            
            # Uptrend: Price > SMA200
            (df['close'] > df['sma_200']),
            
            # Strong downtrend: Price < SMA50 < SMA200, SMA50 falling
            (df['close'] < df['sma_50']) & 
            (df['sma_50'] < df['sma_200']) &
            (df['sma_50'] < df['sma_50'].shift(5)),
            
            # Downtrend: Price < SMA200
            (df['close'] < df['sma_200'])
        ]
        choices = [
            TrendRegime.STRONG_UPTREND.value,
            TrendRegime.UPTREND.value,
            TrendRegime.STRONG_DOWNTREND.value,
            TrendRegime.DOWNTREND.value
        ]
        df['trend_regime'] = np.select(conditions, choices, default=TrendRegime.RANGING.value)
        
        # Numeric encoding
        trend_map = {
            TrendRegime.STRONG_UPTREND.value: 2,
            TrendRegime.UPTREND.value: 1,
            TrendRegime.RANGING.value: 0,
            TrendRegime.DOWNTREND.value: -1,
            TrendRegime.STRONG_DOWNTREND.value: -2
        }
        df['trend_regime_numeric'] = df['trend_regime'].map(trend_map)
        
        # Trend strength (ADX-based if available)
        if 'adx' in df.columns:
            df['trend_strength'] = df['adx']
        else:
            # Use price vs SMA as proxy
            df['trend_strength'] = np.abs(df['close'] / df['sma_50'] - 1) * 100
        
        # Trend duration
        df['trend_change'] = df['trend_regime'] != df['trend_regime'].shift(1)
        df['trend_duration'] = df.groupby(df['trend_change'].cumsum()).cumcount() + 1
        
        return df
    
    def compute_volatility_regime(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute volatility regime from price action.
        
        Args:
            df: Price DataFrame
        
        Returns:
            DataFrame with volatility regime features
        """
        df = df.copy()
        
        # Calculate realized volatility if not present
        if 'hv_21d' not in df.columns:
            log_return = np.log(df['close'] / df['close'].shift(1))
            df['hv_21d'] = log_return.rolling(21).std() * np.sqrt(252)
        
        # Volatility percentile
        df['vol_percentile'] = df['hv_21d'].rolling(252).apply(
            lambda x: (x.iloc[-1] > x[:-1]).mean() * 100 if len(x) > 1 else 50
        )
        
        # Volatility regime
        conditions = [
            df['vol_percentile'] >= 90,
            df['vol_percentile'] >= 75,
            df['vol_percentile'] >= 25,
            df['vol_percentile'] >= 10,
            df['vol_percentile'] < 10
        ]
        choices = ['extreme_high', 'high', 'normal', 'low', 'extreme_low']
        df['vol_regime'] = np.select(conditions, choices, default='normal')
        
        # Volatility expansion/contraction
        vol_sma = df['hv_21d'].rolling(50).mean()
        df['vol_expanding'] = (df['hv_21d'] > vol_sma).astype(int)
        df['vol_contracting'] = (df['hv_21d'] < vol_sma).astype(int)
        
        # Volatility regime score (-2 to +2)
        regime_score_map = {
            'extreme_low': -2,
            'low': -1,
            'normal': 0,
            'high': 1,
            'extreme_high': 2
        }
        df['vol_regime_score'] = df['vol_regime'].map(regime_score_map)
        
        return df
    
    def compute_correlation_regime(
        self,
        df: pd.DataFrame,
        market_df: pd.DataFrame,
        lookback: int = None
    ) -> pd.DataFrame:
        """
        Compute correlation regime vs market.
        
        Args:
            df: Underlying price DataFrame
            market_df: Market (SPY) price DataFrame
            lookback: Correlation lookback period
        
        Returns:
            DataFrame with correlation regime features
        """
        df = df.copy()
        
        if lookback is None:
            lookback = self.config.correlation_lookback
        
        # Calculate returns
        df['return'] = df['close'].pct_change()
        
        if 'timestamp' in df.columns and 'timestamp' in market_df.columns:
            market_returns = market_df.set_index('timestamp')['close'].pct_change()
            df['market_return'] = df['timestamp'].map(market_returns)
        else:
            df['market_return'] = market_df['close'].pct_change().values[:len(df)]
        
        # Rolling correlation
        df['correlation'] = df['return'].rolling(lookback).corr(df['market_return'])
        
        # Correlation regime
        conditions = [
            df['correlation'] >= 0.8,
            df['correlation'] >= 0.5,
            df['correlation'] >= 0.2,
            df['correlation'] >= -0.2,
            df['correlation'] < -0.2
        ]
        choices = ['high_positive', 'positive', 'low_positive', 'uncorrelated', 'negative']
        df['correlation_regime'] = np.select(conditions, choices, default='uncorrelated')
        
        # Correlation change
        df['correlation_change_21d'] = df['correlation'] - df['correlation'].shift(21)
        
        # Beta calculation
        cov = df['return'].rolling(lookback).cov(df['market_return'])
        var = df['market_return'].rolling(lookback).var()
        df['beta'] = cov / var
        
        # Beta regime
        conditions = [
            df['beta'] >= 1.5,
            df['beta'] >= 1.0,
            df['beta'] >= 0.5,
            df['beta'] >= 0
        ]
        choices = ['high_beta', 'normal_beta', 'low_beta', 'defensive']
        df['beta_regime'] = np.select(conditions, choices, default='negative_beta')
        
        return df
    
    def compute_momentum_regime(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute momentum regime.
        
        Args:
            df: Price DataFrame
        
        Returns:
            DataFrame with momentum regime features
        """
        df = df.copy()
        
        # Calculate momentum
        df['momentum_21d'] = df['close'].pct_change(21) * 100
        df['momentum_63d'] = df['close'].pct_change(63) * 100
        
        # Momentum percentile
        df['momentum_percentile'] = df['momentum_21d'].rolling(252).apply(
            lambda x: (x.iloc[-1] > x[:-1]).mean() * 100 if len(x) > 1 else 50
        )
        
        # Momentum regime
        conditions = [
            df['momentum_percentile'] >= 80,
            df['momentum_percentile'] >= 60,
            df['momentum_percentile'] >= 40,
            df['momentum_percentile'] >= 20,
            df['momentum_percentile'] < 20
        ]
        choices = ['strong_momentum', 'momentum', 'neutral', 'weak', 'very_weak']
        df['momentum_regime'] = np.select(conditions, choices, default='neutral')
        
        # Momentum acceleration
        df['momentum_accel'] = df['momentum_21d'] - df['momentum_21d'].shift(5)
        
        return df
    
    def compute_composite_regime(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute composite regime score combining multiple factors.
        
        Args:
            df: DataFrame with individual regime features
        
        Returns:
            DataFrame with composite regime score
        """
        df = df.copy()
        
        # Initialize composite score
        df['composite_regime_score'] = 0
        
        # Add trend component
        if 'trend_regime_numeric' in df.columns:
            df['composite_regime_score'] += df['trend_regime_numeric'] * 0.3
        
        # Add volatility component (inverted - high vol = bearish)
        if 'vol_regime_score' in df.columns:
            df['composite_regime_score'] -= df['vol_regime_score'] * 0.2
        
        # Add momentum component
        if 'momentum_percentile' in df.columns:
            momentum_score = (df['momentum_percentile'] - 50) / 25
            df['composite_regime_score'] += momentum_score * 0.3
        
        # Add VIX component (inverted)
        if 'vix_regime_numeric' in df.columns:
            vix_score = (2 - df['vix_regime_numeric']) / 2
            df['composite_regime_score'] += vix_score * 0.2
        
        # Classify composite regime
        conditions = [
            df['composite_regime_score'] >= 1.0,
            df['composite_regime_score'] >= 0.3,
            df['composite_regime_score'] >= -0.3,
            df['composite_regime_score'] >= -1.0,
            df['composite_regime_score'] < -1.0
        ]
        choices = ['very_bullish', 'bullish', 'neutral', 'bearish', 'very_bearish']
        df['composite_regime'] = np.select(conditions, choices, default='neutral')
        
        return df
    
    def detect_regime_with_hmm(
        self,
        df: pd.DataFrame,
        n_regimes: int = 3,
        features: List[str] = None
    ) -> pd.DataFrame:
        """
        Detect regimes using Hidden Markov Model.
        
        Args:
            df: DataFrame with features
            n_regimes: Number of hidden states
            features: Features to use for regime detection
        
        Returns:
            DataFrame with HMM regime predictions
        """
        try:
            from hmmlearn import hmm
        except ImportError:
            print("hmmlearn not installed. Run: pip install hmmlearn")
            return df
        
        df = df.copy()
        
        if features is None:
            features = ['hv_21d', 'momentum_21d']
        
        # Prepare feature matrix
        available_features = [f for f in features if f in df.columns]
        if not available_features:
            return df
        
        X = df[available_features].dropna().values
        
        if len(X) < n_regimes * 10:
            return df
        
        # Fit HMM
        model = hmm.GaussianHMM(
            n_components=n_regimes,
            covariance_type="full",
            n_iter=100,
            random_state=42
        )
        
        try:
            model.fit(X)
            
            # Predict regimes
            hidden_states = model.predict(X)
            
            # Map to DataFrame (align with non-NaN rows)
            valid_idx = df[available_features].dropna().index
            df.loc[valid_idx, 'hmm_regime'] = hidden_states
            
            # State probabilities
            probs = model.predict_proba(X)
            for i in range(n_regimes):
                df.loc[valid_idx, f'hmm_prob_state_{i}'] = probs[:, i]
            
            # Regime transition
            df['hmm_regime_change'] = (df['hmm_regime'] != df['hmm_regime'].shift(1)).astype(int)
            
        except Exception as e:
            print(f"HMM fitting error: {e}")
        
        return df
    
    def compute_regime_persistence(
        self,
        df: pd.DataFrame,
        regime_col: str = 'composite_regime'
    ) -> pd.DataFrame:
        """
        Compute regime persistence features.
        
        Args:
            df: DataFrame with regime column
            regime_col: Column name for regime
        
        Returns:
            DataFrame with persistence features
        """
        df = df.copy()
        
        if regime_col not in df.columns:
            return df
        
        # Regime duration
        df['regime_change'] = df[regime_col] != df[regime_col].shift(1)
        df['regime_duration'] = df.groupby(df['regime_change'].cumsum()).cumcount() + 1
        
        # Average regime duration
        regime_durations = df.groupby(df['regime_change'].cumsum())['regime_duration'].max()
        df['avg_regime_duration'] = regime_durations.expanding().mean().reindex(df.index, method='ffill')
        
        # Transition probabilities (simplified)
        regime_changes = df[df['regime_change']]
        if len(regime_changes) > 1:
            prev_regimes = regime_changes[regime_col].shift(1)
            curr_regimes = regime_changes[regime_col]
            
            # Count transitions
            transition_counts = pd.crosstab(prev_regimes, curr_regimes, normalize='index')
            
            # Map to last transition probability
            df['regime_transition_prob'] = df[regime_col].map(
                transition_counts.max(axis=1).to_dict()
            ).fillna(0.5)
        
        return df
