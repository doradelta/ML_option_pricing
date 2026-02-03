"""
Price Action Features

Technical indicators and price-based features for directional strategy prediction.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass


@dataclass
class PriceActionConfig:
    """Configuration for price action features."""
    sma_periods: List[int] = None
    ema_periods: List[int] = None
    rsi_period: int = 14
    macd_params: Tuple[int, int, int] = (12, 26, 9)
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    
    def __post_init__(self):
        if self.sma_periods is None:
            self.sma_periods = [10, 20, 50, 200]
        if self.ema_periods is None:
            self.ema_periods = [9, 12, 26, 50]


class PriceActionFeatures:
    """Computes price action and technical indicator features."""
    
    def __init__(self, config: PriceActionConfig = None):
        """
        Initialize PriceActionFeatures.
        
        Args:
            config: PriceActionConfig object
        """
        self.config = config or PriceActionConfig()
    
    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all price action features.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            DataFrame with all features
        """
        df = df.copy()
        
        # Moving averages
        df = self.compute_moving_averages(df)
        df = self.compute_ma_features(df)
        
        # Momentum indicators
        df = self.compute_rsi(df)
        df = self.compute_macd(df)
        df = self.compute_stochastic(df)
        df = self.compute_williams_r(df)
        df = self.compute_roc(df)
        df = self.compute_momentum(df)
        
        # Volatility indicators
        df = self.compute_bollinger_bands(df)
        df = self.compute_atr(df)
        df = self.compute_keltner_channels(df)
        
        # Trend indicators
        df = self.compute_adx(df)
        df = self.compute_cci(df)
        
        # Volume indicators
        df = self.compute_volume_features(df)
        df = self.compute_obv(df)
        df = self.compute_vwap(df)
        
        # Price patterns
        df = self.compute_candlestick_features(df)
        df = self.compute_support_resistance(df)
        
        # Returns and momentum
        df = self.compute_returns(df)
        
        return df
    
    # =========================================================================
    # Moving Averages
    # =========================================================================
    
    def compute_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute simple and exponential moving averages."""
        df = df.copy()
        
        # Simple Moving Averages
        for period in self.config.sma_periods:
            df[f'sma_{period}'] = df['close'].rolling(period).mean()
        
        # Exponential Moving Averages
        for period in self.config.ema_periods:
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        
        return df
    
    def compute_ma_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute moving average derived features."""
        df = df.copy()
        
        # Price vs MA (trend following)
        for col in df.columns:
            if col.startswith(('sma_', 'ema_')):
                period = col.split('_')[1]
                df[f'price_vs_{col}'] = (df['close'] / df[col] - 1) * 100
                df[f'above_{col}'] = (df['close'] > df[col]).astype(int)
        
        # MA crossovers
        if 'sma_50' in df.columns and 'sma_200' in df.columns:
            df['golden_cross'] = (
                (df['sma_50'] > df['sma_200']) & 
                (df['sma_50'].shift(1) <= df['sma_200'].shift(1))
            ).astype(int)
            df['death_cross'] = (
                (df['sma_50'] < df['sma_200']) & 
                (df['sma_50'].shift(1) >= df['sma_200'].shift(1))
            ).astype(int)
            df['sma_50_200_spread'] = (df['sma_50'] / df['sma_200'] - 1) * 100
        
        if 'ema_12' in df.columns and 'ema_26' in df.columns:
            df['ema_12_26_spread'] = (df['ema_12'] / df['ema_26'] - 1) * 100
        
        # MA slope (trend strength)
        for period in [20, 50]:
            sma_col = f'sma_{period}'
            if sma_col in df.columns:
                df[f'{sma_col}_slope'] = df[sma_col].diff(5) / df[sma_col].shift(5) * 100
        
        return df
    
    # =========================================================================
    # Momentum Indicators
    # =========================================================================
    
    def compute_rsi(self, df: pd.DataFrame, periods: List[int] = None) -> pd.DataFrame:
        """Compute Relative Strength Index."""
        df = df.copy()
        
        if periods is None:
            periods = [self.config.rsi_period, 7, 21]
        
        delta = df['close'].diff()
        
        for period in periods:
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            
            rs = gain / loss
            df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
            
            # RSI zones
            df[f'rsi_{period}_oversold'] = (df[f'rsi_{period}'] < 30).astype(int)
            df[f'rsi_{period}_overbought'] = (df[f'rsi_{period}'] > 70).astype(int)
        
        # RSI divergence features
        if f'rsi_{self.config.rsi_period}' in df.columns:
            rsi_col = f'rsi_{self.config.rsi_period}'
            
            # Price making new high but RSI not (bearish divergence)
            price_new_high = df['close'] >= df['close'].rolling(20).max()
            rsi_lower = df[rsi_col] < df[rsi_col].shift(1).rolling(20).max()
            df['rsi_bearish_divergence'] = (price_new_high & rsi_lower).astype(int)
            
            # Price making new low but RSI not (bullish divergence)
            price_new_low = df['close'] <= df['close'].rolling(20).min()
            rsi_higher = df[rsi_col] > df[rsi_col].shift(1).rolling(20).min()
            df['rsi_bullish_divergence'] = (price_new_low & rsi_higher).astype(int)
        
        return df
    
    def compute_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute MACD indicator."""
        df = df.copy()
        
        fast, slow, signal = self.config.macd_params
        
        ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
        
        df['macd'] = ema_fast - ema_slow
        df['macd_signal'] = df['macd'].ewm(span=signal, adjust=False).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # MACD features
        df['macd_above_signal'] = (df['macd'] > df['macd_signal']).astype(int)
        df['macd_positive'] = (df['macd'] > 0).astype(int)
        df['macd_histogram_positive'] = (df['macd_histogram'] > 0).astype(int)
        
        # MACD crossovers
        df['macd_bullish_cross'] = (
            (df['macd'] > df['macd_signal']) & 
            (df['macd'].shift(1) <= df['macd_signal'].shift(1))
        ).astype(int)
        df['macd_bearish_cross'] = (
            (df['macd'] < df['macd_signal']) & 
            (df['macd'].shift(1) >= df['macd_signal'].shift(1))
        ).astype(int)
        
        # MACD momentum
        df['macd_momentum'] = df['macd_histogram'].diff()
        
        return df
    
    def compute_stochastic(
        self, 
        df: pd.DataFrame, 
        k_period: int = 14, 
        d_period: int = 3
    ) -> pd.DataFrame:
        """Compute Stochastic Oscillator."""
        df = df.copy()
        
        lowest_low = df['low'].rolling(k_period).min()
        highest_high = df['high'].rolling(k_period).max()
        
        df['stoch_k'] = ((df['close'] - lowest_low) / (highest_high - lowest_low)) * 100
        df['stoch_d'] = df['stoch_k'].rolling(d_period).mean()
        
        # Stochastic features
        df['stoch_oversold'] = (df['stoch_k'] < 20).astype(int)
        df['stoch_overbought'] = (df['stoch_k'] > 80).astype(int)
        df['stoch_k_above_d'] = (df['stoch_k'] > df['stoch_d']).astype(int)
        
        return df
    
    def compute_williams_r(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Compute Williams %R."""
        df = df.copy()
        
        highest_high = df['high'].rolling(period).max()
        lowest_low = df['low'].rolling(period).min()
        
        df['williams_r'] = ((highest_high - df['close']) / (highest_high - lowest_low)) * -100
        
        df['williams_oversold'] = (df['williams_r'] < -80).astype(int)
        df['williams_overbought'] = (df['williams_r'] > -20).astype(int)
        
        return df
    
    def compute_roc(self, df: pd.DataFrame, periods: List[int] = None) -> pd.DataFrame:
        """Compute Rate of Change."""
        df = df.copy()
        
        if periods is None:
            periods = [5, 10, 21]
        
        for period in periods:
            df[f'roc_{period}'] = (df['close'] / df['close'].shift(period) - 1) * 100
        
        return df
    
    def compute_momentum(self, df: pd.DataFrame, periods: List[int] = None) -> pd.DataFrame:
        """Compute momentum indicator."""
        df = df.copy()
        
        if periods is None:
            periods = [5, 10, 21]
        
        for period in periods:
            df[f'momentum_{period}'] = df['close'] - df['close'].shift(period)
            df[f'momentum_{period}_pct'] = df['close'].pct_change(period) * 100
        
        return df
    
    # =========================================================================
    # Volatility Indicators
    # =========================================================================
    
    def compute_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Bollinger Bands."""
        df = df.copy()
        
        period = self.config.bb_period
        std_dev = self.config.bb_std
        
        df['bb_middle'] = df['close'].rolling(period).mean()
        bb_std = df['close'].rolling(period).std()
        
        df['bb_upper'] = df['bb_middle'] + std_dev * bb_std
        df['bb_lower'] = df['bb_middle'] - std_dev * bb_std
        
        # Band width (volatility measure)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle'] * 100
        
        # %B (position within bands)
        df['bb_pct_b'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Band features
        df['above_bb_upper'] = (df['close'] > df['bb_upper']).astype(int)
        df['below_bb_lower'] = (df['close'] < df['bb_lower']).astype(int)
        df['bb_squeeze'] = (df['bb_width'] < df['bb_width'].rolling(50).quantile(0.2)).astype(int)
        
        return df
    
    def compute_atr(self, df: pd.DataFrame, periods: List[int] = None) -> pd.DataFrame:
        """Compute Average True Range."""
        df = df.copy()
        
        if periods is None:
            periods = [self.config.atr_period, 7, 21]
        
        # True Range components
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift(1))
        low_close = np.abs(df['low'] - df['close'].shift(1))
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['true_range'] = true_range
        
        for period in periods:
            df[f'atr_{period}'] = true_range.rolling(period).mean()
            df[f'atr_{period}_pct'] = df[f'atr_{period}'] / df['close'] * 100
        
        # ATR-based features
        atr_col = f'atr_{self.config.atr_period}'
        if atr_col in df.columns:
            df['atr_expansion'] = (df[atr_col] > df[atr_col].shift(5)).astype(int)
            df['atr_percentile'] = df[atr_col].rolling(50).apply(
                lambda x: (x.iloc[-1] > x[:-1]).mean() * 100 if len(x) > 1 else 50
            )
        
        return df
    
    def compute_keltner_channels(
        self, 
        df: pd.DataFrame, 
        ema_period: int = 20, 
        atr_mult: float = 2.0
    ) -> pd.DataFrame:
        """Compute Keltner Channels."""
        df = df.copy()
        
        df['kc_middle'] = df['close'].ewm(span=ema_period, adjust=False).mean()
        
        atr_col = f'atr_{self.config.atr_period}'
        if atr_col not in df.columns:
            df = self.compute_atr(df)
        
        df['kc_upper'] = df['kc_middle'] + atr_mult * df[atr_col]
        df['kc_lower'] = df['kc_middle'] - atr_mult * df[atr_col]
        
        df['kc_width'] = (df['kc_upper'] - df['kc_lower']) / df['kc_middle'] * 100
        df['above_kc_upper'] = (df['close'] > df['kc_upper']).astype(int)
        df['below_kc_lower'] = (df['close'] < df['kc_lower']).astype(int)
        
        return df
    
    # =========================================================================
    # Trend Indicators
    # =========================================================================
    
    def compute_adx(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Compute Average Directional Index."""
        df = df.copy()
        
        # Directional Movement
        up_move = df['high'] - df['high'].shift(1)
        down_move = df['low'].shift(1) - df['low']
        
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        
        # True Range
        atr_col = f'atr_{period}'
        if atr_col not in df.columns:
            df = self.compute_atr(df, [period])
        
        # Smoothed DM
        plus_di = 100 * pd.Series(plus_dm).ewm(span=period, adjust=False).mean() / df[atr_col]
        minus_di = 100 * pd.Series(minus_dm).ewm(span=period, adjust=False).mean() / df[atr_col]
        
        df['plus_di'] = plus_di
        df['minus_di'] = minus_di
        
        # ADX
        dx = np.abs(plus_di - minus_di) / (plus_di + minus_di) * 100
        df['adx'] = dx.ewm(span=period, adjust=False).mean()
        
        # ADX features
        df['strong_trend'] = (df['adx'] > 25).astype(int)
        df['weak_trend'] = (df['adx'] < 20).astype(int)
        df['plus_di_above'] = (df['plus_di'] > df['minus_di']).astype(int)
        
        return df
    
    def compute_cci(self, df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
        """Compute Commodity Channel Index."""
        df = df.copy()
        
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        sma_tp = typical_price.rolling(period).mean()
        mean_dev = typical_price.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean())
        
        df['cci'] = (typical_price - sma_tp) / (0.015 * mean_dev)
        
        df['cci_overbought'] = (df['cci'] > 100).astype(int)
        df['cci_oversold'] = (df['cci'] < -100).astype(int)
        
        return df
    
    # =========================================================================
    # Volume Indicators
    # =========================================================================
    
    def compute_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute volume-based features."""
        df = df.copy()
        
        # Volume SMAs
        for period in [5, 10, 20, 50]:
            df[f'volume_sma_{period}'] = df['volume'].rolling(period).mean()
        
        # Volume ratio
        if 'volume_sma_20' in df.columns:
            df['volume_ratio'] = df['volume'] / df['volume_sma_20']
        
        # High volume day
        df['high_volume'] = (df['volume'] > df['volume'].rolling(20).quantile(0.8)).astype(int)
        
        # Volume trend
        df['volume_trend'] = df['volume'].rolling(5).mean() / df['volume'].rolling(20).mean()
        
        # Price-volume correlation
        df['price_volume_corr'] = df['close'].pct_change().rolling(20).corr(df['volume'].pct_change())
        
        return df
    
    def compute_obv(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute On-Balance Volume."""
        df = df.copy()
        
        obv_direction = np.where(df['close'] > df['close'].shift(1), 1,
                        np.where(df['close'] < df['close'].shift(1), -1, 0))
        
        df['obv'] = (obv_direction * df['volume']).cumsum()
        df['obv_sma_20'] = df['obv'].rolling(20).mean()
        df['obv_trend'] = (df['obv'] > df['obv_sma_20']).astype(int)
        
        return df
    
    def compute_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Volume Weighted Average Price."""
        df = df.copy()
        
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        
        # Daily VWAP (approximation for daily bars)
        df['vwap'] = (typical_price * df['volume']).rolling(20).sum() / df['volume'].rolling(20).sum()
        
        df['price_vs_vwap'] = (df['close'] / df['vwap'] - 1) * 100
        df['above_vwap'] = (df['close'] > df['vwap']).astype(int)
        
        return df
    
    # =========================================================================
    # Candlestick Features
    # =========================================================================
    
    def compute_candlestick_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute candlestick-based features."""
        df = df.copy()
        
        # Basic candle metrics
        df['body'] = df['close'] - df['open']
        df['body_abs'] = np.abs(df['body'])
        df['upper_wick'] = df['high'] - np.maximum(df['open'], df['close'])
        df['lower_wick'] = np.minimum(df['open'], df['close']) - df['low']
        df['range'] = df['high'] - df['low']
        
        # Relative sizes
        df['body_pct'] = df['body_abs'] / df['range']
        df['upper_wick_pct'] = df['upper_wick'] / df['range']
        df['lower_wick_pct'] = df['lower_wick'] / df['range']
        
        # Candle type
        df['bullish_candle'] = (df['close'] > df['open']).astype(int)
        df['doji'] = (df['body_abs'] / df['range'] < 0.1).astype(int)
        df['hammer'] = ((df['lower_wick'] > 2 * df['body_abs']) & (df['upper_wick'] < df['body_abs'])).astype(int)
        df['shooting_star'] = ((df['upper_wick'] > 2 * df['body_abs']) & (df['lower_wick'] < df['body_abs'])).astype(int)
        
        # Consecutive candles
        df['consecutive_green'] = df['bullish_candle'].rolling(3).sum()
        df['consecutive_red'] = (1 - df['bullish_candle']).rolling(3).sum()
        
        return df
    
    def compute_support_resistance(self, df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
        """Compute support/resistance proximity features."""
        df = df.copy()
        
        # Recent highs and lows
        df['recent_high'] = df['high'].rolling(lookback).max()
        df['recent_low'] = df['low'].rolling(lookback).min()
        
        # Distance from S/R levels
        df['dist_to_resistance'] = (df['recent_high'] / df['close'] - 1) * 100
        df['dist_to_support'] = (1 - df['recent_low'] / df['close']) * 100
        
        # At key levels
        df['near_resistance'] = (df['dist_to_resistance'] < 1).astype(int)
        df['near_support'] = (df['dist_to_support'] < 1).astype(int)
        
        # New highs/lows
        df['new_high'] = (df['high'] >= df['recent_high']).astype(int)
        df['new_low'] = (df['low'] <= df['recent_low']).astype(int)
        
        return df
    
    def compute_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute return features at various horizons."""
        df = df.copy()
        
        periods = [1, 2, 3, 5, 10, 21, 63]
        
        for period in periods:
            df[f'return_{period}d'] = df['close'].pct_change(period) * 100
        
        # Forward returns (targets)
        for period in [5, 10, 21]:
            df[f'forward_return_{period}d'] = df['close'].pct_change(period).shift(-period) * 100
        
        # Return volatility
        df['return_vol_5d'] = df['return_1d'].rolling(5).std()
        df['return_vol_21d'] = df['return_1d'].rolling(21).std()
        
        # Sharpe-like ratio
        df['risk_adj_return_21d'] = df['return_21d'] / (df['return_vol_21d'] * np.sqrt(21) + 0.001)
        
        return df
