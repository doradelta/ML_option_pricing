"""
Volatility Features

Comprehensive volatility feature engineering including:
- Historical volatility at multiple windows
- IV rank and IV percentile
- Term structure slope
- Volatility skew metrics
- Volatility cone features
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class VolatilityConfig:
    """Configuration for volatility feature computation."""
    hv_windows: List[int] = None
    iv_lookback: int = 252  # 1 year for IV rank/percentile
    annualization_factor: float = 252.0  # Trading days per year
    
    def __post_init__(self):
        if self.hv_windows is None:
            self.hv_windows = [5, 10, 21, 63]  # 1 week, 2 weeks, 1 month, 3 months


class VolatilityFeatures:
    """Computes volatility-related features for options trading."""
    
    def __init__(self, config: VolatilityConfig = None):
        """
        Initialize VolatilityFeatures.
        
        Args:
            config: VolatilityConfig object
        """
        self.config = config or VolatilityConfig()
    
    def compute_all(
        self,
        price_df: pd.DataFrame,
        iv_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Compute all volatility features.
        
        Args:
            price_df: DataFrame with OHLCV data
            iv_df: DataFrame with implied volatility data
        
        Returns:
            DataFrame with all volatility features
        """
        df = price_df.copy()
        
        # Historical volatility features
        df = self.compute_historical_volatility(df)
        df = self.compute_parkinson_volatility(df)
        df = self.compute_garman_klass_volatility(df)
        df = self.compute_yang_zhang_volatility(df)
        
        # Volatility ratios and spreads
        df = self.compute_volatility_ratios(df)
        
        # Volatility trend features
        df = self.compute_volatility_momentum(df)
        
        # IV-based features if IV data available
        if iv_df is not None:
            df = self.compute_iv_features(df, iv_df)
        
        return df
    
    def compute_historical_volatility(
        self,
        df: pd.DataFrame,
        price_col: str = 'close'
    ) -> pd.DataFrame:
        """
        Compute close-to-close historical volatility at multiple windows.
        
        Args:
            df: Price DataFrame
            price_col: Column name for prices
        
        Returns:
            DataFrame with HV columns added
        """
        df = df.copy()
        
        # Log returns
        df['log_return'] = np.log(df[price_col] / df[price_col].shift(1))
        
        annualize = np.sqrt(self.config.annualization_factor)
        
        for window in self.config.hv_windows:
            df[f'hv_{window}d'] = df['log_return'].rolling(window).std() * annualize
            
            # Also compute HV percentile
            df[f'hv_{window}d_pct'] = df[f'hv_{window}d'].rolling(
                self.config.iv_lookback
            ).apply(lambda x: (x.iloc[-1] > x[:-1]).mean() * 100 if len(x) > 1 else 50)
        
        return df
    
    def compute_parkinson_volatility(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute Parkinson volatility using high-low range.
        
        More efficient than close-to-close when drift is zero.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            DataFrame with Parkinson volatility columns
        """
        df = df.copy()
        
        log_hl_sq = np.log(df['high'] / df['low']) ** 2
        factor = 1 / (4 * np.log(2))
        
        annualize = np.sqrt(self.config.annualization_factor)
        
        for window in self.config.hv_windows:
            parkinson_var = factor * log_hl_sq.rolling(window).mean()
            df[f'parkinson_vol_{window}d'] = np.sqrt(parkinson_var) * annualize
        
        return df
    
    def compute_garman_klass_volatility(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute Garman-Klass volatility.
        
        Uses OHLC prices for more efficient estimation.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            DataFrame with GK volatility columns
        """
        df = df.copy()
        
        log_hl_sq = np.log(df['high'] / df['low']) ** 2
        log_co_sq = np.log(df['close'] / df['open']) ** 2
        
        gk_var = 0.5 * log_hl_sq - (2 * np.log(2) - 1) * log_co_sq
        
        annualize = np.sqrt(self.config.annualization_factor)
        
        for window in self.config.hv_windows:
            df[f'gk_vol_{window}d'] = np.sqrt(gk_var.rolling(window).mean()) * annualize
        
        return df
    
    def compute_yang_zhang_volatility(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute Yang-Zhang volatility.
        
        Accounts for overnight jumps and opening gaps.
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            DataFrame with YZ volatility columns
        """
        df = df.copy()
        
        # Overnight return
        log_oc = np.log(df['open'] / df['close'].shift(1))
        
        # Open-to-close return
        log_co = np.log(df['close'] / df['open'])
        
        # Rogers-Satchell component
        log_ho = np.log(df['high'] / df['open'])
        log_lo = np.log(df['low'] / df['open'])
        log_hc = np.log(df['high'] / df['close'])
        log_lc = np.log(df['low'] / df['close'])
        
        rs = log_ho * log_hc + log_lo * log_lc
        
        annualize = np.sqrt(self.config.annualization_factor)
        
        for window in self.config.hv_windows:
            # Overnight variance
            overnight_var = log_oc.rolling(window).var()
            
            # Open-to-close variance
            oc_var = log_co.rolling(window).var()
            
            # Rogers-Satchell variance
            rs_var = rs.rolling(window).mean()
            
            # Yang-Zhang weights
            k = 0.34 / (1.34 + (window + 1) / (window - 1))
            
            yz_var = overnight_var + k * oc_var + (1 - k) * rs_var
            df[f'yz_vol_{window}d'] = np.sqrt(yz_var) * annualize
        
        return df
    
    def compute_volatility_ratios(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute volatility ratios and spreads between different windows.
        
        Args:
            df: DataFrame with volatility columns
        
        Returns:
            DataFrame with ratio columns added
        """
        df = df.copy()
        
        # Short-term vs long-term ratios (volatility mean reversion signals)
        if 'hv_5d' in df.columns and 'hv_21d' in df.columns:
            df['hv_5_21_ratio'] = df['hv_5d'] / df['hv_21d']
        
        if 'hv_10d' in df.columns and 'hv_63d' in df.columns:
            df['hv_10_63_ratio'] = df['hv_10d'] / df['hv_63d']
        
        if 'hv_21d' in df.columns and 'hv_63d' in df.columns:
            df['hv_21_63_ratio'] = df['hv_21d'] / df['hv_63d']
        
        # Volatility spreads
        if 'hv_5d' in df.columns and 'hv_21d' in df.columns:
            df['hv_5_21_spread'] = df['hv_5d'] - df['hv_21d']
        
        # GK vs close-to-close (efficiency ratio)
        for window in self.config.hv_windows:
            hv_col = f'hv_{window}d'
            gk_col = f'gk_vol_{window}d'
            if hv_col in df.columns and gk_col in df.columns:
                df[f'vol_efficiency_{window}d'] = df[gk_col] / df[hv_col]
        
        return df
    
    def compute_volatility_momentum(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute volatility momentum and trend features.
        
        Args:
            df: DataFrame with volatility columns
        
        Returns:
            DataFrame with momentum features
        """
        df = df.copy()
        
        # Volatility changes
        for window in self.config.hv_windows:
            hv_col = f'hv_{window}d'
            if hv_col in df.columns:
                # Volatility change over last 5 days
                df[f'{hv_col}_change_5d'] = df[hv_col] - df[hv_col].shift(5)
                df[f'{hv_col}_change_pct_5d'] = df[hv_col].pct_change(5) * 100
                
                # Volatility trend (slope)
                df[f'{hv_col}_trend'] = df[hv_col].rolling(10).apply(
                    lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0
                )
                
                # Volatility acceleration
                df[f'{hv_col}_accel'] = df[f'{hv_col}_change_5d'].diff()
        
        return df
    
    def compute_iv_features(
        self,
        df: pd.DataFrame,
        iv_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute implied volatility features.
        
        Args:
            df: Price DataFrame
            iv_df: IV DataFrame with timestamp and implied_volatility columns
        
        Returns:
            DataFrame with IV features added
        """
        df = df.copy()
        
        # Merge IV data
        if 'timestamp' in iv_df.columns:
            iv_series = iv_df.groupby('timestamp')['implied_volatility'].mean()
            df['atm_iv'] = df['timestamp'].map(iv_series) if 'timestamp' in df.columns else np.nan
        elif 'implied_volatility' in iv_df.columns:
            df['atm_iv'] = iv_df['implied_volatility'].values[:len(df)]
        else:
            return df
        
        # IV Rank (where current IV falls in 52-week range)
        lookback = self.config.iv_lookback
        df['iv_52w_high'] = df['atm_iv'].rolling(lookback).max()
        df['iv_52w_low'] = df['atm_iv'].rolling(lookback).min()
        
        df['iv_rank'] = (
            (df['atm_iv'] - df['iv_52w_low']) / 
            (df['iv_52w_high'] - df['iv_52w_low'])
        ) * 100
        
        # IV Percentile (what % of observations were lower)
        df['iv_percentile'] = df['atm_iv'].rolling(lookback).apply(
            lambda x: (x.iloc[-1] > x[:-1]).mean() * 100 if len(x) > 1 else 50
        )
        
        # IV vs HV spread (volatility risk premium)
        for window in [21, 63]:
            hv_col = f'hv_{window}d'
            if hv_col in df.columns:
                df[f'iv_hv_spread_{window}d'] = df['atm_iv'] - df[hv_col]
                df[f'iv_hv_ratio_{window}d'] = df['atm_iv'] / df[hv_col]
        
        # IV momentum
        df['iv_change_5d'] = df['atm_iv'] - df['atm_iv'].shift(5)
        df['iv_change_pct_5d'] = df['atm_iv'].pct_change(5) * 100
        
        return df
    
    def compute_iv_term_structure(
        self,
        iv_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute IV term structure features.
        
        Args:
            iv_df: DataFrame with expirations and IVs
        
        Returns:
            DataFrame with term structure features
        """
        if iv_df.empty or 'days_to_expiry' not in iv_df.columns:
            return pd.DataFrame()
        
        # Group by timestamp
        results = []
        
        for ts, group in iv_df.groupby('timestamp') if 'timestamp' in iv_df.columns else [(None, iv_df)]:
            # Sort by expiry
            group = group.sort_values('days_to_expiry')
            
            # Get front and back month IVs
            if len(group) >= 2:
                front_iv = group[group['days_to_expiry'] <= 30]['implied_volatility'].mean()
                back_iv = group[group['days_to_expiry'] >= 60]['implied_volatility'].mean()
                
                results.append({
                    'timestamp': ts,
                    'front_month_iv': front_iv,
                    'back_month_iv': back_iv,
                    'term_structure_slope': back_iv - front_iv,
                    'term_structure_ratio': back_iv / front_iv if front_iv > 0 else np.nan,
                    'in_contango': int(back_iv > front_iv)
                })
        
        return pd.DataFrame(results)
    
    def compute_iv_skew(
        self,
        iv_df: pd.DataFrame,
        spot_price: float
    ) -> pd.DataFrame:
        """
        Compute IV skew features.
        
        Args:
            iv_df: DataFrame with strikes and IVs
            spot_price: Current spot price
        
        Returns:
            DataFrame with skew features
        """
        if iv_df.empty or 'strike' not in iv_df.columns:
            return pd.DataFrame()
        
        df = iv_df.copy()
        df['moneyness'] = df['strike'] / spot_price
        
        results = []
        
        # Group by expiry
        for exp, group in df.groupby('days_to_expiry') if 'days_to_expiry' in df.columns else [(30, df)]:
            # Find 25-delta equivalent strikes (approximately 5% OTM)
            put_25d = group[group['moneyness'].between(0.93, 0.97)]
            call_25d = group[group['moneyness'].between(1.03, 1.07)]
            atm = group[group['moneyness'].between(0.98, 1.02)]
            
            if not put_25d.empty and not call_25d.empty:
                put_iv = put_25d['implied_volatility'].mean()
                call_iv = call_25d['implied_volatility'].mean()
                atm_iv = atm['implied_volatility'].mean() if not atm.empty else (put_iv + call_iv) / 2
                
                # 25-delta skew (put IV - call IV)
                skew_25d = put_iv - call_iv
                
                # Risk reversal (25d call - 25d put)
                risk_reversal = call_iv - put_iv
                
                # Butterfly (wings vs ATM)
                butterfly = (put_iv + call_iv) / 2 - atm_iv
                
                results.append({
                    'days_to_expiry': exp,
                    'skew_25d': skew_25d,
                    'risk_reversal': risk_reversal,
                    'butterfly_25d': butterfly,
                    'put_25d_iv': put_iv,
                    'call_25d_iv': call_iv,
                    'atm_iv': atm_iv
                })
        
        return pd.DataFrame(results)
    
    def compute_volatility_cone(
        self,
        df: pd.DataFrame,
        percentiles: List[int] = None
    ) -> pd.DataFrame:
        """
        Compute volatility cone (historical HV distribution).
        
        Args:
            df: DataFrame with historical volatility
            percentiles: List of percentiles to compute
        
        Returns:
            DataFrame with volatility cone levels
        """
        if percentiles is None:
            percentiles = [10, 25, 50, 75, 90]
        
        cone_data = []
        
        for window in self.config.hv_windows:
            hv_col = f'hv_{window}d'
            if hv_col not in df.columns:
                continue
            
            hv_series = df[hv_col].dropna()
            
            cone_entry = {'window': window}
            for p in percentiles:
                cone_entry[f'p{p}'] = np.percentile(hv_series, p)
            
            cone_entry['current'] = hv_series.iloc[-1] if len(hv_series) > 0 else np.nan
            cone_entry['current_percentile'] = (
                (hv_series.iloc[-1] > hv_series).mean() * 100 
                if len(hv_series) > 1 else 50
            )
            
            cone_data.append(cone_entry)
        
        return pd.DataFrame(cone_data)
    
    def compute_realized_vs_implied_features(
        self,
        df: pd.DataFrame,
        forward_window: int = 21
    ) -> pd.DataFrame:
        """
        Compute forward-looking realized vs implied volatility features.
        
        These are TARGET variables for volatility strategy prediction.
        
        Args:
            df: DataFrame with both HV and IV
            forward_window: Days to compute forward realized vol
        
        Returns:
            DataFrame with RV vs IV features
        """
        df = df.copy()
        
        # Forward realized volatility (this is what we're trying to predict)
        if 'log_return' in df.columns:
            df['forward_rv'] = df['log_return'].shift(-forward_window).rolling(forward_window).std() * np.sqrt(252)
        
        # IV at trade entry
        if 'atm_iv' in df.columns:
            # IV - Forward RV spread (positive = IV overstated = short vol profitable)
            if 'forward_rv' in df.columns:
                df['iv_rv_spread'] = df['atm_iv'] - df['forward_rv']
                
                # Binary target: was short vol profitable?
                df['short_vol_profitable'] = (df['iv_rv_spread'] > 0).astype(int)
                
                # Magnitude of vol risk premium
                df['vol_risk_premium_realized'] = df['iv_rv_spread'] / df['atm_iv'] * 100
        
        return df
