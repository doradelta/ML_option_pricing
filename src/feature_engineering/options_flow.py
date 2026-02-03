"""
Options Flow Features

Features derived from options market activity:
- Put/Call ratios
- Gamma Exposure (GEX)
- Delta exposure
- Unusual options activity
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Dict
from dataclasses import dataclass


@dataclass
class OptionsFlowConfig:
    """Configuration for options flow features."""
    gex_normalization: str = 'dollar'  # 'dollar' or 'contracts'
    put_call_windows: List[int] = None
    unusual_volume_threshold: float = 2.0  # Multiple of avg volume
    
    def __post_init__(self):
        if self.put_call_windows is None:
            self.put_call_windows = [1, 5, 10, 21]


class OptionsFlowFeatures:
    """Computes features from options market activity."""
    
    def __init__(self, config: OptionsFlowConfig = None):
        """
        Initialize OptionsFlowFeatures.
        
        Args:
            config: OptionsFlowConfig object
        """
        self.config = config or OptionsFlowConfig()
    
    def compute_all(
        self,
        options_df: pd.DataFrame,
        spot_price: float
    ) -> pd.DataFrame:
        """
        Compute all options flow features.
        
        Args:
            options_df: Options chain DataFrame
            spot_price: Current underlying price
        
        Returns:
            DataFrame with all features
        """
        df = options_df.copy()
        
        # Put/Call ratios
        pc_features = self.compute_put_call_ratios(df)
        
        # Gamma exposure
        gex_features = self.compute_gamma_exposure(df, spot_price)
        
        # Delta exposure
        dex_features = self.compute_delta_exposure(df, spot_price)
        
        # Unusual activity
        uoa_features = self.compute_unusual_activity(df)
        
        # Open interest features
        oi_features = self.compute_open_interest_features(df, spot_price)
        
        # Combine all features
        all_features = pd.concat([
            pc_features, 
            gex_features, 
            dex_features,
            uoa_features,
            oi_features
        ], axis=1)
        
        return all_features
    
    def compute_put_call_ratios(
        self,
        options_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute put/call ratios based on volume and open interest.
        
        Args:
            options_df: Options chain DataFrame
        
        Returns:
            DataFrame with put/call ratio features
        """
        if options_df.empty:
            return pd.DataFrame()
        
        results = {}
        
        # Separate puts and calls
        calls = options_df[options_df['option_type'] == 'C']
        puts = options_df[options_df['option_type'] == 'P']
        
        # Volume-based P/C ratio
        call_volume = calls['volume'].sum() if 'volume' in calls.columns else 0
        put_volume = puts['volume'].sum() if 'volume' in puts.columns else 0
        
        if call_volume > 0:
            results['pc_ratio_volume'] = put_volume / call_volume
        else:
            results['pc_ratio_volume'] = np.nan
        
        # Open interest-based P/C ratio
        call_oi = calls['open_interest'].sum() if 'open_interest' in calls.columns else 0
        put_oi = puts['open_interest'].sum() if 'open_interest' in puts.columns else 0
        
        if call_oi > 0:
            results['pc_ratio_oi'] = put_oi / call_oi
        else:
            results['pc_ratio_oi'] = np.nan
        
        # Dollar volume P/C ratio
        if 'last' in options_df.columns:
            call_dollar = (calls['volume'] * calls['last'] * 100).sum()
            put_dollar = (puts['volume'] * puts['last'] * 100).sum()
            
            if call_dollar > 0:
                results['pc_ratio_dollar'] = put_dollar / call_dollar
            else:
                results['pc_ratio_dollar'] = np.nan
        
        # P/C ratio interpretations
        results['extreme_put_buying'] = int(results.get('pc_ratio_volume', 0) > 1.5)
        results['extreme_call_buying'] = int(results.get('pc_ratio_volume', 0) < 0.5)
        
        # Total volumes
        results['total_call_volume'] = call_volume
        results['total_put_volume'] = put_volume
        results['total_options_volume'] = call_volume + put_volume
        
        return pd.DataFrame([results])
    
    def compute_gamma_exposure(
        self,
        options_df: pd.DataFrame,
        spot_price: float,
        contract_multiplier: int = 100
    ) -> pd.DataFrame:
        """
        Compute Gamma Exposure (GEX) across all strikes.
        
        GEX indicates potential for market maker hedging activity.
        
        Args:
            options_df: Options chain DataFrame with gamma
            spot_price: Current underlying price
            contract_multiplier: Options contract multiplier (usually 100)
        
        Returns:
            DataFrame with GEX features
        """
        if options_df.empty or 'gamma' not in options_df.columns:
            return pd.DataFrame()
        
        df = options_df.copy()
        
        results = {}
        
        # Calculate GEX for each option
        # GEX = Gamma * OI * Spot^2 * ContractMultiplier * 0.01
        # Sign: Calls positive (MM is short), Puts negative (MM is short)
        
        calls = df[df['option_type'] == 'C'].copy()
        puts = df[df['option_type'] == 'P'].copy()
        
        if 'open_interest' in df.columns:
            calls['gex'] = (
                calls['gamma'] * calls['open_interest'] * 
                (spot_price ** 2) * contract_multiplier * 0.01
            )
            # Puts have negative GEX (MM hedges by selling)
            puts['gex'] = (
                -puts['gamma'] * puts['open_interest'] * 
                (spot_price ** 2) * contract_multiplier * 0.01
            )
            
            # Total GEX
            results['total_gex'] = calls['gex'].sum() + puts['gex'].sum()
            results['call_gex'] = calls['gex'].sum()
            results['put_gex'] = puts['gex'].sum()
            
            # Net GEX direction
            results['gex_positive'] = int(results['total_gex'] > 0)
            
            # GEX at specific levels
            atm_range = (spot_price * 0.98, spot_price * 1.02)
            atm_calls = calls[(calls['strike'] >= atm_range[0]) & (calls['strike'] <= atm_range[1])]
            atm_puts = puts[(puts['strike'] >= atm_range[0]) & (puts['strike'] <= atm_range[1])]
            results['atm_gex'] = atm_calls['gex'].sum() + atm_puts['gex'].sum()
            
            # GEX by strike (for identifying key levels)
            all_gex = pd.concat([calls[['strike', 'gex']], puts[['strike', 'gex']]])
            strike_gex = all_gex.groupby('strike')['gex'].sum()
            
            if len(strike_gex) > 0:
                # Max gamma strike (potential pin level)
                results['max_gex_strike'] = strike_gex.idxmax()
                results['max_gex_value'] = strike_gex.max()
                
                # Zero gamma strike
                abs_gex = strike_gex.abs()
                results['zero_gex_strike'] = abs_gex.idxmin()
        
        # GEX interpretation
        if 'total_gex' in results:
            # High positive GEX = dealers long gamma = price pinning
            # High negative GEX = dealers short gamma = potential volatility
            results['high_positive_gex'] = int(results['total_gex'] > 0 and abs(results['total_gex']) > 1e9)
            results['high_negative_gex'] = int(results['total_gex'] < 0 and abs(results['total_gex']) > 1e9)
        
        return pd.DataFrame([results])
    
    def compute_delta_exposure(
        self,
        options_df: pd.DataFrame,
        spot_price: float,
        contract_multiplier: int = 100
    ) -> pd.DataFrame:
        """
        Compute Delta Exposure (DEX) across all strikes.
        
        Args:
            options_df: Options chain DataFrame with delta
            spot_price: Current underlying price
            contract_multiplier: Options contract multiplier
        
        Returns:
            DataFrame with DEX features
        """
        if options_df.empty or 'delta' not in options_df.columns:
            return pd.DataFrame()
        
        df = options_df.copy()
        results = {}
        
        calls = df[df['option_type'] == 'C'].copy()
        puts = df[df['option_type'] == 'P'].copy()
        
        if 'open_interest' in df.columns:
            # Calculate DEX
            calls['dex'] = calls['delta'] * calls['open_interest'] * contract_multiplier
            puts['dex'] = puts['delta'] * puts['open_interest'] * contract_multiplier
            
            results['call_dex'] = calls['dex'].sum()
            results['put_dex'] = puts['dex'].sum()
            results['total_dex'] = results['call_dex'] + results['put_dex']
            
            # Net delta direction
            results['net_delta_positive'] = int(results['total_dex'] > 0)
            
            # Delta-weighted average strike
            if calls['dex'].sum() != 0:
                results['call_weighted_strike'] = (calls['strike'] * calls['dex'].abs()).sum() / calls['dex'].abs().sum()
            if puts['dex'].sum() != 0:
                results['put_weighted_strike'] = (puts['strike'] * puts['dex'].abs()).sum() / puts['dex'].abs().sum()
        
        return pd.DataFrame([results])
    
    def compute_unusual_activity(
        self,
        options_df: pd.DataFrame,
        volume_threshold: float = None
    ) -> pd.DataFrame:
        """
        Detect unusual options activity.
        
        Args:
            options_df: Options chain DataFrame
            volume_threshold: Multiple of average volume to flag as unusual
        
        Returns:
            DataFrame with unusual activity features
        """
        if options_df.empty or 'volume' not in options_df.columns:
            return pd.DataFrame()
        
        if volume_threshold is None:
            volume_threshold = self.config.unusual_volume_threshold
        
        df = options_df.copy()
        results = {}
        
        # Calculate volume/OI ratio
        if 'open_interest' in df.columns:
            df['vol_oi_ratio'] = np.where(
                df['open_interest'] > 0,
                df['volume'] / df['open_interest'],
                0
            )
            
            # High volume/OI indicates new positions
            high_vol_oi = df[df['vol_oi_ratio'] > volume_threshold]
            results['high_vol_oi_contracts'] = len(high_vol_oi)
            
            # Separate calls and puts
            results['unusual_call_count'] = len(high_vol_oi[high_vol_oi['option_type'] == 'C'])
            results['unusual_put_count'] = len(high_vol_oi[high_vol_oi['option_type'] == 'P'])
        
        # Large volume contracts
        avg_volume = df['volume'].mean()
        large_volume_mask = df['volume'] > (avg_volume * volume_threshold)
        large_volume = df[large_volume_mask]
        
        results['large_volume_count'] = len(large_volume)
        
        if not large_volume.empty:
            # Dollar value of large trades
            if 'last' in df.columns:
                results['large_trade_dollar_value'] = (large_volume['volume'] * large_volume['last'] * 100).sum()
            
            # Direction bias
            large_calls = large_volume[large_volume['option_type'] == 'C']['volume'].sum()
            large_puts = large_volume[large_volume['option_type'] == 'P']['volume'].sum()
            
            total = large_calls + large_puts
            if total > 0:
                results['large_trade_call_pct'] = large_calls / total * 100
                results['large_trade_put_pct'] = large_puts / total * 100
            
            # Average strike of large trades
            results['large_trade_avg_strike'] = (large_volume['strike'] * large_volume['volume']).sum() / large_volume['volume'].sum()
        
        return pd.DataFrame([results])
    
    def compute_open_interest_features(
        self,
        options_df: pd.DataFrame,
        spot_price: float
    ) -> pd.DataFrame:
        """
        Compute open interest based features.
        
        Args:
            options_df: Options chain DataFrame
            spot_price: Current underlying price
        
        Returns:
            DataFrame with OI features
        """
        if options_df.empty or 'open_interest' not in options_df.columns:
            return pd.DataFrame()
        
        df = options_df.copy()
        results = {}
        
        calls = df[df['option_type'] == 'C']
        puts = df[df['option_type'] == 'P']
        
        # Total OI
        results['total_call_oi'] = calls['open_interest'].sum()
        results['total_put_oi'] = puts['open_interest'].sum()
        results['total_oi'] = results['total_call_oi'] + results['total_put_oi']
        
        # Max pain calculation (strike with maximum OI loss for buyers)
        unique_strikes = df['strike'].unique()
        max_pain_values = []
        
        for strike in unique_strikes:
            # For calls, OI has value if stock < strike (expires worthless)
            call_pain = calls[calls['strike'] <= strike]['open_interest'].sum()
            # For puts, OI has value if stock > strike (expires worthless)
            put_pain = puts[puts['strike'] >= strike]['open_interest'].sum()
            total_pain = call_pain + put_pain
            max_pain_values.append((strike, total_pain))
        
        if max_pain_values:
            max_pain_df = pd.DataFrame(max_pain_values, columns=['strike', 'pain'])
            max_pain_strike = max_pain_df.loc[max_pain_df['pain'].idxmax(), 'strike']
            results['max_pain_strike'] = max_pain_strike
            results['dist_to_max_pain'] = (spot_price / max_pain_strike - 1) * 100
        
        # OI concentration
        if len(unique_strikes) > 0:
            call_oi_by_strike = calls.groupby('strike')['open_interest'].sum()
            put_oi_by_strike = puts.groupby('strike')['open_interest'].sum()
            
            if len(call_oi_by_strike) > 0:
                results['max_call_oi_strike'] = call_oi_by_strike.idxmax()
                results['max_call_oi'] = call_oi_by_strike.max()
            
            if len(put_oi_by_strike) > 0:
                results['max_put_oi_strike'] = put_oi_by_strike.idxmax()
                results['max_put_oi'] = put_oi_by_strike.max()
        
        # OI change (if previous snapshot available)
        if 'prev_open_interest' in df.columns:
            df['oi_change'] = df['open_interest'] - df['prev_open_interest']
            results['net_oi_change'] = df['oi_change'].sum()
            results['call_oi_change'] = calls['oi_change'].sum() if 'oi_change' in calls.columns else 0
            results['put_oi_change'] = puts['oi_change'].sum() if 'oi_change' in puts.columns else 0
        
        return pd.DataFrame([results])
    
    def compute_term_structure_flow(
        self,
        options_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Analyze flow across different expirations.
        
        Args:
            options_df: Options chain DataFrame
        
        Returns:
            DataFrame with term structure flow features
        """
        if options_df.empty or 'days_to_expiry' not in options_df.columns:
            return pd.DataFrame()
        
        df = options_df.copy()
        results = {}
        
        # Categorize by term
        df['term'] = pd.cut(
            df['days_to_expiry'],
            bins=[0, 7, 30, 60, 180, np.inf],
            labels=['weekly', 'monthly', 'quarterly', 'leap', 'long']
        )
        
        # Volume by term
        term_volume = df.groupby('term')['volume'].sum()
        total_volume = df['volume'].sum()
        
        if total_volume > 0:
            for term in ['weekly', 'monthly', 'quarterly', 'leap', 'long']:
                if term in term_volume.index:
                    results[f'{term}_volume_pct'] = term_volume[term] / total_volume * 100
                else:
                    results[f'{term}_volume_pct'] = 0
        
        # Short-term vs long-term ratio
        short_term = df[df['days_to_expiry'] <= 30]['volume'].sum()
        long_term = df[df['days_to_expiry'] > 30]['volume'].sum()
        
        if long_term > 0:
            results['short_long_volume_ratio'] = short_term / long_term
        else:
            results['short_long_volume_ratio'] = np.nan
        
        # Detect term structure roll activity
        # (high volume in front month puts + back month calls = bearish roll)
        
        return pd.DataFrame([results])
    
    def compute_skew_features(
        self,
        options_df: pd.DataFrame,
        spot_price: float
    ) -> pd.DataFrame:
        """
        Compute skew-related flow features.
        
        Args:
            options_df: Options chain DataFrame
            spot_price: Current underlying price
        
        Returns:
            DataFrame with skew features
        """
        if options_df.empty:
            return pd.DataFrame()
        
        df = options_df.copy()
        df['moneyness'] = df['strike'] / spot_price
        
        results = {}
        
        # Volume by moneyness
        otm_puts = df[(df['option_type'] == 'P') & (df['moneyness'] < 0.95)]
        atm = df[(df['moneyness'] >= 0.95) & (df['moneyness'] <= 1.05)]
        otm_calls = df[(df['option_type'] == 'C') & (df['moneyness'] > 1.05)]
        
        if 'volume' in df.columns:
            results['otm_put_volume'] = otm_puts['volume'].sum()
            results['atm_volume'] = atm['volume'].sum()
            results['otm_call_volume'] = otm_calls['volume'].sum()
            
            total = results['otm_put_volume'] + results['atm_volume'] + results['otm_call_volume']
            if total > 0:
                results['otm_put_volume_pct'] = results['otm_put_volume'] / total * 100
                results['atm_volume_pct'] = results['atm_volume'] / total * 100
                results['otm_call_volume_pct'] = results['otm_call_volume'] / total * 100
            
            # Skew demand indicator (put demand vs call demand)
            if results['otm_call_volume'] > 0:
                results['skew_demand_ratio'] = results['otm_put_volume'] / results['otm_call_volume']
            else:
                results['skew_demand_ratio'] = np.nan
        
        return pd.DataFrame([results])
