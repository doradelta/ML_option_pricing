"""
Implied Volatility Surface Collector

Builds and manages implied volatility surfaces from options chain data.
"""

import os
from datetime import datetime, date, timedelta
from typing import Optional, Dict, List, Union, Tuple
import pandas as pd
import numpy as np
from scipy.interpolate import RectBivariateSpline, griddata
from scipy.optimize import brentq

from .base import DataCollector, DataConfig, DataProvider, IVSurfaceData


class IVSurfaceCollector(DataCollector):
    """Collects and constructs implied volatility surfaces."""
    
    def __init__(
        self,
        symbol: str,
        provider: DataProvider = DataProvider.POLYGON,
        api_key: Optional[str] = None
    ):
        """
        Initialize IV surface collector.
        
        Args:
            symbol: Ticker symbol
            provider: Data provider
            api_key: API key
        """
        if api_key is None:
            env_keys = {
                DataProvider.POLYGON: "POLYGON_API_KEY",
                DataProvider.TRADIER: "TRADIER_API_KEY"
            }
            api_key = os.getenv(env_keys.get(provider, ""))
        
        config = DataConfig(
            provider=provider,
            api_key=api_key,
            rate_limit=5,
            cache_enabled=True
        )
        
        super().__init__(config)
        self.symbol = symbol.upper()
    
    def fetch(
        self,
        symbol: Optional[str] = None,
        start_date: Union[str, date, datetime] = None,
        end_date: Union[str, date, datetime] = None,
        spot_price: Optional[float] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Fetch IV surface data.
        
        Args:
            symbol: Ticker symbol
            start_date: Start date
            end_date: End date  
            spot_price: Current underlying price (for moneyness calculation)
        
        Returns:
            DataFrame with IV surface data
        """
        # Import options chain collector
        from .options_chain import OptionsChainCollector
        
        symbol = symbol or self.symbol
        
        # Fetch options chain data
        collector = OptionsChainCollector(
            symbol=symbol,
            provider=self.config.provider,
            api_key=self.config.api_key
        )
        
        options_df = collector.fetch_latest(symbol=symbol)
        
        if options_df.empty:
            return pd.DataFrame()
        
        # Build surface from options data
        surface_df = self._build_surface(options_df, spot_price)
        
        return surface_df
    
    def fetch_latest(
        self, 
        symbol: Optional[str] = None,
        spot_price: Optional[float] = None,
        **kwargs
    ) -> IVSurfaceData:
        """
        Fetch current IV surface.
        
        Args:
            symbol: Ticker symbol
            spot_price: Current spot price
        
        Returns:
            IVSurfaceData object
        """
        symbol = symbol or self.symbol
        df = self.fetch(symbol=symbol, spot_price=spot_price)
        
        return self._create_surface_object(df, symbol)
    
    def _build_surface(
        self,
        options_df: pd.DataFrame,
        spot_price: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Build IV surface from options chain data.
        
        Args:
            options_df: Options chain DataFrame
            spot_price: Current spot price
        
        Returns:
            DataFrame with IV surface grid
        """
        if options_df.empty:
            return pd.DataFrame()
        
        # Filter to options with valid IV
        df = options_df[
            (options_df['implied_volatility'] > 0) &
            (options_df['implied_volatility'] < 5.0)
        ].copy()
        
        if df.empty:
            return pd.DataFrame()
        
        # Calculate days to expiry
        df['days_to_expiry'] = df['expiration'].apply(
            lambda x: (x - date.today()).days if isinstance(x, date) else 0
        )
        df = df[df['days_to_expiry'] > 0]
        
        # Calculate moneyness if spot price provided
        if spot_price:
            df['moneyness'] = df['strike'] / spot_price
        else:
            # Estimate spot from ATM options
            atm_options = df[df['moneyness_class'] == 'ATM'] if 'moneyness_class' in df.columns else df
            if not atm_options.empty:
                spot_price = atm_options['strike'].median()
                df['moneyness'] = df['strike'] / spot_price
            else:
                df['moneyness'] = 1.0
        
        # Separate calls and puts
        calls = df[df['option_type'] == 'C'].copy()
        puts = df[df['option_type'] == 'P'].copy()
        
        # For surface, use OTM options (calls for moneyness > 1, puts for < 1)
        otm_calls = calls[calls['moneyness'] >= 1.0]
        otm_puts = puts[puts['moneyness'] < 1.0]
        
        surface_data = pd.concat([otm_calls, otm_puts], ignore_index=True)
        
        # Aggregate by strike and expiry (average IV)
        surface_data = surface_data.groupby(
            ['strike', 'days_to_expiry', 'moneyness']
        ).agg({
            'implied_volatility': 'mean',
            'volume': 'sum',
            'open_interest': 'sum'
        }).reset_index()
        
        surface_data['spot_price'] = spot_price
        surface_data['timestamp'] = datetime.now()
        
        return surface_data
    
    def _create_surface_object(
        self,
        surface_df: pd.DataFrame,
        symbol: str
    ) -> IVSurfaceData:
        """
        Create IVSurfaceData object from DataFrame.
        
        Args:
            surface_df: Surface DataFrame
            symbol: Ticker symbol
        
        Returns:
            IVSurfaceData object
        """
        if surface_df.empty:
            return IVSurfaceData(
                symbol=symbol,
                timestamp=datetime.now(),
                strikes=np.array([]),
                expirations=np.array([]),
                iv_matrix=np.array([[]]),
                atm_iv=0.0
            )
        
        # Get unique strikes and expirations
        strikes = np.sort(surface_df['strike'].unique())
        expirations = np.sort(surface_df['days_to_expiry'].unique())
        
        # Create IV matrix
        iv_matrix = np.full((len(strikes), len(expirations)), np.nan)
        
        for i, strike in enumerate(strikes):
            for j, exp in enumerate(expirations):
                mask = (surface_df['strike'] == strike) & (surface_df['days_to_expiry'] == exp)
                if mask.any():
                    iv_matrix[i, j] = surface_df.loc[mask, 'implied_volatility'].values[0]
        
        # Interpolate missing values
        iv_matrix = self._interpolate_surface(strikes, expirations, iv_matrix)
        
        # Calculate ATM IV (moneyness closest to 1.0)
        if 'moneyness' in surface_df.columns:
            atm_mask = np.abs(surface_df['moneyness'] - 1.0) < 0.05
            if atm_mask.any():
                atm_iv = surface_df.loc[atm_mask, 'implied_volatility'].mean()
            else:
                atm_iv = surface_df['implied_volatility'].median()
        else:
            atm_iv = surface_df['implied_volatility'].median()
        
        return IVSurfaceData(
            symbol=symbol,
            timestamp=datetime.now(),
            strikes=strikes,
            expirations=expirations,
            iv_matrix=iv_matrix,
            atm_iv=atm_iv
        )
    
    def _interpolate_surface(
        self,
        strikes: np.ndarray,
        expirations: np.ndarray,
        iv_matrix: np.ndarray
    ) -> np.ndarray:
        """
        Interpolate missing values in IV surface.
        
        Args:
            strikes: Strike array
            expirations: Expiration array
            iv_matrix: IV matrix with potential NaN values
        
        Returns:
            Interpolated IV matrix
        """
        # Get coordinates of known points
        known_mask = ~np.isnan(iv_matrix)
        
        if not known_mask.any():
            return iv_matrix
        
        # Create coordinate grids
        strike_grid, exp_grid = np.meshgrid(
            np.arange(len(strikes)), 
            np.arange(len(expirations)), 
            indexing='ij'
        )
        
        # Get known points
        known_strikes = strike_grid[known_mask]
        known_exps = exp_grid[known_mask]
        known_ivs = iv_matrix[known_mask]
        
        # Get points to interpolate
        unknown_mask = np.isnan(iv_matrix)
        unknown_strikes = strike_grid[unknown_mask]
        unknown_exps = exp_grid[unknown_mask]
        
        if len(unknown_strikes) == 0:
            return iv_matrix
        
        # Interpolate using griddata
        try:
            interpolated = griddata(
                points=(known_strikes, known_exps),
                values=known_ivs,
                xi=(unknown_strikes, unknown_exps),
                method='linear',
                fill_value=np.nan
            )
            
            # Fill remaining NaN with nearest neighbor
            still_nan = np.isnan(interpolated)
            if still_nan.any():
                interpolated[still_nan] = griddata(
                    points=(known_strikes, known_exps),
                    values=known_ivs,
                    xi=(unknown_strikes[still_nan], unknown_exps[still_nan]),
                    method='nearest'
                )
            
            iv_matrix[unknown_mask] = interpolated
            
        except Exception as e:
            self.logger.warning(f"Interpolation error: {e}")
        
        return iv_matrix
    
    # =========================================================================
    # Surface analysis methods
    # =========================================================================
    
    def calculate_skew_metrics(
        self,
        surface: IVSurfaceData,
        spot_price: float
    ) -> Dict[str, float]:
        """
        Calculate volatility skew metrics.
        
        Args:
            surface: IVSurfaceData object
            spot_price: Current spot price
        
        Returns:
            Dictionary of skew metrics
        """
        if surface.iv_matrix.size == 0:
            return {}
        
        metrics = {}
        
        # Find ATM strike index
        moneyness = surface.strikes / spot_price
        atm_idx = np.argmin(np.abs(moneyness - 1.0))
        
        # Calculate skew for each expiration
        for j, exp in enumerate(surface.expirations):
            iv_slice = surface.iv_matrix[:, j]
            
            if np.all(np.isnan(iv_slice)):
                continue
            
            # 25-delta skew (approximate: 5% OTM puts minus 5% OTM calls)
            put_idx = np.argmin(np.abs(moneyness - 0.95))
            call_idx = np.argmin(np.abs(moneyness - 1.05))
            
            if not np.isnan(iv_slice[put_idx]) and not np.isnan(iv_slice[call_idx]):
                skew_25d = iv_slice[put_idx] - iv_slice[call_idx]
                metrics[f'skew_25d_{exp}d'] = skew_25d
            
            # ATM IV
            if not np.isnan(iv_slice[atm_idx]):
                metrics[f'atm_iv_{exp}d'] = iv_slice[atm_idx]
        
        # Term structure (difference between front and back month ATM IV)
        atm_ivs = [surface.iv_matrix[atm_idx, j] for j in range(len(surface.expirations))]
        valid_ivs = [(exp, iv) for exp, iv in zip(surface.expirations, atm_ivs) if not np.isnan(iv)]
        
        if len(valid_ivs) >= 2:
            front_iv = valid_ivs[0][1]
            back_iv = valid_ivs[-1][1]
            metrics['term_structure_slope'] = back_iv - front_iv
            
            # Contango (back > front) or Backwardation (front > back)
            metrics['in_contango'] = int(back_iv > front_iv)
        
        return metrics
    
    def calculate_vol_of_vol(
        self,
        historical_surfaces: List[IVSurfaceData]
    ) -> Dict[str, float]:
        """
        Calculate volatility of volatility from historical surfaces.
        
        Args:
            historical_surfaces: List of historical IV surfaces
        
        Returns:
            Dictionary of vol-of-vol metrics
        """
        if len(historical_surfaces) < 2:
            return {}
        
        # Extract ATM IVs over time
        atm_ivs = [s.atm_iv for s in historical_surfaces if s.atm_iv > 0]
        
        if len(atm_ivs) < 2:
            return {}
        
        atm_series = np.array(atm_ivs)
        
        # Calculate vol of vol (standard deviation of IV changes)
        iv_changes = np.diff(atm_series)
        
        return {
            'vol_of_vol': np.std(iv_changes),
            'iv_mean': np.mean(atm_series),
            'iv_std': np.std(atm_series),
            'iv_min': np.min(atm_series),
            'iv_max': np.max(atm_series),
            'iv_range': np.max(atm_series) - np.min(atm_series)
        }
    
    def fit_svi_model(
        self,
        surface: IVSurfaceData,
        spot_price: float,
        expiry_idx: int = 0
    ) -> Dict[str, float]:
        """
        Fit SVI (Stochastic Volatility Inspired) model to a vol slice.
        
        SVI model: w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
        
        where k = log(K/F) is log-moneyness
        
        Args:
            surface: IVSurfaceData object
            spot_price: Current spot price
            expiry_idx: Index of expiration to fit
        
        Returns:
            Dictionary with SVI parameters
        """
        from scipy.optimize import minimize
        
        if surface.iv_matrix.size == 0:
            return {}
        
        # Get IV slice for the expiration
        iv_slice = surface.iv_matrix[:, expiry_idx]
        valid_mask = ~np.isnan(iv_slice)
        
        if valid_mask.sum() < 5:
            return {}
        
        strikes = surface.strikes[valid_mask]
        ivs = iv_slice[valid_mask]
        T = surface.expirations[expiry_idx] / 365.0
        
        # Log-moneyness
        k = np.log(strikes / spot_price)
        
        # Total variance
        w = (ivs ** 2) * T
        
        def svi_func(params, k):
            a, b, rho, m, sigma = params
            return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))
        
        def objective(params):
            pred = svi_func(params, k)
            return np.sum((pred - w) ** 2)
        
        # Initial guess
        x0 = [np.mean(w), 0.1, -0.5, 0.0, 0.1]
        
        # Bounds for SVI parameters
        bounds = [
            (0, None),      # a > 0
            (0, None),      # b > 0
            (-1, 1),        # -1 < rho < 1
            (-1, 1),        # m
            (0.001, None)   # sigma > 0
        ]
        
        try:
            result = minimize(objective, x0, method='L-BFGS-B', bounds=bounds)
            
            if result.success:
                a, b, rho, m, sigma = result.x
                return {
                    'svi_a': a,
                    'svi_b': b,
                    'svi_rho': rho,
                    'svi_m': m,
                    'svi_sigma': sigma,
                    'svi_fit_error': result.fun
                }
        except Exception as e:
            self.logger.warning(f"SVI fitting error: {e}")
        
        return {}
    
    def calculate_butterfly_spread_iv(
        self,
        surface: IVSurfaceData,
        spot_price: float
    ) -> pd.DataFrame:
        """
        Calculate butterfly spread implied volatilities.
        
        Butterfly IV = (IV(K-) + IV(K+) - 2*IV(K)) / (delta_K)^2
        
        This gives insight into the curvature of the smile.
        
        Args:
            surface: IVSurfaceData object
            spot_price: Current spot price
        
        Returns:
            DataFrame with butterfly IVs
        """
        if surface.iv_matrix.size == 0 or len(surface.strikes) < 3:
            return pd.DataFrame()
        
        results = []
        
        for j, exp in enumerate(surface.expirations):
            iv_slice = surface.iv_matrix[:, j]
            
            for i in range(1, len(surface.strikes) - 1):
                if any(np.isnan([iv_slice[i-1], iv_slice[i], iv_slice[i+1]])):
                    continue
                
                K_low = surface.strikes[i-1]
                K_mid = surface.strikes[i]
                K_high = surface.strikes[i+1]
                
                # Calculate butterfly IV
                delta_k = (K_high - K_low) / 2
                butterfly_iv = (iv_slice[i-1] + iv_slice[i+1] - 2*iv_slice[i]) / (delta_k ** 2)
                
                results.append({
                    'strike': K_mid,
                    'expiration': exp,
                    'moneyness': K_mid / spot_price,
                    'butterfly_iv': butterfly_iv,
                    'atm_iv': iv_slice[i]
                })
        
        return pd.DataFrame(results)
