"""
Feature Pipeline

Orchestrates feature computation and prepares data for model training.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path
import warnings

from .volatility import VolatilityFeatures, VolatilityConfig
from .price_action import PriceActionFeatures, PriceActionConfig
from .options_flow import OptionsFlowFeatures, OptionsFlowConfig
from .regime import RegimeFeatures, RegimeConfig


@dataclass
class FeaturePipelineConfig:
    """Configuration for the full feature pipeline."""
    volatility_config: VolatilityConfig = None
    price_action_config: PriceActionConfig = None
    options_flow_config: OptionsFlowConfig = None
    regime_config: RegimeConfig = None
    
    # Feature selection
    drop_na: bool = True
    min_samples: int = 252  # Minimum samples required
    
    # Target horizons for prediction
    prediction_horizons: List[int] = None
    
    # Feature scaling
    scale_features: bool = True
    scaling_method: str = 'zscore'  # 'zscore', 'minmax', 'robust'
    
    def __post_init__(self):
        if self.volatility_config is None:
            self.volatility_config = VolatilityConfig()
        if self.price_action_config is None:
            self.price_action_config = PriceActionConfig()
        if self.options_flow_config is None:
            self.options_flow_config = OptionsFlowConfig()
        if self.regime_config is None:
            self.regime_config = RegimeConfig()
        if self.prediction_horizons is None:
            self.prediction_horizons = [5, 10, 21]


class FeaturePipeline:
    """
    Orchestrates all feature computation for ML models.
    """
    
    def __init__(self, config: FeaturePipelineConfig = None):
        """
        Initialize FeaturePipeline.
        
        Args:
            config: FeaturePipelineConfig object
        """
        self.config = config or FeaturePipelineConfig()
        
        # Initialize feature generators
        self.volatility_features = VolatilityFeatures(self.config.volatility_config)
        self.price_action_features = PriceActionFeatures(self.config.price_action_config)
        self.options_flow_features = OptionsFlowFeatures(self.config.options_flow_config)
        self.regime_features = RegimeFeatures(self.config.regime_config)
        
        # Feature statistics for scaling
        self._feature_stats: Dict[str, Dict[str, float]] = {}
        
        # Feature importance
        self._feature_importance: Dict[str, float] = {}
    
    def fit_transform(
        self,
        price_df: pd.DataFrame,
        options_df: Optional[pd.DataFrame] = None,
        iv_df: Optional[pd.DataFrame] = None,
        vix_df: Optional[pd.DataFrame] = None,
        market_df: Optional[pd.DataFrame] = None,
        spot_price: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Compute all features and fit scaling parameters.
        
        Args:
            price_df: OHLCV price data
            options_df: Options chain data
            iv_df: Implied volatility data
            vix_df: VIX data
            market_df: Market (SPY) data for correlation
            spot_price: Current underlying price
        
        Returns:
            DataFrame with all features
        """
        # Compute features
        df = self.transform(
            price_df=price_df,
            options_df=options_df,
            iv_df=iv_df,
            vix_df=vix_df,
            market_df=market_df,
            spot_price=spot_price,
            fit=True
        )
        
        return df
    
    def transform(
        self,
        price_df: pd.DataFrame,
        options_df: Optional[pd.DataFrame] = None,
        iv_df: Optional[pd.DataFrame] = None,
        vix_df: Optional[pd.DataFrame] = None,
        market_df: Optional[pd.DataFrame] = None,
        spot_price: Optional[float] = None,
        fit: bool = False
    ) -> pd.DataFrame:
        """
        Compute all features using existing scaling parameters.
        
        Args:
            price_df: OHLCV price data
            options_df: Options chain data
            iv_df: Implied volatility data
            vix_df: VIX data
            market_df: Market data for correlation
            spot_price: Current underlying price
            fit: Whether to fit scaling parameters
        
        Returns:
            DataFrame with all features
        """
        # Start with price data
        df = price_df.copy()
        
        # Compute volatility features
        print("Computing volatility features...")
        df = self.volatility_features.compute_all(df, iv_df)
        
        # Compute price action features
        print("Computing price action features...")
        df = self.price_action_features.compute_all(df)
        
        # Compute regime features
        print("Computing regime features...")
        df = self.regime_features.compute_all(df, vix_df, market_df)
        
        # Compute options flow features (if options data available)
        if options_df is not None and spot_price is not None:
            print("Computing options flow features...")
            flow_features = self.options_flow_features.compute_all(options_df, spot_price)
            
            # Merge flow features
            if not flow_features.empty:
                # Assume single snapshot - broadcast to all rows
                for col in flow_features.columns:
                    df[col] = flow_features[col].iloc[0]
        
        # Compute target variables
        df = self._compute_targets(df)
        
        # Handle missing values
        if self.config.drop_na:
            initial_len = len(df)
            df = df.dropna(subset=self._get_feature_columns(df))
            dropped = initial_len - len(df)
            if dropped > 0:
                print(f"Dropped {dropped} rows with NaN values")
        
        # Scale features
        if self.config.scale_features:
            df = self._scale_features(df, fit=fit)
        
        return df
    
    def _compute_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute target variables for different strategy types.
        
        Args:
            df: DataFrame with features
        
        Returns:
            DataFrame with target columns added
        """
        df = df.copy()
        
        for horizon in self.config.prediction_horizons:
            # Directional targets
            forward_return = df['close'].pct_change(horizon).shift(-horizon) * 100
            df[f'target_return_{horizon}d'] = forward_return
            
            # Classification target (5-class)
            df[f'target_direction_{horizon}d'] = pd.cut(
                forward_return,
                bins=[-np.inf, -3, -0.5, 0.5, 3, np.inf],
                labels=['strong_bearish', 'bearish', 'neutral', 'bullish', 'strong_bullish']
            )
            
            # Binary target
            df[f'target_up_{horizon}d'] = (forward_return > 0).astype(int)
            
            # Volatility target (for vol strategies)
            if 'hv_21d' in df.columns:
                forward_vol = df['hv_21d'].shift(-horizon)
                df[f'target_vol_{horizon}d'] = forward_vol
                
                # Volatility change
                df[f'target_vol_change_{horizon}d'] = (
                    forward_vol / df['hv_21d'] - 1
                ) * 100
        
        # Volatility strategy target: RV vs IV spread
        if 'atm_iv' in df.columns and 'hv_21d' in df.columns:
            for horizon in self.config.prediction_horizons:
                forward_hv = df['hv_21d'].shift(-horizon)
                df[f'target_iv_rv_spread_{horizon}d'] = df['atm_iv'] - forward_hv
                
                # Binary: was short vol profitable?
                df[f'target_short_vol_profitable_{horizon}d'] = (
                    df[f'target_iv_rv_spread_{horizon}d'] > 0
                ).astype(int)
        
        return df
    
    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns (exclude targets and metadata)."""
        exclude_prefixes = ['target_', 'forward_']
        exclude_cols = ['timestamp', 'date', 'symbol']
        
        feature_cols = []
        for col in df.columns:
            if any(col.startswith(p) for p in exclude_prefixes):
                continue
            if col in exclude_cols:
                continue
            if df[col].dtype in ['object', 'category']:
                continue
            feature_cols.append(col)
        
        return feature_cols
    
    def _scale_features(
        self,
        df: pd.DataFrame,
        fit: bool = False
    ) -> pd.DataFrame:
        """
        Scale features using specified method.
        
        Args:
            df: DataFrame with features
            fit: Whether to fit scaling parameters
        
        Returns:
            DataFrame with scaled features
        """
        df = df.copy()
        feature_cols = self._get_feature_columns(df)
        
        for col in feature_cols:
            if col not in df.columns:
                continue
            
            if fit:
                # Compute statistics
                if self.config.scaling_method == 'zscore':
                    self._feature_stats[col] = {
                        'mean': df[col].mean(),
                        'std': df[col].std()
                    }
                elif self.config.scaling_method == 'minmax':
                    self._feature_stats[col] = {
                        'min': df[col].min(),
                        'max': df[col].max()
                    }
                elif self.config.scaling_method == 'robust':
                    self._feature_stats[col] = {
                        'median': df[col].median(),
                        'iqr': df[col].quantile(0.75) - df[col].quantile(0.25)
                    }
            
            if col in self._feature_stats:
                stats = self._feature_stats[col]
                
                if self.config.scaling_method == 'zscore':
                    if stats['std'] > 0:
                        df[col] = (df[col] - stats['mean']) / stats['std']
                
                elif self.config.scaling_method == 'minmax':
                    range_val = stats['max'] - stats['min']
                    if range_val > 0:
                        df[col] = (df[col] - stats['min']) / range_val
                
                elif self.config.scaling_method == 'robust':
                    if stats['iqr'] > 0:
                        df[col] = (df[col] - stats['median']) / stats['iqr']
        
        return df
    
    def get_feature_groups(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Organize features into logical groups.
        
        Args:
            df: DataFrame with features
        
        Returns:
            Dictionary mapping group names to feature lists
        """
        feature_cols = self._get_feature_columns(df)
        
        groups = {
            'volatility': [],
            'price_action': [],
            'momentum': [],
            'volume': [],
            'regime': [],
            'options_flow': [],
            'greeks': [],
            'other': []
        }
        
        # Categorize features
        for col in feature_cols:
            col_lower = col.lower()
            
            if any(x in col_lower for x in ['vol', 'hv_', 'iv_', 'atr', 'bb_width', 'gk_', 'yz_', 'parkinson']):
                groups['volatility'].append(col)
            elif any(x in col_lower for x in ['sma', 'ema', 'macd', 'rsi', 'stoch', 'cci', 'adx', 'williams']):
                groups['price_action'].append(col)
            elif any(x in col_lower for x in ['momentum', 'roc', 'return']):
                groups['momentum'].append(col)
            elif any(x in col_lower for x in ['volume', 'obv', 'vwap']):
                groups['volume'].append(col)
            elif any(x in col_lower for x in ['regime', 'trend', 'vix']):
                groups['regime'].append(col)
            elif any(x in col_lower for x in ['pc_ratio', 'gex', 'dex', 'oi', 'max_pain']):
                groups['options_flow'].append(col)
            elif any(x in col_lower for x in ['delta', 'gamma', 'theta', 'vega', 'rho']):
                groups['greeks'].append(col)
            else:
                groups['other'].append(col)
        
        # Remove empty groups
        groups = {k: v for k, v in groups.items() if v}
        
        return groups
    
    def select_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        method: str = 'mutual_info',
        n_features: int = 50
    ) -> List[str]:
        """
        Select top features for a specific target.
        
        Args:
            df: DataFrame with features
            target_col: Target column name
            method: Selection method ('mutual_info', 'correlation', 'importance')
            n_features: Number of features to select
        
        Returns:
            List of selected feature names
        """
        feature_cols = self._get_feature_columns(df)
        
        if target_col not in df.columns:
            return feature_cols[:n_features]
        
        # Remove rows with NaN in target
        df_clean = df[feature_cols + [target_col]].dropna()
        
        if len(df_clean) < 100:
            warnings.warn("Not enough samples for feature selection")
            return feature_cols[:n_features]
        
        X = df_clean[feature_cols]
        y = df_clean[target_col]
        
        if method == 'correlation':
            # Absolute correlation with target
            correlations = X.corrwith(y).abs()
            selected = correlations.nlargest(n_features).index.tolist()
        
        elif method == 'mutual_info':
            try:
                from sklearn.feature_selection import mutual_info_regression
                
                mi_scores = mutual_info_regression(X.values, y.values, random_state=42)
                mi_series = pd.Series(mi_scores, index=feature_cols)
                selected = mi_series.nlargest(n_features).index.tolist()
            except ImportError:
                warnings.warn("sklearn not available, falling back to correlation")
                return self.select_features(df, target_col, 'correlation', n_features)
        
        elif method == 'importance':
            try:
                from sklearn.ensemble import RandomForestRegressor
                
                model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                model.fit(X.values, y.values)
                
                importance = pd.Series(model.feature_importances_, index=feature_cols)
                selected = importance.nlargest(n_features).index.tolist()
            except ImportError:
                warnings.warn("sklearn not available, falling back to correlation")
                return self.select_features(df, target_col, 'correlation', n_features)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return selected
    
    def create_train_test_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        validation_size: float = 0.1,
        embargo_days: int = 5
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create time-series aware train/validation/test split.
        
        Args:
            df: Full dataset
            test_size: Fraction for test set
            validation_size: Fraction for validation set
            embargo_days: Gap between splits to prevent leakage
        
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        n_samples = len(df)
        
        # Calculate split points
        test_start = int(n_samples * (1 - test_size))
        val_start = int(n_samples * (1 - test_size - validation_size))
        
        # Apply embargo
        test_df = df.iloc[test_start + embargo_days:].copy()
        val_df = df.iloc[val_start + embargo_days:test_start - embargo_days].copy()
        train_df = df.iloc[:val_start - embargo_days].copy()
        
        print(f"Train: {len(train_df)} samples")
        print(f"Validation: {len(val_df)} samples")
        print(f"Test: {len(test_df)} samples")
        
        return train_df, val_df, test_df
    
    def create_walk_forward_splits(
        self,
        df: pd.DataFrame,
        n_splits: int = 5,
        train_size: int = 252,  # 1 year
        test_size: int = 63,    # 3 months
        embargo_days: int = 5
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Create walk-forward validation splits.
        
        Args:
            df: Full dataset
            n_splits: Number of train/test splits
            train_size: Number of samples for training
            test_size: Number of samples for testing
            embargo_days: Gap between train and test
        
        Returns:
            List of (train_df, test_df) tuples
        """
        splits = []
        n_samples = len(df)
        
        step_size = (n_samples - train_size - test_size - embargo_days) // n_splits
        
        for i in range(n_splits):
            train_start = i * step_size
            train_end = train_start + train_size
            test_start = train_end + embargo_days
            test_end = test_start + test_size
            
            if test_end > n_samples:
                break
            
            train_df = df.iloc[train_start:train_end].copy()
            test_df = df.iloc[test_start:test_end].copy()
            
            splits.append((train_df, test_df))
            
            print(f"Split {i+1}: Train [{train_start}:{train_end}], Test [{test_start}:{test_end}]")
        
        return splits
    
    def save_features(
        self,
        df: pd.DataFrame,
        path: str,
        format: str = 'parquet'
    ) -> None:
        """
        Save feature DataFrame to disk.
        
        Args:
            df: Feature DataFrame
            path: Output path
            format: 'parquet', 'csv', or 'feather'
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'parquet':
            df.to_parquet(path)
        elif format == 'csv':
            df.to_csv(path, index=False)
        elif format == 'feather':
            df.to_feather(path)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        print(f"Saved features to {path}")
    
    def load_features(
        self,
        path: str,
        format: str = 'parquet'
    ) -> pd.DataFrame:
        """
        Load feature DataFrame from disk.
        
        Args:
            path: Input path
            format: 'parquet', 'csv', or 'feather'
        
        Returns:
            Feature DataFrame
        """
        if format == 'parquet':
            return pd.read_parquet(path)
        elif format == 'csv':
            return pd.read_csv(path)
        elif format == 'feather':
            return pd.read_feather(path)
        else:
            raise ValueError(f"Unknown format: {format}")
