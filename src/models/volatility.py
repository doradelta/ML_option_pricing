"""
Volatility Prediction Models

Models for predicting volatility and volatility regimes.
Used for straddles, strangles, and volatility spreads.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
import warnings

from .base import (
    BaseModel, ClassificationModel, RegressionModel,
    ModelConfig, PredictionResult, compute_sample_weights
)


@dataclass
class VolatilityModelConfig(ModelConfig):
    """Configuration for volatility prediction models."""
    model_name: str = "volatility_model"
    
    # Model type
    model_type: str = 'xgboost'
    
    # Task type
    task: str = 'regression'  # 'regression' or 'classification'
    
    # Regression targets
    predict_absolute_vol: bool = True
    predict_vol_change: bool = True
    predict_iv_rv_spread: bool = True
    
    # Classification (volatility regime)
    n_regimes: int = 3  # low, medium, high
    regime_labels: List[str] = None
    
    # Model parameters
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 6
    
    # Quantile regression
    quantiles: List[float] = None
    
    def __post_init__(self):
        if self.regime_labels is None:
            if self.n_regimes == 3:
                self.regime_labels = ['low', 'medium', 'high']
            elif self.n_regimes == 4:
                self.regime_labels = ['very_low', 'low', 'high', 'very_high']
            else:
                self.regime_labels = [f'regime_{i}' for i in range(self.n_regimes)]
        
        if self.quantiles is None:
            self.quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]


class VolatilityModel(RegressionModel):
    """
    Model for predicting future realized volatility.
    
    Key predictions:
    - Absolute volatility level
    - Volatility change (increase/decrease)
    - IV-RV spread (for vol trading strategies)
    """
    
    def __init__(self, config: VolatilityModelConfig = None):
        """
        Initialize VolatilityModel.
        
        Args:
            config: VolatilityModelConfig object
        """
        super().__init__(config or VolatilityModelConfig())
        self.config: VolatilityModelConfig = self.config
        self._initialize_model()
        
        # Multi-output models
        self.models: Dict[str, Any] = {}
    
    def _initialize_model(self) -> None:
        """Initialize the underlying regression model."""
        model_type = self.config.model_type.lower()
        
        if model_type == 'xgboost':
            try:
                import xgboost as xgb
                self.model_class = xgb.XGBRegressor
                self.model_params = {
                    'n_estimators': self.config.n_estimators,
                    'learning_rate': self.config.learning_rate,
                    'max_depth': self.config.max_depth,
                    'objective': 'reg:squarederror',
                    'random_state': self.config.random_state,
                    'n_jobs': self.config.n_jobs
                }
            except ImportError:
                self._initialize_fallback()
        
        elif model_type == 'lightgbm':
            try:
                import lightgbm as lgb
                self.model_class = lgb.LGBMRegressor
                self.model_params = {
                    'n_estimators': self.config.n_estimators,
                    'learning_rate': self.config.learning_rate,
                    'max_depth': self.config.max_depth,
                    'objective': 'regression',
                    'random_state': self.config.random_state,
                    'n_jobs': self.config.n_jobs,
                    'verbose': -1
                }
            except ImportError:
                self._initialize_fallback()
        
        else:
            self._initialize_fallback()
    
    def _initialize_fallback(self) -> None:
        """Initialize fallback model."""
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            self.model_class = GradientBoostingRegressor
            self.model_params = {
                'n_estimators': self.config.n_estimators,
                'learning_rate': self.config.learning_rate,
                'max_depth': self.config.max_depth,
                'random_state': self.config.random_state
            }
        except ImportError:
            raise RuntimeError("No ML library available")
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.DataFrame, pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.DataFrame, pd.Series, np.ndarray]] = None,
        target_columns: List[str] = None,
        **kwargs
    ) -> 'VolatilityModel':
        """
        Train the volatility model.
        
        Args:
            X: Training features
            y: Training targets (can be multi-output DataFrame)
            X_val: Validation features
            y_val: Validation targets
            target_columns: List of target column names
            **kwargs: Additional arguments
        
        Returns:
            self
        """
        X_train = self._prepare_features(X)
        
        # Handle multi-output targets
        if isinstance(y, pd.DataFrame):
            target_columns = y.columns.tolist()
            y_dict = {col: y[col].values for col in target_columns}
        elif target_columns and len(target_columns) == 1:
            y_dict = {target_columns[0]: np.array(y)}
        else:
            y_dict = {'volatility': np.array(y)}
        
        # Validation data
        y_val_dict = {}
        if X_val is not None and y_val is not None:
            X_val = self._prepare_features(X_val)
            if isinstance(y_val, pd.DataFrame):
                y_val_dict = {col: y_val[col].values for col in y_val.columns}
            else:
                y_val_dict = {list(y_dict.keys())[0]: np.array(y_val)}
        
        # Train a model for each target
        for target_name, y_target in y_dict.items():
            print(f"Training model for {target_name}...")
            
            model = self.model_class(**self.model_params)
            
            # Remove NaN
            valid_mask = ~np.isnan(y_target)
            X_valid = X_train[valid_mask]
            y_valid = y_target[valid_mask]
            
            # Fit
            fit_params = {}
            if target_name in y_val_dict:
                eval_set = [(X_val, y_val_dict[target_name])]
                if self.config.model_type in ['xgboost', 'lightgbm']:
                    fit_params['eval_set'] = eval_set
            
            model.fit(X_valid, y_valid, **fit_params)
            self.models[target_name] = model
        
        # Aggregate feature importance
        self._aggregate_feature_importance()
        
        self.is_fitted = True
        return self
    
    def _aggregate_feature_importance(self) -> None:
        """Aggregate feature importance across all target models."""
        combined = {}
        
        for model in self.models.values():
            if hasattr(model, 'feature_importances_'):
                for i, imp in enumerate(model.feature_importances_):
                    feat_name = self.feature_names[i] if i < len(self.feature_names) else f'f{i}'
                    if feat_name not in combined:
                        combined[feat_name] = 0
                    combined[feat_name] += imp / len(self.models)
        
        self.feature_importance = combined
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        targets: List[str] = None,
        **kwargs
    ) -> PredictionResult:
        """
        Predict volatility.
        
        Args:
            X: Input features
            targets: Specific targets to predict (None = all)
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult with predictions dict in metadata
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")
        
        X_pred = self._prepare_features(X)
        targets = targets or list(self.models.keys())
        
        predictions_dict = {}
        for target_name in targets:
            if target_name in self.models:
                predictions_dict[target_name] = self.models[target_name].predict(X_pred)
        
        # Return first target as main predictions
        first_target = targets[0] if targets else list(self.models.keys())[0]
        main_predictions = predictions_dict.get(first_target, np.array([]))
        
        return PredictionResult(
            predictions=main_predictions,
            probabilities=None,
            confidence=None,
            feature_importance=self.feature_importance,
            metadata={
                'all_predictions': predictions_dict,
                'targets': list(predictions_dict.keys())
            }
        )
    
    def predict_vol_direction(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        current_vol: Union[float, np.ndarray],
        threshold_pct: float = 5.0
    ) -> pd.DataFrame:
        """
        Predict whether volatility will increase/decrease.
        
        Args:
            X: Input features
            current_vol: Current volatility level(s)
            threshold_pct: Threshold for significant change
        
        Returns:
            DataFrame with direction predictions
        """
        result = self.predict(X)
        predicted_vol = result.predictions
        
        if isinstance(current_vol, (int, float)):
            current_vol = np.full_like(predicted_vol, current_vol)
        
        vol_change_pct = (predicted_vol / current_vol - 1) * 100
        
        # Classify direction
        directions = np.where(
            vol_change_pct > threshold_pct, 'increase',
            np.where(vol_change_pct < -threshold_pct, 'decrease', 'stable')
        )
        
        return pd.DataFrame({
            'predicted_vol': predicted_vol,
            'current_vol': current_vol,
            'change_pct': vol_change_pct,
            'direction': directions
        })
    
    def predict_iv_rv_spread(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        current_iv: Union[float, np.ndarray]
    ) -> pd.DataFrame:
        """
        Predict IV-RV spread and trading signal.
        
        Args:
            X: Input features
            current_iv: Current implied volatility
        
        Returns:
            DataFrame with spread predictions and signals
        """
        result = self.predict(X)
        predicted_rv = result.predictions
        
        if isinstance(current_iv, (int, float)):
            current_iv = np.full_like(predicted_rv, current_iv)
        
        spread = current_iv - predicted_rv
        
        # Trading signals based on spread
        signals = np.where(
            spread > 5, 'SELL_VOL',  # IV > RV by 5+ points - short vol
            np.where(spread < -5, 'BUY_VOL', 'NEUTRAL')  # RV > IV - long vol
        )
        
        return pd.DataFrame({
            'predicted_rv': predicted_rv,
            'current_iv': current_iv,
            'spread': spread,
            'signal': signals,
            'spread_zscore': (spread - spread.mean()) / (spread.std() + 1e-8)
        })


class VolatilityRegimeModel(ClassificationModel):
    """
    Model for classifying volatility regimes.
    
    Regimes:
    - Low volatility (VIX < 15): Iron condors, credit spreads
    - Medium volatility (VIX 15-25): Balanced strategies
    - High volatility (VIX > 25): Long vol, hedging
    """
    
    def __init__(self, config: VolatilityModelConfig = None):
        """
        Initialize VolatilityRegimeModel.
        
        Args:
            config: VolatilityModelConfig object
        """
        config = config or VolatilityModelConfig()
        config.task = 'classification'
        super().__init__(config)
        self.config: VolatilityModelConfig = self.config
        self._initialize_model()
        
        # Regime thresholds
        self.regime_thresholds: List[float] = []
    
    def _initialize_model(self) -> None:
        """Initialize the classification model."""
        model_type = self.config.model_type.lower()
        
        if model_type == 'xgboost':
            try:
                import xgboost as xgb
                self.model = xgb.XGBClassifier(
                    n_estimators=self.config.n_estimators,
                    learning_rate=self.config.learning_rate,
                    max_depth=self.config.max_depth,
                    objective='multi:softprob',
                    eval_metric='mlogloss',
                    random_state=self.config.random_state,
                    n_jobs=self.config.n_jobs
                )
            except ImportError:
                self._initialize_fallback()
        
        elif model_type == 'lightgbm':
            try:
                import lightgbm as lgb
                self.model = lgb.LGBMClassifier(
                    n_estimators=self.config.n_estimators,
                    learning_rate=self.config.learning_rate,
                    max_depth=self.config.max_depth,
                    objective='multiclass',
                    random_state=self.config.random_state,
                    n_jobs=self.config.n_jobs,
                    verbose=-1
                )
            except ImportError:
                self._initialize_fallback()
        
        else:
            self._initialize_fallback()
    
    def _initialize_fallback(self) -> None:
        """Initialize fallback model."""
        try:
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs
            )
        except ImportError:
            raise RuntimeError("No ML library available")
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray] = None,
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        volatility_series: pd.Series = None,
        **kwargs
    ) -> 'VolatilityRegimeModel':
        """
        Train the regime classifier.
        
        Args:
            X: Training features
            y: Training regime labels (or None to auto-create from volatility_series)
            X_val: Validation features
            y_val: Validation labels
            volatility_series: Series of volatility values to create regimes from
            **kwargs: Additional arguments
        
        Returns:
            self
        """
        X_train = self._prepare_features(X)
        
        # Create regime labels from volatility if not provided
        if y is None and volatility_series is not None:
            y, self.regime_thresholds = self._create_regime_labels(volatility_series)
        
        y_train = np.array(y)
        
        # Encode string labels
        if y_train.dtype.kind in ['U', 'O']:
            self.classes_ = sorted(np.unique(y_train))
            label_map = {label: i for i, label in enumerate(self.classes_)}
            y_train = np.array([label_map[label] for label in y_train])
        else:
            self.classes_ = list(range(self.config.n_regimes))
        
        self.n_classes_ = len(self.classes_)
        
        # Sample weights
        sample_weights = compute_sample_weights(y_train, 'balanced')
        
        # Validation
        eval_set = None
        if X_val is not None and y_val is not None:
            X_val = self._prepare_features(X_val)
            y_val_encoded = np.array(y_val)
            if y_val_encoded.dtype.kind in ['U', 'O']:
                label_map = {label: i for i, label in enumerate(self.classes_)}
                y_val_encoded = np.array([label_map[l] for l in y_val_encoded])
            eval_set = [(X_val, y_val_encoded)]
        
        # Fit
        fit_params = {'sample_weight': sample_weights}
        if eval_set and self.config.model_type in ['xgboost', 'lightgbm']:
            fit_params['eval_set'] = eval_set
        
        self.model.fit(X_train, y_train, **fit_params)
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            if len(self.feature_names) == len(self.model.feature_importances_):
                self.feature_importance = dict(
                    zip(self.feature_names, self.model.feature_importances_)
                )
        
        self.is_fitted = True
        return self
    
    def _create_regime_labels(
        self,
        volatility_series: pd.Series
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Create regime labels from volatility series.
        
        Args:
            volatility_series: Series of volatility values
        
        Returns:
            Tuple of (labels array, threshold values)
        """
        n_regimes = self.config.n_regimes
        
        # Calculate quantile thresholds
        quantiles = np.linspace(0, 1, n_regimes + 1)[1:-1]
        thresholds = [volatility_series.quantile(q) for q in quantiles]
        
        # Create labels
        labels = np.digitize(volatility_series.values, thresholds)
        
        # Map to regime names
        if self.config.regime_labels:
            label_map = {i: self.config.regime_labels[i] for i in range(n_regimes)}
            labels = np.array([label_map[l] for l in labels])
        
        return labels, thresholds
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        """
        Predict volatility regime.
        
        Args:
            X: Input features
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult object
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")
        
        X_pred = self._prepare_features(X)
        
        predictions = self.model.predict(X_pred)
        probabilities = None
        confidence = None
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X_pred)
            confidence = probabilities.max(axis=1)
        
        # Convert to labels
        if isinstance(self.classes_[0], str):
            predictions = np.array([self.classes_[int(i)] for i in predictions])
        
        return PredictionResult(
            predictions=predictions,
            probabilities=probabilities,
            confidence=confidence,
            feature_importance=self.feature_importance,
            metadata={
                'regime_thresholds': self.regime_thresholds,
                'n_regimes': self.n_classes_
            }
        )
    
    def get_strategy_recommendations(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> pd.DataFrame:
        """
        Get strategy recommendations based on predicted regimes.
        
        Args:
            X: Input features
        
        Returns:
            DataFrame with regimes and recommended strategies
        """
        result = self.predict(X)
        
        # Strategy recommendations by regime
        strategy_map = {
            'low': ['iron_condor', 'short_strangle', 'covered_call', 'credit_spread'],
            'very_low': ['iron_condor', 'short_strangle', 'butterfly'],
            'medium': ['straddle', 'strangle', 'ratio_spread', 'calendar'],
            'high': ['long_straddle', 'long_strangle', 'backspread', 'protective_put'],
            'very_high': ['long_straddle', 'long_strangle', 'vix_call', 'put_hedge']
        }
        
        # Default for numeric regimes
        for i in range(5):
            if str(i) not in strategy_map:
                strategy_map[str(i)] = strategy_map.get(['low', 'medium', 'high'][min(i, 2)], [])
        
        recommendations = []
        for pred in result.predictions:
            pred_str = str(pred).lower()
            strategies = strategy_map.get(pred_str, ['neutral'])
            recommendations.append(', '.join(strategies))
        
        return pd.DataFrame({
            'regime': result.predictions,
            'confidence': result.confidence,
            'recommended_strategies': recommendations
        })


class VolatilityQuantileModel(RegressionModel):
    """
    Quantile regression model for volatility prediction uncertainty.
    
    Provides prediction intervals instead of point estimates.
    """
    
    def __init__(self, config: VolatilityModelConfig = None):
        """
        Initialize VolatilityQuantileModel.
        
        Args:
            config: VolatilityModelConfig object
        """
        super().__init__(config or VolatilityModelConfig())
        self.config: VolatilityModelConfig = self.config
        self.quantile_models: Dict[float, Any] = {}
    
    def _create_quantile_model(self, quantile: float) -> Any:
        """Create a quantile regression model."""
        model_type = self.config.model_type.lower()
        
        if model_type == 'lightgbm':
            try:
                import lightgbm as lgb
                return lgb.LGBMRegressor(
                    n_estimators=self.config.n_estimators,
                    learning_rate=self.config.learning_rate,
                    max_depth=self.config.max_depth,
                    objective='quantile',
                    alpha=quantile,
                    random_state=self.config.random_state,
                    n_jobs=self.config.n_jobs,
                    verbose=-1
                )
            except ImportError:
                pass
        
        # Fallback to sklearn
        try:
            from sklearn.ensemble import GradientBoostingRegressor
            return GradientBoostingRegressor(
                n_estimators=self.config.n_estimators,
                learning_rate=self.config.learning_rate,
                max_depth=self.config.max_depth,
                loss='quantile',
                alpha=quantile,
                random_state=self.config.random_state
            )
        except ImportError:
            raise RuntimeError("No ML library available for quantile regression")
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs
    ) -> 'VolatilityQuantileModel':
        """
        Train quantile models.
        
        Args:
            X: Training features
            y: Training targets
            X_val: Validation features
            y_val: Validation targets
            **kwargs: Additional arguments
        
        Returns:
            self
        """
        X_train = self._prepare_features(X)
        y_train = np.array(y)
        
        # Train a model for each quantile
        for quantile in self.config.quantiles:
            print(f"Training quantile {quantile}...")
            model = self._create_quantile_model(quantile)
            model.fit(X_train, y_train)
            self.quantile_models[quantile] = model
        
        self.is_fitted = True
        return self
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        """
        Predict volatility with quantiles.
        
        Args:
            X: Input features
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult with quantile predictions in metadata
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")
        
        X_pred = self._prepare_features(X)
        
        quantile_preds = {}
        for quantile, model in self.quantile_models.items():
            quantile_preds[quantile] = model.predict(X_pred)
        
        # Median as main prediction
        median_pred = quantile_preds.get(0.5, list(quantile_preds.values())[0])
        
        # Confidence as IQR
        q25 = quantile_preds.get(0.25, median_pred)
        q75 = quantile_preds.get(0.75, median_pred)
        confidence = 1 / (1 + q75 - q25)  # Narrow interval = high confidence
        
        return PredictionResult(
            predictions=median_pred,
            probabilities=None,
            confidence=confidence,
            feature_importance=self.feature_importance,
            metadata={
                'quantile_predictions': quantile_preds,
                'quantiles': self.config.quantiles
            }
        )
    
    def predict_interval(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        lower_quantile: float = 0.1,
        upper_quantile: float = 0.9
    ) -> pd.DataFrame:
        """
        Predict volatility with confidence interval.
        
        Args:
            X: Input features
            lower_quantile: Lower bound quantile
            upper_quantile: Upper bound quantile
        
        Returns:
            DataFrame with predictions and intervals
        """
        result = self.predict(X)
        quantile_preds = result.metadata['quantile_predictions']
        
        # Get bounds (use closest available if exact not present)
        available = sorted(quantile_preds.keys())
        lower_q = min(available, key=lambda x: abs(x - lower_quantile))
        upper_q = min(available, key=lambda x: abs(x - upper_quantile))
        median_q = min(available, key=lambda x: abs(x - 0.5))
        
        return pd.DataFrame({
            'prediction': quantile_preds[median_q],
            'lower_bound': quantile_preds[lower_q],
            'upper_bound': quantile_preds[upper_q],
            'interval_width': quantile_preds[upper_q] - quantile_preds[lower_q]
        })
