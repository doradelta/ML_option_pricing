"""
Time Spread Prediction Models

Models for predicting optimal timing for calendar spreads,
diagonal spreads, and other time-based strategies.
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
class TimeSpreadConfig(ModelConfig):
    """Configuration for time spread models."""
    model_name: str = "time_spread_model"
    
    # Model type
    model_type: str = 'xgboost'
    
    # Time spread types
    spread_types: List[str] = None
    
    # Term structure features
    include_term_structure: bool = True
    include_theta_decay: bool = True
    include_iv_term_premium: bool = True
    
    # Model parameters
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 6
    
    # Calendar spread specific
    near_dte_range: Tuple[int, int] = (7, 30)
    far_dte_range: Tuple[int, int] = (30, 90)
    
    def __post_init__(self):
        if self.spread_types is None:
            self.spread_types = [
                'calendar_call', 'calendar_put',
                'diagonal_call', 'diagonal_put',
                'double_diagonal', 'double_calendar'
            ]


class TimeSpreadModel(RegressionModel):
    """
    Model for predicting time spread profitability.
    
    Focuses on:
    - IV term structure changes
    - Theta decay differentials
    - Optimal entry/exit timing
    """
    
    def __init__(self, config: TimeSpreadConfig = None):
        """
        Initialize TimeSpreadModel.
        
        Args:
            config: TimeSpreadConfig object
        """
        super().__init__(config or TimeSpreadConfig())
        self.config: TimeSpreadConfig = self.config
        self._initialize_model()
        
        # Spread-specific models
        self.spread_models: Dict[str, Any] = {}
    
    def _initialize_model(self) -> None:
        """Initialize the regression model."""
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
        spread_type: str = None,
        **kwargs
    ) -> 'TimeSpreadModel':
        """
        Train the time spread model.
        
        Args:
            X: Training features
            y: Training targets (spread P&L or return)
            X_val: Validation features
            y_val: Validation targets
            spread_type: Specific spread type to train (None = general)
            **kwargs: Additional arguments
        
        Returns:
            self
        """
        X_train = self._prepare_features(X)
        y_train = np.array(y)
        
        if spread_type:
            # Train model for specific spread
            model = self.model_class(**self.model_params)
            
            fit_params = {}
            if X_val is not None and y_val is not None:
                X_val_prep = self._prepare_features(X_val)
                if self.config.model_type in ['xgboost', 'lightgbm']:
                    fit_params['eval_set'] = [(X_val_prep, np.array(y_val))]
            
            model.fit(X_train, y_train, **fit_params)
            self.spread_models[spread_type] = model
        else:
            # Train general model
            self.model = self.model_class(**self.model_params)
            
            fit_params = {}
            if X_val is not None and y_val is not None:
                X_val_prep = self._prepare_features(X_val)
                if self.config.model_type in ['xgboost', 'lightgbm']:
                    fit_params['eval_set'] = [(X_val_prep, np.array(y_val))]
            
            self.model.fit(X_train, y_train, **fit_params)
        
        # Extract feature importance
        self._extract_feature_importance()
        
        self.is_fitted = True
        return self
    
    def _extract_feature_importance(self) -> None:
        """Extract feature importance."""
        models = list(self.spread_models.values()) if self.spread_models else [self.model]
        
        combined = {}
        for model in models:
            if model and hasattr(model, 'feature_importances_'):
                for i, imp in enumerate(model.feature_importances_):
                    name = self.feature_names[i] if i < len(self.feature_names) else f'f{i}'
                    if name not in combined:
                        combined[name] = 0
                    combined[name] += imp / len(models)
        
        self.feature_importance = combined
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        spread_type: str = None,
        **kwargs
    ) -> PredictionResult:
        """
        Predict time spread returns.
        
        Args:
            X: Input features
            spread_type: Specific spread type (None = use general model)
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult object
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")
        
        X_pred = self._prepare_features(X)
        
        if spread_type and spread_type in self.spread_models:
            predictions = self.spread_models[spread_type].predict(X_pred)
        elif self.model is not None:
            predictions = self.model.predict(X_pred)
        else:
            # Use first available model
            model = list(self.spread_models.values())[0]
            predictions = model.predict(X_pred)
        
        return PredictionResult(
            predictions=predictions,
            probabilities=None,
            confidence=None,
            feature_importance=self.feature_importance,
            metadata={'spread_type': spread_type}
        )
    
    def predict_spread_signals(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        min_return_threshold: float = 5.0,
        max_return_threshold: float = 15.0
    ) -> pd.DataFrame:
        """
        Generate calendar spread trading signals.
        
        Args:
            X: Input features
            min_return_threshold: Minimum expected return for entry
            max_return_threshold: Return threshold for aggressive entry
        
        Returns:
            DataFrame with signals and expected returns
        """
        results = {}
        
        # Predict for each spread type
        for spread_type in self.config.spread_types:
            if spread_type in self.spread_models or self.model is not None:
                result = self.predict(X, spread_type=spread_type)
                results[spread_type] = result.predictions
        
        if not results:
            result = self.predict(X)
            results['general'] = result.predictions
        
        # Find best spread
        df = pd.DataFrame(results)
        df['best_spread'] = df.idxmax(axis=1)
        df['expected_return'] = df.max(axis=1)
        
        # Generate signals
        signals = []
        for ret in df['expected_return']:
            if ret >= max_return_threshold:
                signals.append('STRONG_BUY')
            elif ret >= min_return_threshold:
                signals.append('BUY')
            elif ret <= -min_return_threshold:
                signals.append('AVOID')
            else:
                signals.append('NEUTRAL')
        
        df['signal'] = signals
        
        return df


class CalendarPredictor(ClassificationModel):
    """
    Classifier for calendar spread entry/exit timing.
    
    Predicts optimal conditions for:
    - Entry: IV term structure conditions
    - Exit: Before near-term expiration
    - Adjustment: Rolling decisions
    """
    
    def __init__(self, config: TimeSpreadConfig = None):
        """
        Initialize CalendarPredictor.
        
        Args:
            config: TimeSpreadConfig object
        """
        super().__init__(config or TimeSpreadConfig())
        self.config: TimeSpreadConfig = self.config
        self._initialize_model()
        
        # Action classes
        self.action_labels = ['hold', 'enter', 'exit', 'roll', 'adjust']
    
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
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs
    ) -> 'CalendarPredictor':
        """
        Train the calendar action predictor.
        
        Args:
            X: Training features
            y: Training action labels
            X_val: Validation features
            y_val: Validation labels
            **kwargs: Additional arguments
        
        Returns:
            self
        """
        X_train = self._prepare_features(X)
        y_train = np.array(y)
        
        # Encode string labels
        if y_train.dtype.kind in ['U', 'O']:
            self.classes_ = sorted(np.unique(y_train))
            label_map = {label: i for i, label in enumerate(self.classes_)}
            y_train = np.array([label_map[label] for label in y_train])
        else:
            self.classes_ = self.action_labels[:len(np.unique(y_train))]
        
        self.n_classes_ = len(self.classes_)
        
        # Sample weights
        sample_weights = compute_sample_weights(y_train, 'balanced')
        
        # Fit
        fit_params = {'sample_weight': sample_weights}
        
        if X_val is not None and y_val is not None:
            X_val_prep = self._prepare_features(X_val)
            y_val_encoded = np.array(y_val)
            if y_val_encoded.dtype.kind in ['U', 'O']:
                label_map = {l: i for i, l in enumerate(self.classes_)}
                y_val_encoded = np.array([label_map[l] for l in y_val_encoded])
            
            if self.config.model_type in ['xgboost', 'lightgbm']:
                fit_params['eval_set'] = [(X_val_prep, y_val_encoded)]
        
        self.model.fit(X_train, y_train, **fit_params)
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            if len(self.feature_names) == len(self.model.feature_importances_):
                self.feature_importance = dict(
                    zip(self.feature_names, self.model.feature_importances_)
                )
        
        self.is_fitted = True
        return self
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        """
        Predict calendar spread actions.
        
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
            feature_importance=self.feature_importance
        )
    
    def get_action_probabilities(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> pd.DataFrame:
        """
        Get probability for each action.
        
        Args:
            X: Input features
        
        Returns:
            DataFrame with action probabilities
        """
        result = self.predict(X)
        
        df = pd.DataFrame({
            'recommended_action': result.predictions,
            'confidence': result.confidence
        })
        
        if result.probabilities is not None:
            for i, action in enumerate(self.classes_):
                df[f'prob_{action}'] = result.probabilities[:, i]
        
        return df


class TermStructureModel(RegressionModel):
    """
    Model for predicting IV term structure changes.
    
    Predicts:
    - Term structure slope changes
    - Contango/backwardation transitions
    - Optimal roll timing
    """
    
    def __init__(self, config: TimeSpreadConfig = None):
        """
        Initialize TermStructureModel.
        
        Args:
            config: TimeSpreadConfig object
        """
        super().__init__(config or TimeSpreadConfig())
        self.config: TimeSpreadConfig = self.config
        self._initialize_models()
    
    def _initialize_models(self) -> None:
        """Initialize regression models for term structure components."""
        model_type = self.config.model_type.lower()
        
        if model_type == 'xgboost':
            try:
                import xgboost as xgb
                self.model_class = xgb.XGBRegressor
                self.model_params = {
                    'n_estimators': self.config.n_estimators,
                    'learning_rate': self.config.learning_rate,
                    'max_depth': self.config.max_depth,
                    'random_state': self.config.random_state,
                    'n_jobs': self.config.n_jobs
                }
            except ImportError:
                self._initialize_fallback()
        else:
            self._initialize_fallback()
        
        self.slope_model = None
        self.curvature_model = None
    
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
        y_slope: Union[pd.Series, np.ndarray],
        y_curvature: Union[pd.Series, np.ndarray] = None,
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_slope_val: Optional[Union[pd.Series, np.ndarray]] = None,
        y_curvature_val: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs
    ) -> 'TermStructureModel':
        """
        Train term structure models.
        
        Args:
            X: Training features
            y_slope: Term structure slope targets
            y_curvature: Term structure curvature targets (optional)
            X_val: Validation features
            y_slope_val: Validation slope targets
            y_curvature_val: Validation curvature targets
            **kwargs: Additional arguments
        
        Returns:
            self
        """
        X_train = self._prepare_features(X)
        
        # Train slope model
        print("Training slope model...")
        self.slope_model = self.model_class(**self.model_params)
        
        fit_params = {}
        if X_val is not None and y_slope_val is not None:
            X_val_prep = self._prepare_features(X_val)
            if self.config.model_type == 'xgboost':
                fit_params['eval_set'] = [(X_val_prep, np.array(y_slope_val))]
        
        self.slope_model.fit(X_train, np.array(y_slope), **fit_params)
        
        # Train curvature model if targets provided
        if y_curvature is not None:
            print("Training curvature model...")
            self.curvature_model = self.model_class(**self.model_params)
            
            fit_params = {}
            if X_val is not None and y_curvature_val is not None:
                X_val_prep = self._prepare_features(X_val)
                if self.config.model_type == 'xgboost':
                    fit_params['eval_set'] = [(X_val_prep, np.array(y_curvature_val))]
            
            self.curvature_model.fit(X_train, np.array(y_curvature), **fit_params)
        
        # Feature importance from slope model
        if hasattr(self.slope_model, 'feature_importances_'):
            if len(self.feature_names) == len(self.slope_model.feature_importances_):
                self.feature_importance = dict(
                    zip(self.feature_names, self.slope_model.feature_importances_)
                )
        
        self.is_fitted = True
        return self
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        """
        Predict term structure changes.
        
        Args:
            X: Input features
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult with slope and curvature predictions
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")
        
        X_pred = self._prepare_features(X)
        
        slope_pred = self.slope_model.predict(X_pred)
        
        curvature_pred = None
        if self.curvature_model is not None:
            curvature_pred = self.curvature_model.predict(X_pred)
        
        return PredictionResult(
            predictions=slope_pred,
            probabilities=None,
            confidence=None,
            feature_importance=self.feature_importance,
            metadata={
                'slope_predictions': slope_pred,
                'curvature_predictions': curvature_pred
            }
        )
    
    def predict_regime_transition(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        current_slope: Union[float, np.ndarray]
    ) -> pd.DataFrame:
        """
        Predict term structure regime transitions.
        
        Args:
            X: Input features
            current_slope: Current term structure slope
        
        Returns:
            DataFrame with transition predictions
        """
        result = self.predict(X)
        predicted_slope = result.predictions
        
        if isinstance(current_slope, (int, float)):
            current_slope = np.full_like(predicted_slope, current_slope)
        
        slope_change = predicted_slope - current_slope
        
        # Determine regime
        current_regime = np.where(
            current_slope > 0, 'contango',
            np.where(current_slope < 0, 'backwardation', 'flat')
        )
        
        predicted_regime = np.where(
            predicted_slope > 0, 'contango',
            np.where(predicted_slope < 0, 'backwardation', 'flat')
        )
        
        # Transition signal
        transitions = []
        for i in range(len(predicted_slope)):
            if current_regime[i] != predicted_regime[i]:
                transitions.append(f'{current_regime[i]}_to_{predicted_regime[i]}')
            else:
                transitions.append('no_change')
        
        return pd.DataFrame({
            'current_slope': current_slope,
            'predicted_slope': predicted_slope,
            'slope_change': slope_change,
            'current_regime': current_regime,
            'predicted_regime': predicted_regime,
            'transition': transitions
        })
