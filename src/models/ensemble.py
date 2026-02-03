"""
Ensemble Models

Meta-learners and ensemble models for strategy selection.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
import warnings

from .base import (
    BaseModel, ClassificationModel, ModelConfig, PredictionResult
)
from .directional import DirectionalModel, DirectionalConfig
from .volatility import VolatilityModel, VolatilityRegimeModel, VolatilityModelConfig
from .time_spreads import TimeSpreadModel, TimeSpreadConfig


@dataclass
class EnsembleConfig(ModelConfig):
    """Configuration for ensemble models."""
    model_name: str = "strategy_ensemble"
    
    # Ensemble type
    ensemble_type: str = 'stacking'  # 'stacking', 'voting', 'blending'
    
    # Base models
    include_directional: bool = True
    include_volatility: bool = True
    include_time_spreads: bool = True
    include_regime: bool = True
    
    # Meta-learner
    meta_learner_type: str = 'xgboost'
    meta_n_estimators: int = 200
    meta_learning_rate: float = 0.1
    meta_max_depth: int = 4
    
    # Training
    use_oof_predictions: bool = True  # Out-of-fold for stacking
    n_folds: int = 5
    
    # Strategy output
    strategy_classes: List[str] = None
    
    def __post_init__(self):
        if self.strategy_classes is None:
            self.strategy_classes = [
                'long_call', 'long_put',
                'bull_call_spread', 'bear_put_spread',
                'iron_condor', 'iron_butterfly',
                'straddle', 'strangle',
                'calendar_spread', 'diagonal_spread',
                'ratio_spread', 'backspread',
                'neutral'
            ]


class StrategyEnsemble(ClassificationModel):
    """
    Ensemble model for strategy selection.
    
    Combines predictions from multiple specialized models
    to recommend optimal options strategy.
    """
    
    def __init__(self, config: EnsembleConfig = None):
        """
        Initialize StrategyEnsemble.
        
        Args:
            config: EnsembleConfig object
        """
        super().__init__(config or EnsembleConfig())
        self.config: EnsembleConfig = self.config
        
        # Base models
        self.base_models: Dict[str, BaseModel] = {}
        
        # Meta-learner
        self.meta_learner = None
        
        # Strategy mapping
        self.strategy_conditions: Dict[str, Dict[str, Any]] = {}
        
        self._initialize_base_models()
    
    def _initialize_base_models(self) -> None:
        """Initialize base models for the ensemble."""
        if self.config.include_directional:
            try:
                dir_config = DirectionalConfig(
                    n_estimators=300,
                    learning_rate=0.05,
                    random_state=self.config.random_state
                )
                self.base_models['directional'] = DirectionalModel(dir_config)
            except Exception as e:
                warnings.warn(f"Could not initialize directional model: {e}")
        
        if self.config.include_volatility:
            try:
                vol_config = VolatilityModelConfig(
                    n_estimators=300,
                    learning_rate=0.05,
                    random_state=self.config.random_state
                )
                self.base_models['volatility'] = VolatilityModel(vol_config)
            except Exception as e:
                warnings.warn(f"Could not initialize volatility model: {e}")
        
        if self.config.include_regime:
            try:
                regime_config = VolatilityModelConfig(
                    n_regimes=4,
                    random_state=self.config.random_state
                )
                self.base_models['regime'] = VolatilityRegimeModel(regime_config)
            except Exception as e:
                warnings.warn(f"Could not initialize regime model: {e}")
        
        if self.config.include_time_spreads:
            try:
                ts_config = TimeSpreadConfig(
                    n_estimators=300,
                    random_state=self.config.random_state
                )
                self.base_models['time_spreads'] = TimeSpreadModel(ts_config)
            except Exception as e:
                warnings.warn(f"Could not initialize time spreads model: {e}")
        
        # Define strategy conditions
        self._define_strategy_conditions()
    
    def _define_strategy_conditions(self) -> None:
        """Define conditions for each strategy."""
        self.strategy_conditions = {
            'long_call': {
                'direction': ['bullish', 'strong_bullish'],
                'vol_regime': ['low', 'medium'],
                'vol_direction': 'stable_or_increase'
            },
            'long_put': {
                'direction': ['bearish', 'strong_bearish'],
                'vol_regime': ['low', 'medium'],
                'vol_direction': 'stable_or_increase'
            },
            'bull_call_spread': {
                'direction': ['bullish'],
                'vol_regime': ['medium', 'high'],
                'confidence': 'moderate'
            },
            'bear_put_spread': {
                'direction': ['bearish'],
                'vol_regime': ['medium', 'high'],
                'confidence': 'moderate'
            },
            'iron_condor': {
                'direction': ['neutral'],
                'vol_regime': ['low', 'medium'],
                'vol_direction': 'stable_or_decrease'
            },
            'iron_butterfly': {
                'direction': ['neutral'],
                'vol_regime': ['low'],
                'vol_direction': 'decrease',
                'confidence': 'high'
            },
            'straddle': {
                'direction': ['neutral'],
                'vol_regime': ['low'],
                'vol_direction': 'increase',
                'expected_move': 'large'
            },
            'strangle': {
                'direction': ['neutral'],
                'vol_regime': ['low', 'medium'],
                'vol_direction': 'increase'
            },
            'calendar_spread': {
                'direction': ['neutral', 'bullish', 'bearish'],
                'vol_regime': ['low', 'medium'],
                'term_structure': 'contango'
            },
            'diagonal_spread': {
                'direction': ['bullish', 'bearish'],
                'vol_regime': ['medium'],
                'term_structure': 'contango'
            },
            'ratio_spread': {
                'direction': ['bullish', 'bearish'],
                'vol_regime': ['medium', 'high'],
                'skew': 'steep'
            },
            'backspread': {
                'direction': ['bullish', 'bearish'],
                'vol_regime': ['high', 'very_high'],
                'vol_direction': 'increase'
            },
            'neutral': {
                'direction': ['neutral'],
                'confidence': 'low'
            }
        }
    
    def _initialize_meta_learner(self) -> None:
        """Initialize the meta-learner model."""
        meta_type = self.config.meta_learner_type.lower()
        
        if meta_type == 'xgboost':
            try:
                import xgboost as xgb
                self.meta_learner = xgb.XGBClassifier(
                    n_estimators=self.config.meta_n_estimators,
                    learning_rate=self.config.meta_learning_rate,
                    max_depth=self.config.meta_max_depth,
                    objective='multi:softprob',
                    random_state=self.config.random_state,
                    n_jobs=self.config.n_jobs
                )
            except ImportError:
                self._initialize_meta_fallback()
        
        elif meta_type == 'lightgbm':
            try:
                import lightgbm as lgb
                self.meta_learner = lgb.LGBMClassifier(
                    n_estimators=self.config.meta_n_estimators,
                    learning_rate=self.config.meta_learning_rate,
                    max_depth=self.config.meta_max_depth,
                    random_state=self.config.random_state,
                    n_jobs=self.config.n_jobs,
                    verbose=-1
                )
            except ImportError:
                self._initialize_meta_fallback()
        
        else:
            self._initialize_meta_fallback()
    
    def _initialize_meta_fallback(self) -> None:
        """Initialize fallback meta-learner."""
        try:
            from sklearn.ensemble import RandomForestClassifier
            self.meta_learner = RandomForestClassifier(
                n_estimators=self.config.meta_n_estimators,
                max_depth=self.config.meta_max_depth,
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs
            )
        except ImportError:
            raise RuntimeError("No ML library available for meta-learner")
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        y_vol: Optional[np.ndarray] = None,
        y_time: Optional[np.ndarray] = None,
        **kwargs
    ) -> 'StrategyEnsemble':
        """
        Train the strategy ensemble.
        
        Args:
            X: Training features
            y: Strategy labels (or directional labels)
            X_val: Validation features
            y_val: Validation labels
            y_vol: Volatility targets for vol model
            y_time: Time spread targets
            **kwargs: Additional arguments
        
        Returns:
            self
        """
        self.feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else []
        X_train = self._prepare_features(X)
        y_train = np.array(y)
        
        # Encode labels
        if y_train.dtype.kind in ['U', 'O']:
            self.classes_ = sorted(np.unique(y_train))
            label_map = {label: i for i, label in enumerate(self.classes_)}
            y_train = np.array([label_map[label] for label in y_train])
        else:
            self.classes_ = self.config.strategy_classes
        
        self.n_classes_ = len(self.classes_)
        
        # Train base models
        print("Training base models...")
        
        if 'directional' in self.base_models:
            print("  Training directional model...")
            self.base_models['directional'].fit(X, y, X_val, y_val)
        
        if 'volatility' in self.base_models and y_vol is not None:
            print("  Training volatility model...")
            self.base_models['volatility'].fit(X, y_vol)
        
        if 'regime' in self.base_models:
            print("  Training regime model...")
            # Create regime labels from volatility features
            if 'hv_21d' in X.columns if isinstance(X, pd.DataFrame) else False:
                self.base_models['regime'].fit(X, volatility_series=X['hv_21d'])
        
        if 'time_spreads' in self.base_models and y_time is not None:
            print("  Training time spreads model...")
            self.base_models['time_spreads'].fit(X, y_time)
        
        # Generate meta-features
        print("Generating meta-features...")
        meta_features = self._generate_meta_features(X)
        
        # Train meta-learner
        print("Training meta-learner...")
        self._initialize_meta_learner()
        self.meta_learner.fit(meta_features, y_train)
        
        # Feature importance from meta-learner
        if hasattr(self.meta_learner, 'feature_importances_'):
            meta_feature_names = self._get_meta_feature_names()
            if len(meta_feature_names) == len(self.meta_learner.feature_importances_):
                self.feature_importance = dict(
                    zip(meta_feature_names, self.meta_learner.feature_importances_)
                )
        
        self.is_fitted = True
        print("Ensemble training complete!")
        return self
    
    def _generate_meta_features(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        """
        Generate meta-features from base model predictions.
        
        Args:
            X: Input features
        
        Returns:
            Meta-feature array
        """
        meta_features = []
        
        # Directional predictions
        if 'directional' in self.base_models and self.base_models['directional'].is_fitted:
            result = self.base_models['directional'].predict(X, return_labels=False)
            if result.probabilities is not None:
                meta_features.append(result.probabilities)
            else:
                # One-hot encode predictions
                n_classes = self.base_models['directional'].n_classes_
                one_hot = np.zeros((len(result.predictions), n_classes))
                for i, pred in enumerate(result.predictions):
                    one_hot[i, int(pred)] = 1
                meta_features.append(one_hot)
        
        # Volatility predictions
        if 'volatility' in self.base_models and self.base_models['volatility'].is_fitted:
            result = self.base_models['volatility'].predict(X)
            meta_features.append(result.predictions.reshape(-1, 1))
        
        # Regime predictions
        if 'regime' in self.base_models and self.base_models['regime'].is_fitted:
            result = self.base_models['regime'].predict(X)
            if result.probabilities is not None:
                meta_features.append(result.probabilities)
        
        # Time spread predictions
        if 'time_spreads' in self.base_models and self.base_models['time_spreads'].is_fitted:
            result = self.base_models['time_spreads'].predict(X)
            meta_features.append(result.predictions.reshape(-1, 1))
        
        # Combine with original features
        X_array = self._prepare_features(X)
        meta_features.append(X_array)
        
        return np.hstack(meta_features)
    
    def _get_meta_feature_names(self) -> List[str]:
        """Get names for meta-features."""
        names = []
        
        if 'directional' in self.base_models:
            for i in range(self.base_models['directional'].n_classes_):
                names.append(f'dir_prob_{i}')
        
        if 'volatility' in self.base_models:
            names.append('vol_pred')
        
        if 'regime' in self.base_models:
            for i in range(self.base_models['regime'].n_classes_):
                names.append(f'regime_prob_{i}')
        
        if 'time_spreads' in self.base_models:
            names.append('time_spread_pred')
        
        names.extend(self.feature_names)
        
        return names
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        """
        Predict optimal strategy.
        
        Args:
            X: Input features
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult object
        """
        if not self.is_fitted:
            raise RuntimeError("Ensemble must be fitted first")
        
        # Generate meta-features
        meta_features = self._generate_meta_features(X)
        
        # Predict with meta-learner
        predictions = self.meta_learner.predict(meta_features)
        
        probabilities = None
        confidence = None
        if hasattr(self.meta_learner, 'predict_proba'):
            probabilities = self.meta_learner.predict_proba(meta_features)
            confidence = probabilities.max(axis=1)
        
        # Convert to labels
        if isinstance(self.classes_[0], str):
            predictions = np.array([self.classes_[int(i)] for i in predictions])
        
        return PredictionResult(
            predictions=predictions,
            probabilities=probabilities,
            confidence=confidence,
            feature_importance=self.feature_importance,
            metadata={'base_models': list(self.base_models.keys())}
        )
    
    def get_strategy_breakdown(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> pd.DataFrame:
        """
        Get detailed breakdown of strategy recommendations.
        
        Args:
            X: Input features
        
        Returns:
            DataFrame with strategy breakdown
        """
        result = self.predict(X)
        
        df = pd.DataFrame({
            'recommended_strategy': result.predictions,
            'confidence': result.confidence
        })
        
        # Add base model predictions
        if 'directional' in self.base_models and self.base_models['directional'].is_fitted:
            dir_result = self.base_models['directional'].predict(X)
            df['direction'] = dir_result.predictions
            df['direction_conf'] = dir_result.confidence
        
        if 'regime' in self.base_models and self.base_models['regime'].is_fitted:
            regime_result = self.base_models['regime'].predict(X)
            df['vol_regime'] = regime_result.predictions
        
        if 'volatility' in self.base_models and self.base_models['volatility'].is_fitted:
            vol_result = self.base_models['volatility'].predict(X)
            df['vol_prediction'] = vol_result.predictions
        
        return df


class MetaLearner(ClassificationModel):
    """
    Meta-learner for combining predictions from multiple models.
    
    Uses stacking or blending to combine base model outputs.
    """
    
    def __init__(self, config: EnsembleConfig = None):
        """
        Initialize MetaLearner.
        
        Args:
            config: EnsembleConfig object
        """
        super().__init__(config or EnsembleConfig())
        self.config: EnsembleConfig = self.config
        
        self.base_models: List[BaseModel] = []
        self.meta_model = None
        self.blend_weights: np.ndarray = None
    
    def add_base_model(self, model: BaseModel) -> None:
        """
        Add a base model to the meta-learner.
        
        Args:
            model: BaseModel instance
        """
        self.base_models.append(model)
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs
    ) -> 'MetaLearner':
        """
        Train the meta-learner.
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features
            y_val: Validation labels
            **kwargs: Additional arguments
        
        Returns:
            self
        """
        if len(self.base_models) == 0:
            raise ValueError("No base models added")
        
        self.feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else []
        y_train = np.array(y)
        
        # Encode labels
        if y_train.dtype.kind in ['U', 'O']:
            self.classes_ = sorted(np.unique(y_train))
            label_map = {label: i for i, label in enumerate(self.classes_)}
            y_train = np.array([label_map[label] for label in y_train])
        else:
            self.classes_ = list(range(len(np.unique(y_train))))
        
        self.n_classes_ = len(self.classes_)
        
        ensemble_type = self.config.ensemble_type.lower()
        
        if ensemble_type == 'stacking':
            self._fit_stacking(X, y_train)
        elif ensemble_type == 'blending':
            self._fit_blending(X, y_train, X_val, y_val)
        elif ensemble_type == 'voting':
            self._fit_voting(X, y_train)
        else:
            raise ValueError(f"Unknown ensemble type: {ensemble_type}")
        
        self.is_fitted = True
        return self
    
    def _fit_stacking(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray
    ) -> None:
        """Fit using stacking with out-of-fold predictions."""
        try:
            from sklearn.model_selection import KFold
        except ImportError:
            warnings.warn("sklearn not available, using simple blending")
            return self._fit_voting(X, y)
        
        X_array = self._prepare_features(X)
        n_samples = X_array.shape[0]
        n_models = len(self.base_models)
        
        # Generate OOF predictions
        oof_preds = np.zeros((n_samples, n_models * self.n_classes_))
        
        kf = KFold(n_splits=self.config.n_folds, shuffle=True, random_state=self.config.random_state)
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_array)):
            print(f"  Fold {fold + 1}/{self.config.n_folds}")
            
            if isinstance(X, pd.DataFrame):
                X_train_fold = X.iloc[train_idx]
                X_val_fold = X.iloc[val_idx]
            else:
                X_train_fold = X_array[train_idx]
                X_val_fold = X_array[val_idx]
            
            y_train_fold = y[train_idx]
            
            for i, model in enumerate(self.base_models):
                # Clone and fit model
                model.fit(X_train_fold, y_train_fold)
                
                # Get OOF predictions
                result = model.predict(X_val_fold)
                if result.probabilities is not None:
                    oof_preds[val_idx, i*self.n_classes_:(i+1)*self.n_classes_] = result.probabilities
        
        # Train meta-model on OOF predictions
        self._initialize_meta_model()
        self.meta_model.fit(oof_preds, y)
        
        # Retrain base models on full data
        for model in self.base_models:
            model.fit(X, y)
    
    def _fit_blending(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray,
        X_val: Union[pd.DataFrame, np.ndarray],
        y_val: np.ndarray
    ) -> None:
        """Fit using blending with holdout set."""
        if X_val is None or y_val is None:
            return self._fit_stacking(X, y)
        
        X_array = self._prepare_features(X)
        
        # Train base models
        for model in self.base_models:
            model.fit(X, y)
        
        # Generate blend features from validation predictions
        blend_features = self._generate_blend_features(X_val)
        
        # Train meta-model
        self._initialize_meta_model()
        self.meta_model.fit(blend_features, np.array(y_val))
    
    def _fit_voting(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: np.ndarray
    ) -> None:
        """Fit using simple voting."""
        # Train base models
        for model in self.base_models:
            model.fit(X, y)
        
        # Equal weights
        self.blend_weights = np.ones(len(self.base_models)) / len(self.base_models)
    
    def _initialize_meta_model(self) -> None:
        """Initialize the meta-model."""
        meta_type = self.config.meta_learner_type.lower()
        
        if meta_type == 'xgboost':
            try:
                import xgboost as xgb
                self.meta_model = xgb.XGBClassifier(
                    n_estimators=self.config.meta_n_estimators,
                    learning_rate=self.config.meta_learning_rate,
                    max_depth=self.config.meta_max_depth,
                    random_state=self.config.random_state
                )
                return
            except ImportError:
                pass
        
        try:
            from sklearn.linear_model import LogisticRegression
            self.meta_model = LogisticRegression(
                random_state=self.config.random_state,
                max_iter=1000
            )
        except ImportError:
            raise RuntimeError("No ML library available for meta-model")
    
    def _generate_blend_features(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        """Generate blend features from base model predictions."""
        features = []
        
        for model in self.base_models:
            result = model.predict(X)
            if result.probabilities is not None:
                features.append(result.probabilities)
            else:
                # One-hot encode
                one_hot = np.zeros((len(result.predictions), self.n_classes_))
                for i, pred in enumerate(result.predictions):
                    one_hot[i, int(pred)] = 1
                features.append(one_hot)
        
        return np.hstack(features)
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        """
        Predict using the meta-learner.
        
        Args:
            X: Input features
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult object
        """
        if not self.is_fitted:
            raise RuntimeError("MetaLearner must be fitted first")
        
        if self.config.ensemble_type == 'voting':
            return self._predict_voting(X)
        
        # Generate blend features
        blend_features = self._generate_blend_features(X)
        
        # Predict with meta-model
        predictions = self.meta_model.predict(blend_features)
        
        probabilities = None
        confidence = None
        if hasattr(self.meta_model, 'predict_proba'):
            probabilities = self.meta_model.predict_proba(blend_features)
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
    
    def _predict_voting(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> PredictionResult:
        """Predict using weighted voting."""
        all_probs = []
        
        for model, weight in zip(self.base_models, self.blend_weights):
            result = model.predict(X)
            if result.probabilities is not None:
                all_probs.append(result.probabilities * weight)
        
        # Weighted average
        if all_probs:
            avg_probs = np.sum(all_probs, axis=0)
            predictions = avg_probs.argmax(axis=1)
            confidence = avg_probs.max(axis=1)
        else:
            # Fall back to majority voting
            all_preds = [model.predict(X).predictions for model in self.base_models]
            all_preds = np.array(all_preds)
            predictions = []
            for i in range(all_preds.shape[1]):
                votes = all_preds[:, i]
                predictions.append(np.bincount(votes.astype(int)).argmax())
            predictions = np.array(predictions)
            avg_probs = None
            confidence = None
        
        # Convert to labels
        if isinstance(self.classes_[0], str):
            predictions = np.array([self.classes_[int(i)] for i in predictions])
        
        return PredictionResult(
            predictions=predictions,
            probabilities=avg_probs,
            confidence=confidence,
            feature_importance=self.feature_importance
        )
