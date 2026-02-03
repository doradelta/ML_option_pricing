"""
Directional Prediction Models

Models for predicting directional moves (bullish/bearish/neutral).
Used for vertical spreads and directional strategies.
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
class DirectionalConfig(ModelConfig):
    """Configuration for directional prediction models."""
    model_name: str = "directional_model"
    
    # Model type
    model_type: str = 'xgboost'  # 'xgboost', 'lightgbm', 'catboost', 'random_forest'
    
    # XGBoost parameters
    xgb_params: Dict[str, Any] = None
    
    # LightGBM parameters
    lgb_params: Dict[str, Any] = None
    
    # CatBoost parameters
    cat_params: Dict[str, Any] = None
    
    # Training
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 6
    
    # Regularization
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1
    
    # Classification
    n_classes: int = 5  # strong_bearish, bearish, neutral, bullish, strong_bullish
    class_labels: List[str] = None
    
    # Sample weighting
    use_sample_weights: bool = True
    weight_method: str = 'balanced'
    
    def __post_init__(self):
        if self.class_labels is None:
            if self.n_classes == 5:
                self.class_labels = [
                    'strong_bearish', 'bearish', 'neutral',
                    'bullish', 'strong_bullish'
                ]
            elif self.n_classes == 3:
                self.class_labels = ['bearish', 'neutral', 'bullish']
            else:
                self.class_labels = [str(i) for i in range(self.n_classes)]
        
        if self.xgb_params is None:
            self.xgb_params = {
                'n_estimators': self.n_estimators,
                'learning_rate': self.learning_rate,
                'max_depth': self.max_depth,
                'reg_alpha': self.reg_alpha,
                'reg_lambda': self.reg_lambda,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'objective': 'multi:softprob',
                'eval_metric': 'mlogloss',
                'random_state': self.random_state,
                'n_jobs': self.n_jobs
            }
        
        if self.lgb_params is None:
            self.lgb_params = {
                'n_estimators': self.n_estimators,
                'learning_rate': self.learning_rate,
                'max_depth': self.max_depth,
                'reg_alpha': self.reg_alpha,
                'reg_lambda': self.reg_lambda,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'objective': 'multiclass',
                'metric': 'multi_logloss',
                'random_state': self.random_state,
                'n_jobs': self.n_jobs,
                'verbose': -1
            }
        
        if self.cat_params is None:
            self.cat_params = {
                'iterations': self.n_estimators,
                'learning_rate': self.learning_rate,
                'depth': self.max_depth,
                'l2_leaf_reg': self.reg_lambda,
                'random_state': self.random_state,
                'thread_count': self.n_jobs,
                'verbose': False
            }


class DirectionalModel(ClassificationModel):
    """
    Model for predicting directional price movement.
    
    Uses gradient boosting for multi-class classification:
    - Strong Bearish: < -3%
    - Bearish: -3% to -0.5%
    - Neutral: -0.5% to +0.5%
    - Bullish: +0.5% to +3%
    - Strong Bullish: > +3%
    """
    
    def __init__(self, config: DirectionalConfig = None):
        """
        Initialize DirectionalModel.
        
        Args:
            config: DirectionalConfig object
        """
        super().__init__(config or DirectionalConfig())
        self.config: DirectionalConfig = self.config
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """Initialize the underlying model based on config."""
        model_type = self.config.model_type.lower()
        
        if model_type == 'xgboost':
            try:
                import xgboost as xgb
                self.model = xgb.XGBClassifier(**self.config.xgb_params)
            except ImportError:
                warnings.warn("XGBoost not available, falling back to RandomForest")
                self._initialize_fallback()
        
        elif model_type == 'lightgbm':
            try:
                import lightgbm as lgb
                self.model = lgb.LGBMClassifier(**self.config.lgb_params)
            except ImportError:
                warnings.warn("LightGBM not available, falling back to RandomForest")
                self._initialize_fallback()
        
        elif model_type == 'catboost':
            try:
                from catboost import CatBoostClassifier
                self.model = CatBoostClassifier(**self.config.cat_params)
            except ImportError:
                warnings.warn("CatBoost not available, falling back to RandomForest")
                self._initialize_fallback()
        
        else:
            self._initialize_fallback()
    
    def _initialize_fallback(self) -> None:
        """Initialize fallback RandomForest model."""
        try:
            from sklearn.ensemble import RandomForestClassifier
            
            self.model = RandomForestClassifier(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs
            )
            self.config.model_type = 'random_forest'
        except ImportError:
            raise RuntimeError("No suitable ML library available")
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs
    ) -> 'DirectionalModel':
        """
        Train the directional model.
        
        Args:
            X: Training features
            y: Training targets (class labels or indices)
            X_val: Validation features
            y_val: Validation targets
            **kwargs: Additional training arguments
        
        Returns:
            self
        """
        X_train = self._prepare_features(X)
        y_train = np.array(y)
        
        # Encode string labels to integers
        if y_train.dtype.kind in ['U', 'O']:
            self.classes_ = sorted(np.unique(y_train))
            self.n_classes_ = len(self.classes_)
            label_map = {label: i for i, label in enumerate(self.classes_)}
            y_train = np.array([label_map[label] for label in y_train])
        else:
            self.classes_ = list(range(self.config.n_classes))
            self.n_classes_ = self.config.n_classes
        
        # Compute sample weights
        sample_weights = None
        if self.config.use_sample_weights:
            sample_weights = compute_sample_weights(y_train, self.config.weight_method)
        
        # Prepare validation data
        eval_set = None
        if X_val is not None and y_val is not None:
            X_val = self._prepare_features(X_val)
            y_val_encoded = np.array(y_val)
            
            if y_val_encoded.dtype.kind in ['U', 'O']:
                label_map = {label: i for i, label in enumerate(self.classes_)}
                y_val_encoded = np.array([label_map[label] for label in y_val_encoded])
            
            eval_set = [(X_val, y_val_encoded)]
        
        # Train model
        model_type = self.config.model_type.lower()
        
        if model_type in ['xgboost', 'lightgbm']:
            fit_params = {
                'sample_weight': sample_weights,
            }
            if eval_set:
                fit_params['eval_set'] = eval_set
            
            if model_type == 'xgboost':
                fit_params['verbose'] = self.config.verbose > 0
            
            self.model.fit(X_train, y_train, **fit_params)
            
        elif model_type == 'catboost':
            fit_params = {
                'sample_weight': sample_weights,
            }
            if eval_set:
                fit_params['eval_set'] = eval_set
            
            self.model.fit(X_train, y_train, **fit_params)
            
        else:  # RandomForest
            self.model.fit(X_train, y_train, sample_weight=sample_weights)
        
        # Extract feature importance
        self._extract_feature_importance()
        
        self.is_fitted = True
        return self
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        return_labels: bool = True,
        **kwargs
    ) -> PredictionResult:
        """
        Make directional predictions.
        
        Args:
            X: Input features
            return_labels: Return class labels instead of indices
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult object
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        X_pred = self._prepare_features(X)
        
        # Get predictions
        y_pred = self.model.predict(X_pred)
        
        # Get probabilities
        probabilities = None
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X_pred)
        
        # Calculate confidence
        confidence = None
        if probabilities is not None:
            confidence = probabilities.max(axis=1)
        
        # Convert to labels
        if return_labels and hasattr(self, 'classes_') and len(self.classes_) > 0:
            if isinstance(self.classes_[0], str):
                y_pred = np.array([self.classes_[int(i)] for i in y_pred])
        
        return PredictionResult(
            predictions=y_pred,
            probabilities=probabilities,
            confidence=confidence,
            feature_importance=self.feature_importance,
            metadata={
                'model_type': self.config.model_type,
                'n_classes': self.n_classes_,
                'classes': self.classes_
            }
        )
    
    def _extract_feature_importance(self) -> None:
        """Extract feature importance from the model."""
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
            
            if len(self.feature_names) == len(importance):
                self.feature_importance = dict(zip(self.feature_names, importance))
            else:
                self.feature_importance = {
                    f'feature_{i}': imp for i, imp in enumerate(importance)
                }
    
    def predict_direction_signal(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        bullish_threshold: float = 0.6,
        bearish_threshold: float = 0.6
    ) -> pd.DataFrame:
        """
        Generate trading signals based on directional predictions.
        
        Args:
            X: Input features
            bullish_threshold: Probability threshold for bullish signals
            bearish_threshold: Probability threshold for bearish signals
        
        Returns:
            DataFrame with signals and confidence
        """
        result = self.predict(X, return_labels=True)
        
        # Aggregate bullish/bearish probabilities
        bullish_prob = 0
        bearish_prob = 0
        
        if result.probabilities is not None:
            # Sum probabilities for bullish classes (indices 3, 4)
            bullish_prob = result.probabilities[:, -2:].sum(axis=1)
            # Sum probabilities for bearish classes (indices 0, 1)
            bearish_prob = result.probabilities[:, :2].sum(axis=1)
        
        # Generate signals
        signals = []
        for i in range(len(result.predictions)):
            if bullish_prob[i] >= bullish_threshold:
                signals.append('LONG')
            elif bearish_prob[i] >= bearish_threshold:
                signals.append('SHORT')
            else:
                signals.append('NEUTRAL')
        
        return pd.DataFrame({
            'prediction': result.predictions,
            'signal': signals,
            'bullish_prob': bullish_prob,
            'bearish_prob': bearish_prob,
            'confidence': result.confidence
        })


class DirectionalEnsemble(ClassificationModel):
    """
    Ensemble of directional models using different algorithms.
    
    Combines XGBoost, LightGBM, and CatBoost predictions.
    """
    
    def __init__(self, config: DirectionalConfig = None):
        """
        Initialize DirectionalEnsemble.
        
        Args:
            config: DirectionalConfig object
        """
        super().__init__(config or DirectionalConfig())
        self.config: DirectionalConfig = self.config
        self.models: Dict[str, DirectionalModel] = {}
        self.weights: Dict[str, float] = {}
        
        # Initialize ensemble members
        self._initialize_ensemble()
    
    def _initialize_ensemble(self) -> None:
        """Initialize ensemble member models."""
        model_types = ['xgboost', 'lightgbm', 'catboost']
        
        for model_type in model_types:
            try:
                config = DirectionalConfig(
                    model_type=model_type,
                    n_classes=self.config.n_classes,
                    class_labels=self.config.class_labels,
                    n_estimators=self.config.n_estimators,
                    learning_rate=self.config.learning_rate,
                    random_state=self.config.random_state
                )
                model = DirectionalModel(config)
                self.models[model_type] = model
                self.weights[model_type] = 1.0 / 3  # Equal weights initially
            except Exception as e:
                warnings.warn(f"Could not initialize {model_type}: {e}")
        
        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v / total_weight for k, v in self.weights.items()}
    
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        optimize_weights: bool = True,
        **kwargs
    ) -> 'DirectionalEnsemble':
        """
        Train all ensemble members.
        
        Args:
            X: Training features
            y: Training targets
            X_val: Validation features
            y_val: Validation targets
            optimize_weights: Whether to optimize ensemble weights
            **kwargs: Additional training arguments
        
        Returns:
            self
        """
        self.feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else []
        
        # Train each model
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X, y, X_val, y_val, **kwargs)
        
        # Optimize weights using validation set
        if optimize_weights and X_val is not None and y_val is not None:
            self._optimize_weights(X_val, y_val)
        
        # Store classes from first model
        first_model = list(self.models.values())[0]
        self.classes_ = first_model.classes_
        self.n_classes_ = first_model.n_classes_
        
        # Aggregate feature importance
        self._aggregate_feature_importance()
        
        self.is_fitted = True
        return self
    
    def _optimize_weights(
        self,
        X_val: Union[pd.DataFrame, np.ndarray],
        y_val: Union[pd.Series, np.ndarray]
    ) -> None:
        """
        Optimize ensemble weights using validation performance.
        
        Args:
            X_val: Validation features
            y_val: Validation targets
        """
        scores = {}
        
        for name, model in self.models.items():
            metrics = model.compute_metrics(X_val, y_val)
            scores[name] = metrics.get('f1_weighted', 0.5)
        
        # Softmax of scores
        total = sum(np.exp(s) for s in scores.values())
        self.weights = {k: np.exp(v) / total for k, v in scores.items()}
        
        print(f"Optimized weights: {self.weights}")
    
    def _aggregate_feature_importance(self) -> None:
        """Aggregate feature importance from all models."""
        combined = {}
        
        for name, model in self.models.items():
            weight = self.weights.get(name, 1.0 / len(self.models))
            
            for feature, importance in model.feature_importance.items():
                if feature not in combined:
                    combined[feature] = 0
                combined[feature] += importance * weight
        
        self.feature_importance = combined
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        aggregation: str = 'weighted_average',
        **kwargs
    ) -> PredictionResult:
        """
        Make ensemble predictions.
        
        Args:
            X: Input features
            aggregation: How to aggregate predictions
                - 'weighted_average': Weighted average of probabilities
                - 'voting': Majority voting
                - 'max_confidence': Use prediction from most confident model
            **kwargs: Additional arguments
        
        Returns:
            PredictionResult object
        """
        if not self.is_fitted:
            raise RuntimeError("Ensemble must be fitted before prediction")
        
        # Get predictions from all models
        all_probs = []
        all_preds = []
        
        for name, model in self.models.items():
            result = model.predict(X, return_labels=False)
            all_preds.append(result.predictions)
            if result.probabilities is not None:
                all_probs.append((name, result.probabilities))
        
        if aggregation == 'weighted_average' and all_probs:
            # Weighted average of probabilities
            weighted_probs = np.zeros_like(all_probs[0][1])
            
            for name, probs in all_probs:
                weight = self.weights.get(name, 1.0 / len(all_probs))
                weighted_probs += probs * weight
            
            predictions = weighted_probs.argmax(axis=1)
            probabilities = weighted_probs
            confidence = weighted_probs.max(axis=1)
        
        elif aggregation == 'voting':
            # Majority voting
            all_preds_array = np.array(all_preds)
            predictions = []
            
            for i in range(all_preds_array.shape[1]):
                votes = all_preds_array[:, i]
                predictions.append(np.bincount(votes.astype(int)).argmax())
            
            predictions = np.array(predictions)
            probabilities = all_probs[0][1] if all_probs else None
            confidence = None
        
        elif aggregation == 'max_confidence' and all_probs:
            # Use most confident prediction
            best_probs = all_probs[0][1]
            best_conf = best_probs.max(axis=1)
            
            for name, probs in all_probs[1:]:
                conf = probs.max(axis=1)
                mask = conf > best_conf
                best_probs[mask] = probs[mask]
                best_conf[mask] = conf[mask]
            
            predictions = best_probs.argmax(axis=1)
            probabilities = best_probs
            confidence = best_conf
        
        else:
            # Fallback to first model
            result = list(self.models.values())[0].predict(X)
            return result
        
        # Convert to labels
        if hasattr(self, 'classes_') and isinstance(self.classes_[0], str):
            predictions = np.array([self.classes_[int(i)] for i in predictions])
        
        return PredictionResult(
            predictions=predictions,
            probabilities=probabilities,
            confidence=confidence,
            feature_importance=self.feature_importance,
            metadata={
                'aggregation': aggregation,
                'weights': self.weights,
                'models': list(self.models.keys())
            }
        )
    
    def get_model_disagreement(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        """
        Calculate disagreement between ensemble members.
        
        High disagreement indicates uncertainty.
        
        Args:
            X: Input features
        
        Returns:
            Array of disagreement scores (0-1)
        """
        all_preds = []
        
        for model in self.models.values():
            result = model.predict(X, return_labels=False)
            all_preds.append(result.predictions)
        
        all_preds = np.array(all_preds)
        
        # Calculate entropy of predictions
        disagreement = []
        for i in range(all_preds.shape[1]):
            preds = all_preds[:, i]
            unique, counts = np.unique(preds, return_counts=True)
            probs = counts / len(preds)
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            disagreement.append(entropy / np.log(len(self.models)))  # Normalize
        
        return np.array(disagreement)


class BinaryDirectionalModel(ClassificationModel):
    """
    Simplified binary model for up/down prediction.
    
    Useful for simpler directional strategies.
    """
    
    def __init__(self, config: DirectionalConfig = None):
        """
        Initialize BinaryDirectionalModel.
        
        Args:
            config: DirectionalConfig object
        """
        config = config or DirectionalConfig()
        config.n_classes = 2
        config.class_labels = ['down', 'up']
        super().__init__(config)
        self.config: DirectionalConfig = self.config
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """Initialize the underlying binary classifier."""
        model_type = self.config.model_type.lower()
        
        # Modify params for binary classification
        if model_type == 'xgboost':
            try:
                import xgboost as xgb
                params = self.config.xgb_params.copy()
                params['objective'] = 'binary:logistic'
                params['eval_metric'] = 'logloss'
                self.model = xgb.XGBClassifier(**params)
            except ImportError:
                self._initialize_fallback()
        
        elif model_type == 'lightgbm':
            try:
                import lightgbm as lgb
                params = self.config.lgb_params.copy()
                params['objective'] = 'binary'
                params['metric'] = 'binary_logloss'
                self.model = lgb.LGBMClassifier(**params)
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
                random_state=self.config.random_state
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
    ) -> 'BinaryDirectionalModel':
        """Train the binary classifier."""
        X_train = self._prepare_features(X)
        y_train = np.array(y).astype(int)
        
        self.classes_ = [0, 1]
        self.n_classes_ = 2
        
        # Sample weights
        sample_weights = None
        if self.config.use_sample_weights:
            sample_weights = compute_sample_weights(y_train, self.config.weight_method)
        
        # Prepare validation
        eval_set = None
        if X_val is not None and y_val is not None:
            X_val = self._prepare_features(X_val)
            eval_set = [(X_val, np.array(y_val).astype(int))]
        
        # Fit
        if hasattr(self.model, 'fit'):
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
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        """Make binary predictions."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted first")
        
        X_pred = self._prepare_features(X)
        
        predictions = self.model.predict(X_pred)
        probabilities = None
        confidence = None
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X_pred)
            confidence = probabilities.max(axis=1)
        
        return PredictionResult(
            predictions=predictions,
            probabilities=probabilities,
            confidence=confidence,
            feature_importance=self.feature_importance
        )
    
    def predict_with_threshold(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Predict with custom probability threshold.
        
        Args:
            X: Input features
            threshold: Probability threshold for positive class
        
        Returns:
            Binary predictions
        """
        result = self.predict(X)
        
        if result.probabilities is not None:
            return (result.probabilities[:, 1] >= threshold).astype(int)
        
        return result.predictions
