"""
Base Model Classes

Abstract base classes and utilities for all prediction models.
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
import pickle
import warnings


@dataclass
class ModelConfig:
    """Base configuration for all models."""
    model_name: str = "base_model"
    random_state: int = 42
    n_jobs: int = -1
    verbose: int = 1
    
    # Training
    early_stopping_rounds: int = 50
    validation_fraction: float = 0.1
    
    # Feature selection
    feature_selection: bool = True
    n_features: int = 50
    
    # Cross-validation
    n_cv_folds: int = 5
    
    # Calibration
    calibrate_probabilities: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items()}
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'ModelConfig':
        """Create config from dictionary."""
        return cls(**d)


@dataclass
class PredictionResult:
    """Container for model predictions."""
    predictions: np.ndarray
    probabilities: Optional[np.ndarray] = None
    confidence: Optional[np.ndarray] = None
    feature_importance: Optional[Dict[str, float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame."""
        data = {'prediction': self.predictions}
        
        if self.probabilities is not None:
            for i in range(self.probabilities.shape[1]):
                data[f'prob_class_{i}'] = self.probabilities[:, i]
        
        if self.confidence is not None:
            data['confidence'] = self.confidence
        
        return pd.DataFrame(data)


class BaseModel(ABC):
    """
    Abstract base class for all prediction models.
    """
    
    def __init__(self, config: ModelConfig = None):
        """
        Initialize BaseModel.
        
        Args:
            config: ModelConfig object
        """
        self.config = config or ModelConfig()
        self.model = None
        self.feature_names: List[str] = []
        self.feature_importance: Dict[str, float] = {}
        self.is_fitted: bool = False
        self.training_history: Dict[str, List[float]] = {}
        self.metadata: Dict[str, Any] = {}
    
    @abstractmethod
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs
    ) -> 'BaseModel':
        """
        Train the model.
        
        Args:
            X: Training features
            y: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            **kwargs: Additional training arguments
        
        Returns:
            self
        """
        pass
    
    @abstractmethod
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        """
        Make predictions.
        
        Args:
            X: Input features
            **kwargs: Additional prediction arguments
        
        Returns:
            PredictionResult object
        """
        pass
    
    def predict_proba(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> np.ndarray:
        """
        Predict class probabilities (for classification models).
        
        Args:
            X: Input features
            **kwargs: Additional arguments
        
        Returns:
            Array of probabilities
        """
        result = self.predict(X, **kwargs)
        if result.probabilities is not None:
            return result.probabilities
        raise NotImplementedError("Model does not support probability predictions")
    
    def _prepare_features(
        self,
        X: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        """
        Prepare features for model input.
        
        Args:
            X: Input features
        
        Returns:
            Numpy array of features
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            return X.values
        return X
    
    def get_feature_importance(
        self,
        top_n: int = 20
    ) -> Dict[str, float]:
        """
        Get feature importance scores.
        
        Args:
            top_n: Number of top features to return
        
        Returns:
            Dictionary of feature names to importance scores
        """
        if not self.feature_importance:
            return {}
        
        sorted_importance = dict(
            sorted(
                self.feature_importance.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:top_n]
        )
        
        return sorted_importance
    
    def save(self, path: str) -> None:
        """
        Save model to disk.
        
        Args:
            path: Output path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'config': self.config,
                'feature_names': self.feature_names,
                'feature_importance': self.feature_importance,
                'is_fitted': self.is_fitted,
                'training_history': self.training_history,
                'metadata': self.metadata
            }, f)
        
        print(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'BaseModel':
        """
        Load model from disk.
        
        Args:
            path: Input path
        
        Returns:
            Loaded model instance
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls(config=data['config'])
        instance.model = data['model']
        instance.feature_names = data['feature_names']
        instance.feature_importance = data['feature_importance']
        instance.is_fitted = data['is_fitted']
        instance.training_history = data.get('training_history', {})
        instance.metadata = data.get('metadata', {})
        
        return instance
    
    def cross_validate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        n_splits: int = None,
        scoring: str = 'accuracy'
    ) -> Dict[str, Any]:
        """
        Perform cross-validation.
        
        Args:
            X: Features
            y: Targets
            n_splits: Number of CV splits
            scoring: Scoring metric
        
        Returns:
            Dictionary with CV results
        """
        n_splits = n_splits or self.config.n_cv_folds
        
        try:
            from sklearn.model_selection import TimeSeriesSplit, cross_val_score
            
            tscv = TimeSeriesSplit(n_splits=n_splits)
            
            scores = cross_val_score(
                self.model,
                X,
                y,
                cv=tscv,
                scoring=scoring,
                n_jobs=self.config.n_jobs
            )
            
            return {
                'scores': scores.tolist(),
                'mean': float(scores.mean()),
                'std': float(scores.std()),
                'metric': scoring
            }
        except ImportError:
            warnings.warn("sklearn not available for cross-validation")
            return {}
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(fitted={self.is_fitted})"


class ClassificationModel(BaseModel):
    """
    Base class for classification models.
    """
    
    def __init__(self, config: ModelConfig = None):
        super().__init__(config)
        self.classes_: List[Any] = []
        self.n_classes_: int = 0
    
    @abstractmethod
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs
    ) -> 'ClassificationModel':
        pass
    
    @abstractmethod
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        pass
    
    def calibrate(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        method: str = 'isotonic'
    ) -> 'ClassificationModel':
        """
        Calibrate probability predictions.
        
        Args:
            X: Calibration features
            y: Calibration targets
            method: Calibration method ('isotonic' or 'sigmoid')
        
        Returns:
            self
        """
        try:
            from sklearn.calibration import CalibratedClassifierCV
            
            calibrated_model = CalibratedClassifierCV(
                self.model,
                method=method,
                cv='prefit'
            )
            calibrated_model.fit(X, y)
            self.model = calibrated_model
            
            print(f"Model calibrated using {method} method")
        except ImportError:
            warnings.warn("sklearn not available for calibration")
        
        return self
    
    def compute_metrics(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            X: Features
            y: True labels
        
        Returns:
            Dictionary of metrics
        """
        result = self.predict(X)
        y_pred = result.predictions
        
        try:
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score,
                f1_score, log_loss, cohen_kappa_score
            )
            
            metrics = {
                'accuracy': accuracy_score(y, y_pred),
                'precision_weighted': precision_score(y, y_pred, average='weighted', zero_division=0),
                'recall_weighted': recall_score(y, y_pred, average='weighted', zero_division=0),
                'f1_weighted': f1_score(y, y_pred, average='weighted', zero_division=0),
                'cohen_kappa': cohen_kappa_score(y, y_pred)
            }
            
            if result.probabilities is not None:
                try:
                    metrics['log_loss'] = log_loss(y, result.probabilities)
                except ValueError:
                    pass
            
            return metrics
        except ImportError:
            return {'accuracy': (y_pred == y).mean()}


class RegressionModel(BaseModel):
    """
    Base class for regression models.
    """
    
    @abstractmethod
    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
        **kwargs
    ) -> 'RegressionModel':
        pass
    
    @abstractmethod
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        **kwargs
    ) -> PredictionResult:
        pass
    
    def compute_metrics(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compute regression metrics.
        
        Args:
            X: Features
            y: True values
        
        Returns:
            Dictionary of metrics
        """
        result = self.predict(X)
        y_pred = result.predictions
        
        try:
            from sklearn.metrics import (
                mean_squared_error, mean_absolute_error,
                r2_score, mean_absolute_percentage_error
            )
            
            return {
                'mse': mean_squared_error(y, y_pred),
                'rmse': np.sqrt(mean_squared_error(y, y_pred)),
                'mae': mean_absolute_error(y, y_pred),
                'r2': r2_score(y, y_pred),
                'mape': mean_absolute_percentage_error(y, y_pred) * 100
            }
        except ImportError:
            return {
                'mse': ((y - y_pred) ** 2).mean(),
                'mae': np.abs(y - y_pred).mean()
            }


class ModelRegistry:
    """
    Registry for managing multiple models.
    """
    
    def __init__(self):
        self._models: Dict[str, BaseModel] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
    
    def register(
        self,
        name: str,
        model: BaseModel,
        metadata: Dict[str, Any] = None
    ) -> None:
        """
        Register a model.
        
        Args:
            name: Model name
            model: Model instance
            metadata: Optional metadata
        """
        self._models[name] = model
        self._metadata[name] = metadata or {}
        self._metadata[name]['registered_at'] = datetime.now().isoformat()
        
        print(f"Registered model: {name}")
    
    def get(self, name: str) -> BaseModel:
        """
        Get a registered model.
        
        Args:
            name: Model name
        
        Returns:
            Model instance
        """
        if name not in self._models:
            raise KeyError(f"Model not found: {name}")
        return self._models[name]
    
    def list_models(self) -> List[str]:
        """List all registered model names."""
        return list(self._models.keys())
    
    def remove(self, name: str) -> None:
        """Remove a model from the registry."""
        if name in self._models:
            del self._models[name]
            del self._metadata[name]
            print(f"Removed model: {name}")
    
    def save_all(self, directory: str) -> None:
        """
        Save all models to a directory.
        
        Args:
            directory: Output directory
        """
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        
        for name, model in self._models.items():
            model_path = path / f"{name}.pkl"
            model.save(str(model_path))
        
        # Save metadata
        metadata_path = path / "registry_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(self._metadata, f, indent=2, default=str)
        
        print(f"Saved {len(self._models)} models to {directory}")
    
    def load_all(self, directory: str, model_class: type = None) -> None:
        """
        Load all models from a directory.
        
        Args:
            directory: Input directory
            model_class: Class to use for loading (if None, uses BaseModel)
        """
        path = Path(directory)
        
        # Load metadata
        metadata_path = path / "registry_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                self._metadata = json.load(f)
        
        # Load models
        for model_file in path.glob("*.pkl"):
            name = model_file.stem
            if name == "registry_metadata":
                continue
            
            cls = model_class or BaseModel
            model = cls.load(str(model_file))
            self._models[name] = model
        
        print(f"Loaded {len(self._models)} models from {directory}")


# Utility functions

def compute_sample_weights(
    y: Union[pd.Series, np.ndarray],
    method: str = 'balanced'
) -> np.ndarray:
    """
    Compute sample weights for imbalanced classes.
    
    Args:
        y: Target labels
        method: Weighting method ('balanced', 'sqrt', or custom)
    
    Returns:
        Array of sample weights
    """
    if isinstance(y, pd.Series):
        y = y.values
    
    classes, counts = np.unique(y, return_counts=True)
    n_samples = len(y)
    n_classes = len(classes)
    
    if method == 'balanced':
        class_weights = n_samples / (n_classes * counts)
    elif method == 'sqrt':
        class_weights = np.sqrt(n_samples / (n_classes * counts))
    else:
        class_weights = np.ones(n_classes)
    
    weight_map = dict(zip(classes, class_weights))
    sample_weights = np.array([weight_map[label] for label in y])
    
    return sample_weights


def create_purged_cv_splits(
    n_samples: int,
    n_splits: int = 5,
    embargo_pct: float = 0.01
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create purged k-fold cross-validation splits.
    
    Prevents leakage in time-series data by adding embargo periods.
    
    Args:
        n_samples: Number of samples
        n_splits: Number of splits
        embargo_pct: Embargo as percentage of test size
    
    Returns:
        List of (train_indices, test_indices) tuples
    """
    splits = []
    fold_size = n_samples // n_splits
    embargo_size = int(fold_size * embargo_pct)
    
    for i in range(n_splits):
        test_start = i * fold_size
        test_end = min((i + 1) * fold_size, n_samples)
        
        # Train indices (before test)
        train_before = np.arange(0, max(0, test_start - embargo_size))
        
        # Train indices (after test)
        train_after = np.arange(
            min(test_end + embargo_size, n_samples),
            n_samples
        )
        
        train_indices = np.concatenate([train_before, train_after])
        test_indices = np.arange(test_start, test_end)
        
        if len(train_indices) > 0 and len(test_indices) > 0:
            splits.append((train_indices, test_indices))
    
    return splits
