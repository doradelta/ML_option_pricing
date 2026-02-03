"""
Inference Pipeline

Production-ready inference for options ML models with
preprocessing, prediction, and postprocessing.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PredictionRequest:
    """Standardized prediction request."""
    symbol: str
    timestamp: datetime
    features: Optional[Dict[str, Any]] = None
    raw_data: Optional[Dict[str, Any]] = None
    request_id: Optional[str] = None
    
    def __post_init__(self):
        if self.request_id is None:
            self.request_id = f"{self.symbol}_{self.timestamp.isoformat()}"


@dataclass
class PredictionResponse:
    """Standardized prediction response."""
    request_id: str
    symbol: str
    timestamp: datetime
    predictions: Dict[str, Any]
    confidence: float
    strategy_recommendation: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


class ModelLoader:
    """
    Handles loading and caching of ML models for production inference.
    """
    
    def __init__(self, model_dir: str = "./models"):
        self.model_dir = Path(model_dir)
        self._model_cache: Dict[str, Any] = {}
        self._model_versions: Dict[str, str] = {}
        
    def load_model(
        self,
        model_name: str,
        version: Optional[str] = None
    ) -> Any:
        """Load a model from disk or cache."""
        cache_key = f"{model_name}_{version or 'latest'}"
        
        if cache_key in self._model_cache:
            logger.debug(f"Using cached model: {cache_key}")
            return self._model_cache[cache_key]
        
        model_path = self._resolve_model_path(model_name, version)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        logger.info(f"Loading model from: {model_path}")
        model = joblib.load(model_path)
        
        self._model_cache[cache_key] = model
        self._model_versions[model_name] = version or "latest"
        
        return model
    
    def _resolve_model_path(
        self,
        model_name: str,
        version: Optional[str]
    ) -> Path:
        """Resolve the path to a model file."""
        if version:
            return self.model_dir / model_name / f"{version}.joblib"
        
        model_dir = self.model_dir / model_name
        if model_dir.exists():
            versions = sorted(model_dir.glob("*.joblib"), reverse=True)
            if versions:
                return versions[0]
        
        return self.model_dir / f"{model_name}.joblib"
    
    def unload_model(self, model_name: str) -> None:
        """Remove a model from cache."""
        keys_to_remove = [
            k for k in self._model_cache.keys()
            if k.startswith(model_name)
        ]
        for key in keys_to_remove:
            del self._model_cache[key]
            logger.info(f"Unloaded model: {key}")
    
    def get_loaded_models(self) -> Dict[str, str]:
        """Get list of currently loaded models and versions."""
        return self._model_versions.copy()
    
    def clear_cache(self) -> None:
        """Clear all cached models."""
        self._model_cache.clear()
        self._model_versions.clear()
        logger.info("Cleared model cache")


class FeaturePreprocessor:
    """
    Preprocesses raw data into model-ready features.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._scaler = None
        self._feature_names: List[str] = []
        
    def load_artifacts(self, artifact_path: str) -> None:
        """Load preprocessing artifacts (scaler, feature list, etc.)."""
        path = Path(artifact_path)
        
        scaler_path = path / "scaler.joblib"
        if scaler_path.exists():
            self._scaler = joblib.load(scaler_path)
            
        features_path = path / "feature_names.joblib"
        if features_path.exists():
            self._feature_names = joblib.load(features_path)
    
    def transform(
        self,
        raw_data: Dict[str, Any]
    ) -> np.ndarray:
        """Transform raw data into feature vector."""
        features = pd.DataFrame([raw_data])
        
        if self._feature_names:
            features = features.reindex(columns=self._feature_names, fill_value=0)
        
        if self._scaler is not None:
            features = self._scaler.transform(features)
        
        return features
    
    def inverse_transform(
        self,
        features: np.ndarray
    ) -> pd.DataFrame:
        """Inverse transform features back to original scale."""
        if self._scaler is not None:
            features = self._scaler.inverse_transform(features)
        
        return pd.DataFrame(features, columns=self._feature_names)


class PredictionPostprocessor:
    """
    Postprocesses model predictions into actionable outputs.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.strategy_thresholds = config.get('strategy_thresholds', {
            'directional': {'high_confidence': 0.7, 'min_confidence': 0.6},
            'volatility': {'high_iv': 0.3, 'low_iv': 0.15},
            'neutral': {'range_bound': 0.02}
        })
    
    def process(
        self,
        predictions: Dict[str, np.ndarray],
        symbol: str
    ) -> Dict[str, Any]:
        """Process raw predictions into structured output."""
        result = {
            'raw_predictions': {},
            'strategy_scores': {},
            'recommended_strategy': None,
            'confidence': 0.0
        }
        
        for model_name, pred in predictions.items():
            if isinstance(pred, np.ndarray):
                result['raw_predictions'][model_name] = pred.tolist()
            else:
                result['raw_predictions'][model_name] = pred
        
        result['strategy_scores'] = self._calculate_strategy_scores(predictions)
        
        best_strategy, confidence = self._select_best_strategy(
            result['strategy_scores']
        )
        result['recommended_strategy'] = best_strategy
        result['confidence'] = confidence
        
        return result
    
    def _calculate_strategy_scores(
        self,
        predictions: Dict[str, Any]
    ) -> Dict[str, float]:
        """Calculate scores for each strategy type."""
        scores = {
            'bull_call_spread': 0.0,
            'bear_put_spread': 0.0,
            'long_straddle': 0.0,
            'short_straddle': 0.0,
            'iron_condor': 0.0,
            'calendar_spread': 0.0,
            'butterfly': 0.0
        }
        
        if 'directional' in predictions:
            dir_pred = predictions['directional']
            if isinstance(dir_pred, np.ndarray) and len(dir_pred) >= 3:
                scores['bull_call_spread'] = float(dir_pred[2])
                scores['bear_put_spread'] = float(dir_pred[0])
                
        if 'volatility' in predictions:
            vol_pred = predictions['volatility']
            if isinstance(vol_pred, (int, float)):
                vol_pred = float(vol_pred)
                if vol_pred > self.strategy_thresholds['volatility']['high_iv']:
                    scores['long_straddle'] = vol_pred
                elif vol_pred < self.strategy_thresholds['volatility']['low_iv']:
                    scores['short_straddle'] = 1 - vol_pred
                    scores['iron_condor'] = 0.8 * (1 - vol_pred)
                    
        if 'regime' in predictions:
            regime_pred = predictions['regime']
            if regime_pred == 'low':
                scores['short_straddle'] *= 1.2
                scores['iron_condor'] *= 1.2
            elif regime_pred == 'high':
                scores['long_straddle'] *= 1.2
                
        return scores
    
    def _select_best_strategy(
        self,
        scores: Dict[str, float]
    ) -> Tuple[str, float]:
        """Select the best strategy based on scores."""
        if not scores or all(v == 0 for v in scores.values()):
            return 'hold', 0.0
            
        best_strategy = max(scores, key=scores.get)
        confidence = scores[best_strategy]
        
        return best_strategy, min(confidence, 1.0)


class InferencePipeline:
    """
    End-to-end inference pipeline for options ML models.
    """
    
    def __init__(
        self,
        model_dir: str = "./models",
        config: Optional[Dict[str, Any]] = None
    ):
        self.config = config or {}
        self.model_loader = ModelLoader(model_dir)
        self.preprocessor = FeaturePreprocessor(config)
        self.postprocessor = PredictionPostprocessor(config)
        
        self._models: Dict[str, Any] = {}
        self._is_initialized = False
        
    def initialize(
        self,
        models_to_load: Optional[List[str]] = None
    ) -> None:
        """Initialize the pipeline by loading models."""
        models_to_load = models_to_load or [
            'directional',
            'volatility',
            'regime',
            'time_spreads',
            'ensemble'
        ]
        
        for model_name in models_to_load:
            try:
                self._models[model_name] = self.model_loader.load_model(model_name)
                logger.info(f"Loaded model: {model_name}")
            except FileNotFoundError:
                logger.warning(f"Model not found: {model_name}")
        
        artifact_path = self.config.get('artifact_path', './models/artifacts')
        try:
            self.preprocessor.load_artifacts(artifact_path)
        except Exception as e:
            logger.warning(f"Could not load preprocessing artifacts: {e}")
        
        self._is_initialized = True
        logger.info("Inference pipeline initialized")
    
    def predict(
        self,
        request: PredictionRequest
    ) -> PredictionResponse:
        """Generate predictions for a request."""
        start_time = datetime.now()
        
        if not self._is_initialized:
            self.initialize()
        
        if request.features is not None:
            features = pd.DataFrame([request.features])
        elif request.raw_data is not None:
            features = self.preprocessor.transform(request.raw_data)
        else:
            raise ValueError("Request must contain either features or raw_data")
        
        predictions = {}
        for model_name, model in self._models.items():
            try:
                if hasattr(model, 'predict_proba'):
                    predictions[model_name] = model.predict_proba(features)[0]
                else:
                    predictions[model_name] = model.predict(features)[0]
            except Exception as e:
                logger.error(f"Prediction failed for {model_name}: {e}")
        
        processed = self.postprocessor.process(predictions, request.symbol)
        
        latency = (datetime.now() - start_time).total_seconds() * 1000
        
        return PredictionResponse(
            request_id=request.request_id,
            symbol=request.symbol,
            timestamp=request.timestamp,
            predictions=processed['raw_predictions'],
            confidence=processed['confidence'],
            strategy_recommendation=processed['recommended_strategy'],
            metadata={'strategy_scores': processed['strategy_scores']},
            latency_ms=latency
        )
    
    def batch_predict(
        self,
        requests: List[PredictionRequest]
    ) -> List[PredictionResponse]:
        """Generate predictions for multiple requests."""
        return [self.predict(req) for req in requests]
    
    def shutdown(self) -> None:
        """Clean up resources."""
        self.model_loader.clear_cache()
        self._models.clear()
        self._is_initialized = False
        logger.info("Inference pipeline shutdown")


class PredictionService:
    """
    High-level service for managing predictions with caching and batching.
    """
    
    def __init__(
        self,
        pipeline: InferencePipeline,
        cache_ttl: int = 60
    ):
        self.pipeline = pipeline
        self.cache_ttl = cache_ttl
        self._cache: Dict[str, Tuple[PredictionResponse, datetime]] = {}
        
    def get_prediction(
        self,
        symbol: str,
        features: Dict[str, Any],
        use_cache: bool = True
    ) -> PredictionResponse:
        """Get prediction for a symbol with optional caching."""
        cache_key = f"{symbol}_{hash(frozenset(features.items()))}"
        
        if use_cache and cache_key in self._cache:
            cached_response, cached_time = self._cache[cache_key]
            age = (datetime.now() - cached_time).total_seconds()
            if age < self.cache_ttl:
                logger.debug(f"Cache hit for {symbol}")
                return cached_response
        
        request = PredictionRequest(
            symbol=symbol,
            timestamp=datetime.now(),
            features=features
        )
        
        response = self.pipeline.predict(request)
        
        self._cache[cache_key] = (response, datetime.now())
        
        return response
    
    def clear_cache(self) -> None:
        """Clear the prediction cache."""
        self._cache.clear()
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            'size': len(self._cache),
            'keys': list(self._cache.keys())
        }
