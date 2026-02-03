"""
Deployment Module

Provides production-ready inference pipelines, API endpoints,
model serving, and monitoring capabilities.
"""

from .inference import InferencePipeline, ModelLoader, PredictionService
from .api import create_app, OptionsAPI
from .monitoring import PerformanceMonitor, DriftDetector, AlertManager

__all__ = [
    # Inference
    'InferencePipeline',
    'ModelLoader',
    'PredictionService',
    
    # API
    'create_app',
    'OptionsAPI',
    
    # Monitoring
    'PerformanceMonitor',
    'DriftDetector',
    'AlertManager',
]
