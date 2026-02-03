"""
Options ML Project

A machine learning framework for options strategy prediction
based on Natenberg's "Option Volatility and Pricing".

Modules:
    - data_collection: Fetch options chains, prices, and macro data
    - feature_engineering: Compute volatility, price action, and regime features
    - models: ML models for directional, volatility, and strategy prediction
    - backtesting: Position management, execution, and performance analysis
    - visualization: Payoff diagrams and strategy animations
    - deployment: Inference pipeline, API, and monitoring
"""

__version__ = "1.0.0"
__author__ = "Options ML Team"

from . import data_collection
from . import feature_engineering
from . import models
from . import backtesting
from . import visualization
from . import deployment

__all__ = [
    "data_collection",
    "feature_engineering", 
    "models",
    "backtesting",
    "visualization",
    "deployment",
]
