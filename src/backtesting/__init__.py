"""
Backtesting Module

Realistic options strategy backtesting with Greeks, slippage, and commissions.
"""

from .engine import BacktestEngine, BacktestConfig
from .positions import Position, OptionLeg, PositionManager
from .execution import ExecutionSimulator, SlippageModel, CommissionModel
from .metrics import PerformanceMetrics, RiskMetrics, StrategyAnalyzer
from .greeks import GreeksMonitor, GreeksRisk

__all__ = [
    "BacktestEngine",
    "BacktestConfig",
    "Position",
    "OptionLeg",
    "PositionManager",
    "ExecutionSimulator",
    "SlippageModel",
    "CommissionModel",
    "PerformanceMetrics",
    "RiskMetrics",
    "StrategyAnalyzer",
    "GreeksMonitor",
    "GreeksRisk"
]
