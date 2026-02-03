"""
Monitoring Module

Production monitoring for model performance, data drift,
and system health with alerting capabilities.
"""

import logging
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class MetricPoint:
    """A single metric data point."""
    name: str
    value: float
    timestamp: datetime
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class Alert:
    """An alert triggered by monitoring."""
    severity: str  # 'info', 'warning', 'critical'
    title: str
    message: str
    timestamp: datetime
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    threshold: Optional[float] = None
    acknowledged: bool = False


class MetricsCollector:
    """
    Collects and stores metrics with time-series capabilities.
    """
    
    def __init__(self, max_history: int = 10000):
        self.max_history = max_history
        self._metrics: Dict[str, deque] = {}
        
    def record(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None
    ) -> None:
        """Record a metric value."""
        if name not in self._metrics:
            self._metrics[name] = deque(maxlen=self.max_history)
        
        point = MetricPoint(
            name=name,
            value=value,
            timestamp=datetime.now(),
            tags=tags or {}
        )
        self._metrics[name].append(point)
    
    def get_metric(
        self,
        name: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> List[MetricPoint]:
        """Get metric values within a time range."""
        if name not in self._metrics:
            return []
        
        points = list(self._metrics[name])
        
        if start_time:
            points = [p for p in points if p.timestamp >= start_time]
        if end_time:
            points = [p for p in points if p.timestamp <= end_time]
            
        return points
    
    def get_metric_stats(
        self,
        name: str,
        window_minutes: int = 60
    ) -> Dict[str, float]:
        """Get statistical summary of a metric."""
        start_time = datetime.now() - timedelta(minutes=window_minutes)
        points = self.get_metric(name, start_time=start_time)
        
        if not points:
            return {}
        
        values = [p.value for p in points]
        
        return {
            'count': len(values),
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'p50': np.percentile(values, 50),
            'p95': np.percentile(values, 95),
            'p99': np.percentile(values, 99)
        }
    
    def list_metrics(self) -> List[str]:
        """List all recorded metric names."""
        return list(self._metrics.keys())


class PerformanceMonitor:
    """
    Monitors model performance in production.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.metrics = MetricsCollector()
        
        # Performance thresholds
        self.thresholds = config.get('thresholds', {
            'latency_p99_ms': 100,
            'error_rate_pct': 1.0,
            'prediction_confidence_min': 0.5,
            'throughput_min_rps': 10
        })
        
        # Track prediction outcomes
        self._predictions: List[Dict[str, Any]] = []
        self._outcomes: List[Dict[str, Any]] = []
        
    def record_prediction(
        self,
        request_id: str,
        symbol: str,
        prediction: Any,
        confidence: float,
        latency_ms: float
    ) -> None:
        """Record a prediction for monitoring."""
        self.metrics.record('prediction_latency_ms', latency_ms)
        self.metrics.record('prediction_confidence', confidence)
        
        self._predictions.append({
            'request_id': request_id,
            'symbol': symbol,
            'prediction': prediction,
            'confidence': confidence,
            'latency_ms': latency_ms,
            'timestamp': datetime.now()
        })
    
    def record_outcome(
        self,
        request_id: str,
        actual_outcome: Any,
        pnl: float
    ) -> None:
        """Record actual outcome for a prediction."""
        pred = next(
            (p for p in self._predictions if p['request_id'] == request_id),
            None
        )
        
        if pred:
            self._outcomes.append({
                'request_id': request_id,
                'prediction': pred['prediction'],
                'actual': actual_outcome,
                'pnl': pnl,
                'timestamp': datetime.now()
            })
            
            # Record accuracy metrics
            is_correct = self._evaluate_accuracy(pred['prediction'], actual_outcome)
            self.metrics.record('prediction_accuracy', float(is_correct))
            self.metrics.record('prediction_pnl', pnl)
    
    def _evaluate_accuracy(
        self,
        prediction: Any,
        actual: Any
    ) -> bool:
        """Evaluate if prediction was correct."""
        if isinstance(prediction, dict) and isinstance(actual, dict):
            if 'direction' in prediction and 'direction' in actual:
                return prediction['direction'] == actual['direction']
        return prediction == actual
    
    def record_error(
        self,
        error_type: str,
        error_message: str
    ) -> None:
        """Record an error."""
        self.metrics.record('errors', 1, tags={'type': error_type})
        logger.error(f"Prediction error ({error_type}): {error_message}")
    
    def get_performance_summary(
        self,
        window_minutes: int = 60
    ) -> Dict[str, Any]:
        """Get performance summary for the specified window."""
        latency_stats = self.metrics.get_metric_stats(
            'prediction_latency_ms',
            window_minutes
        )
        confidence_stats = self.metrics.get_metric_stats(
            'prediction_confidence',
            window_minutes
        )
        accuracy_stats = self.metrics.get_metric_stats(
            'prediction_accuracy',
            window_minutes
        )
        pnl_stats = self.metrics.get_metric_stats(
            'prediction_pnl',
            window_minutes
        )
        
        return {
            'window_minutes': window_minutes,
            'latency': latency_stats,
            'confidence': confidence_stats,
            'accuracy': accuracy_stats,
            'pnl': pnl_stats,
            'prediction_count': latency_stats.get('count', 0),
            'timestamp': datetime.now().isoformat()
        }
    
    def check_health(self) -> Tuple[str, List[str]]:
        """Check system health against thresholds."""
        issues = []
        
        latency_stats = self.metrics.get_metric_stats('prediction_latency_ms', 5)
        if latency_stats.get('p99', 0) > self.thresholds['latency_p99_ms']:
            issues.append(
                f"High latency: p99={latency_stats['p99']:.1f}ms "
                f"(threshold={self.thresholds['latency_p99_ms']}ms)"
            )
        
        confidence_stats = self.metrics.get_metric_stats('prediction_confidence', 5)
        if confidence_stats.get('mean', 1) < self.thresholds['prediction_confidence_min']:
            issues.append(
                f"Low confidence: mean={confidence_stats['mean']:.2f} "
                f"(threshold={self.thresholds['prediction_confidence_min']})"
            )
        
        if issues:
            return 'degraded', issues
        return 'healthy', []


class DriftDetector:
    """
    Detects data drift and concept drift in production.
    """
    
    def __init__(
        self,
        reference_window: int = 1000,
        detection_window: int = 100,
        significance_level: float = 0.05
    ):
        self.reference_window = reference_window
        self.detection_window = detection_window
        self.significance_level = significance_level
        
        self._reference_data: Dict[str, deque] = {}
        self._current_data: Dict[str, deque] = {}
        self._drift_history: List[Dict[str, Any]] = []
        
    def update(
        self,
        feature_name: str,
        value: float
    ) -> Optional[Dict[str, Any]]:
        """Update drift detection with new data point."""
        # Initialize queues if needed
        if feature_name not in self._reference_data:
            self._reference_data[feature_name] = deque(
                maxlen=self.reference_window
            )
            self._current_data[feature_name] = deque(
                maxlen=self.detection_window
            )
        
        # Add to current window
        self._current_data[feature_name].append(value)
        
        # Check if we have enough data
        if len(self._reference_data[feature_name]) < self.reference_window * 0.5:
            self._reference_data[feature_name].append(value)
            return None
        
        # Detect drift if current window is full
        if len(self._current_data[feature_name]) >= self.detection_window:
            drift_result = self._detect_drift(feature_name)
            
            if drift_result['is_drift']:
                self._drift_history.append({
                    'feature': feature_name,
                    'timestamp': datetime.now(),
                    **drift_result
                })
                return drift_result
            
            # Update reference if no drift
            self._reference_data[feature_name].append(value)
        
        return None
    
    def _detect_drift(
        self,
        feature_name: str
    ) -> Dict[str, Any]:
        """Detect drift using statistical tests."""
        reference = list(self._reference_data[feature_name])
        current = list(self._current_data[feature_name])
        
        # Kolmogorov-Smirnov test
        ks_statistic, ks_pvalue = stats.ks_2samp(reference, current)
        
        # Population Stability Index
        psi = self._calculate_psi(reference, current)
        
        # Jensen-Shannon divergence
        js_divergence = self._calculate_js_divergence(reference, current)
        
        is_drift = (
            ks_pvalue < self.significance_level or
            psi > 0.25 or  # PSI > 0.25 indicates significant shift
            js_divergence > 0.1
        )
        
        return {
            'is_drift': is_drift,
            'ks_statistic': ks_statistic,
            'ks_pvalue': ks_pvalue,
            'psi': psi,
            'js_divergence': js_divergence,
            'reference_mean': np.mean(reference),
            'current_mean': np.mean(current),
            'mean_shift': np.mean(current) - np.mean(reference)
        }
    
    def _calculate_psi(
        self,
        reference: List[float],
        current: List[float],
        n_bins: int = 10
    ) -> float:
        """Calculate Population Stability Index."""
        # Create bins based on reference distribution
        _, bin_edges = np.histogram(reference, bins=n_bins)
        
        # Calculate proportions
        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        cur_counts, _ = np.histogram(current, bins=bin_edges)
        
        ref_props = (ref_counts + 1) / (len(reference) + n_bins)
        cur_props = (cur_counts + 1) / (len(current) + n_bins)
        
        # Calculate PSI
        psi = np.sum((cur_props - ref_props) * np.log(cur_props / ref_props))
        
        return psi
    
    def _calculate_js_divergence(
        self,
        reference: List[float],
        current: List[float],
        n_bins: int = 10
    ) -> float:
        """Calculate Jensen-Shannon divergence."""
        all_data = reference + current
        _, bin_edges = np.histogram(all_data, bins=n_bins)
        
        ref_hist, _ = np.histogram(reference, bins=bin_edges, density=True)
        cur_hist, _ = np.histogram(current, bins=bin_edges, density=True)
        
        # Add small epsilon to avoid log(0)
        ref_hist = ref_hist + 1e-10
        cur_hist = cur_hist + 1e-10
        
        # Normalize
        ref_hist = ref_hist / ref_hist.sum()
        cur_hist = cur_hist / cur_hist.sum()
        
        # Calculate JS divergence
        m = 0.5 * (ref_hist + cur_hist)
        js = 0.5 * (stats.entropy(ref_hist, m) + stats.entropy(cur_hist, m))
        
        return js
    
    def get_drift_report(self) -> Dict[str, Any]:
        """Get comprehensive drift report."""
        recent_drifts = [
            d for d in self._drift_history
            if d['timestamp'] > datetime.now() - timedelta(hours=24)
        ]
        
        features_with_drift = list(set(d['feature'] for d in recent_drifts))
        
        return {
            'total_drifts_24h': len(recent_drifts),
            'features_with_drift': features_with_drift,
            'recent_drifts': recent_drifts[-10:],
            'timestamp': datetime.now().isoformat()
        }


class AlertManager:
    """
    Manages alerts and notifications for monitoring.
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None
    ):
        self.config = config or {}
        self._alerts: List[Alert] = []
        self._handlers: List[Callable[[Alert], None]] = []
        
        # Alert deduplication
        self._recent_alerts: Dict[str, datetime] = {}
        self.dedup_window_seconds = config.get('dedup_window_seconds', 300)
        
    def add_handler(
        self,
        handler: Callable[[Alert], None]
    ) -> None:
        """Add an alert handler."""
        self._handlers.append(handler)
    
    def trigger_alert(
        self,
        severity: str,
        title: str,
        message: str,
        metric_name: Optional[str] = None,
        metric_value: Optional[float] = None,
        threshold: Optional[float] = None
    ) -> Optional[Alert]:
        """Trigger an alert."""
        # Check for duplicate
        alert_key = f"{severity}:{title}:{metric_name}"
        if alert_key in self._recent_alerts:
            last_alert = self._recent_alerts[alert_key]
            if (datetime.now() - last_alert).total_seconds() < self.dedup_window_seconds:
                logger.debug(f"Deduplicated alert: {title}")
                return None
        
        alert = Alert(
            severity=severity,
            title=title,
            message=message,
            timestamp=datetime.now(),
            metric_name=metric_name,
            metric_value=metric_value,
            threshold=threshold
        )
        
        self._alerts.append(alert)
        self._recent_alerts[alert_key] = datetime.now()
        
        # Log alert
        log_level = {
            'info': logging.INFO,
            'warning': logging.WARNING,
            'critical': logging.ERROR
        }.get(severity, logging.INFO)
        logger.log(log_level, f"Alert [{severity}]: {title} - {message}")
        
        # Notify handlers
        for handler in self._handlers:
            try:
                handler(alert)
            except Exception as e:
                logger.error(f"Alert handler error: {e}")
        
        return alert
    
    def acknowledge_alert(self, alert_index: int) -> bool:
        """Acknowledge an alert."""
        if 0 <= alert_index < len(self._alerts):
            self._alerts[alert_index].acknowledged = True
            return True
        return False
    
    def get_active_alerts(
        self,
        severity: Optional[str] = None,
        include_acknowledged: bool = False
    ) -> List[Alert]:
        """Get active alerts."""
        alerts = self._alerts
        
        if not include_acknowledged:
            alerts = [a for a in alerts if not a.acknowledged]
        
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        
        return alerts
    
    def get_alert_summary(self) -> Dict[str, Any]:
        """Get summary of alerts."""
        active = self.get_active_alerts()
        
        by_severity = {}
        for alert in active:
            by_severity[alert.severity] = by_severity.get(alert.severity, 0) + 1
        
        return {
            'total_active': len(active),
            'by_severity': by_severity,
            'recent': [
                {
                    'severity': a.severity,
                    'title': a.title,
                    'timestamp': a.timestamp.isoformat()
                }
                for a in active[-5:]
            ]
        }


class ModelMonitor:
    """
    Comprehensive model monitoring combining performance and drift detection.
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None
    ):
        self.config = config or {}
        
        self.performance = PerformanceMonitor(config)
        self.drift_detector = DriftDetector()
        self.alerts = AlertManager(config)
        
        # Set up automatic alerting
        self._setup_auto_alerts()
        
    def _setup_auto_alerts(self) -> None:
        """Set up automatic alerts based on thresholds."""
        pass  # Configured via periodic health checks
    
    def record_prediction(
        self,
        request_id: str,
        symbol: str,
        features: Dict[str, float],
        prediction: Any,
        confidence: float,
        latency_ms: float
    ) -> None:
        """Record a prediction with all monitoring aspects."""
        # Performance monitoring
        self.performance.record_prediction(
            request_id, symbol, prediction, confidence, latency_ms
        )
        
        # Drift detection for key features
        for feature_name, value in features.items():
            drift_result = self.drift_detector.update(feature_name, value)
            
            if drift_result and drift_result['is_drift']:
                self.alerts.trigger_alert(
                    severity='warning',
                    title=f'Data Drift Detected: {feature_name}',
                    message=f"PSI={drift_result['psi']:.3f}, "
                            f"Mean shift={drift_result['mean_shift']:.4f}",
                    metric_name=f'drift_{feature_name}',
                    metric_value=drift_result['psi']
                )
    
    def check_health(self) -> Dict[str, Any]:
        """Comprehensive health check."""
        perf_status, perf_issues = self.performance.check_health()
        drift_report = self.drift_detector.get_drift_report()
        alert_summary = self.alerts.get_alert_summary()
        
        # Determine overall status
        if perf_status == 'degraded' or alert_summary['by_severity'].get('critical', 0) > 0:
            overall_status = 'unhealthy'
        elif drift_report['total_drifts_24h'] > 5 or alert_summary['by_severity'].get('warning', 0) > 3:
            overall_status = 'degraded'
        else:
            overall_status = 'healthy'
        
        return {
            'overall_status': overall_status,
            'performance': {
                'status': perf_status,
                'issues': perf_issues
            },
            'drift': drift_report,
            'alerts': alert_summary,
            'timestamp': datetime.now().isoformat()
        }
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get data for monitoring dashboard."""
        return {
            'health': self.check_health(),
            'performance': self.performance.get_performance_summary(60),
            'drift': self.drift_detector.get_drift_report(),
            'alerts': self.alerts.get_alert_summary()
        }
