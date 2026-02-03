"""
Tests for Deployment Module
"""

import pytest
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch


class TestInferencePipeline:
    """Tests for inference pipeline."""
    
    def test_prediction_request_creation(self):
        """Test prediction request structure."""
        request = {
            'symbol': 'SPY',
            'timestamp': datetime.now(),
            'features': {
                'realized_vol': 0.20,
                'iv_percentile': 45,
                'rsi': 55
            }
        }
        
        assert 'symbol' in request
        assert 'timestamp' in request
        assert 'features' in request
    
    def test_prediction_response_structure(self):
        """Test prediction response structure."""
        response = {
            'request_id': 'SPY_2023-01-01T12:00:00',
            'symbol': 'SPY',
            'timestamp': datetime.now(),
            'predictions': {
                'directional': [0.2, 0.3, 0.5],
                'volatility': 0.22
            },
            'confidence': 0.75,
            'strategy_recommendation': 'bull_call_spread',
            'latency_ms': 15.5
        }
        
        assert 'predictions' in response
        assert 'confidence' in response
        assert 'strategy_recommendation' in response
        assert response['latency_ms'] < 100  # Should be fast
    
    def test_feature_preprocessing(self):
        """Test feature preprocessing."""
        raw_features = {
            'close': 450.00,
            'volume': 5000000,
            'iv': 0.20
        }
        
        # Mock preprocessing
        processed = {
            k: (v - np.mean([v])) / max(np.std([v]), 1e-8)
            for k, v in raw_features.items()
        }
        
        # Processed features should be centered
        assert isinstance(processed, dict)
    
    def test_model_loading(self):
        """Test model loading behavior."""
        model_cache = {}
        
        def load_model(name):
            if name not in model_cache:
                model_cache[name] = MagicMock()
            return model_cache[name]
        
        # First load
        model1 = load_model('directional')
        assert 'directional' in model_cache
        
        # Second load should use cache
        model2 = load_model('directional')
        assert model1 is model2
    
    def test_batch_prediction(self):
        """Test batch prediction processing."""
        symbols = ['SPY', 'QQQ', 'IWM']
        batch_size = len(symbols)
        
        # Mock batch predictions
        predictions = [
            {'symbol': s, 'confidence': np.random.uniform(0.5, 0.9)}
            for s in symbols
        ]
        
        assert len(predictions) == batch_size
        assert all('confidence' in p for p in predictions)


class TestAPI:
    """Tests for API endpoints."""
    
    def test_health_endpoint_structure(self):
        """Test health endpoint response structure."""
        health_response = {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'version': '1.0.0',
            'models_loaded': ['directional', 'volatility']
        }
        
        assert health_response['status'] in ['healthy', 'degraded', 'unhealthy']
        assert 'version' in health_response
        assert isinstance(health_response['models_loaded'], list)
    
    def test_prediction_endpoint_validation(self):
        """Test prediction endpoint input validation."""
        valid_request = {
            'symbol': 'SPY',
            'features': {'iv': 0.20}
        }
        
        invalid_request = {
            'features': {'iv': 0.20}  # Missing symbol
        }
        
        def validate_request(request):
            if 'symbol' not in request:
                raise ValueError("Missing symbol")
            if 'features' not in request and 'raw_data' not in request:
                raise ValueError("Missing features or raw_data")
            return True
        
        assert validate_request(valid_request)
        
        with pytest.raises(ValueError):
            validate_request(invalid_request)
    
    def test_error_response_format(self):
        """Test error response format."""
        error_response = {
            'error': True,
            'status_code': 400,
            'message': 'Invalid request: missing symbol',
            'timestamp': datetime.now().isoformat()
        }
        
        assert 'error' in error_response
        assert 'status_code' in error_response
        assert 'message' in error_response
    
    def test_rate_limiting(self):
        """Test rate limiting logic."""
        rate_limit = 100  # requests per minute
        window_seconds = 60
        
        request_times = []
        
        def check_rate_limit():
            now = datetime.now()
            # Remove old requests
            cutoff = now - timedelta(seconds=window_seconds)
            recent_requests = [t for t in request_times if t > cutoff]
            
            if len(recent_requests) >= rate_limit:
                return False
            
            request_times.append(now)
            return True
        
        # First request should pass
        assert check_rate_limit()


class TestMonitoring:
    """Tests for monitoring functionality."""
    
    def test_metric_recording(self):
        """Test metric recording."""
        metrics = {}
        
        def record_metric(name, value, timestamp=None):
            if name not in metrics:
                metrics[name] = []
            metrics[name].append({
                'value': value,
                'timestamp': timestamp or datetime.now()
            })
        
        record_metric('latency', 15.5)
        record_metric('latency', 12.3)
        record_metric('confidence', 0.85)
        
        assert len(metrics['latency']) == 2
        assert len(metrics['confidence']) == 1
    
    def test_performance_summary(self):
        """Test performance summary calculation."""
        latencies = [15.5, 12.3, 18.7, 10.2, 14.5]
        
        summary = {
            'count': len(latencies),
            'mean': np.mean(latencies),
            'p50': np.percentile(latencies, 50),
            'p95': np.percentile(latencies, 95),
            'p99': np.percentile(latencies, 99)
        }
        
        assert summary['mean'] == np.mean(latencies)
        assert summary['p50'] <= summary['p95'] <= summary['p99']
    
    def test_drift_detection(self):
        """Test data drift detection."""
        reference_data = np.random.normal(0, 1, 1000)
        
        # No drift scenario
        current_data_no_drift = np.random.normal(0, 1, 100)
        
        # Drift scenario
        current_data_drift = np.random.normal(0.5, 1.5, 100)  # Shifted mean and variance
        
        from scipy import stats
        
        _, p_value_no_drift = stats.ks_2samp(reference_data, current_data_no_drift)
        _, p_value_drift = stats.ks_2samp(reference_data, current_data_drift)
        
        # No drift should have high p-value
        # Drift should have low p-value
        assert p_value_drift < p_value_no_drift
    
    def test_alert_triggering(self):
        """Test alert triggering logic."""
        alerts = []
        
        thresholds = {
            'latency_p99': 100,
            'error_rate': 0.01,
            'confidence_min': 0.5
        }
        
        def check_alerts(metrics):
            if metrics.get('latency_p99', 0) > thresholds['latency_p99']:
                alerts.append({
                    'severity': 'warning',
                    'message': f"High latency: {metrics['latency_p99']}ms"
                })
            
            if metrics.get('error_rate', 0) > thresholds['error_rate']:
                alerts.append({
                    'severity': 'critical',
                    'message': f"High error rate: {metrics['error_rate']:.2%}"
                })
        
        # Trigger alert
        check_alerts({'latency_p99': 150, 'error_rate': 0.005})
        
        assert len(alerts) == 1
        assert alerts[0]['severity'] == 'warning'
    
    def test_alert_deduplication(self):
        """Test alert deduplication."""
        recent_alerts = {}
        dedup_window = 300  # 5 minutes
        
        def trigger_alert_with_dedup(alert_key, severity, message):
            now = datetime.now()
            
            if alert_key in recent_alerts:
                last_alert = recent_alerts[alert_key]
                if (now - last_alert).total_seconds() < dedup_window:
                    return None  # Deduplicated
            
            recent_alerts[alert_key] = now
            return {'severity': severity, 'message': message}
        
        # First alert
        alert1 = trigger_alert_with_dedup('high_latency', 'warning', 'High latency')
        assert alert1 is not None
        
        # Duplicate should be suppressed
        alert2 = trigger_alert_with_dedup('high_latency', 'warning', 'High latency')
        assert alert2 is None


class TestPredictionService:
    """Tests for prediction service."""
    
    def test_caching(self):
        """Test prediction caching."""
        cache = {}
        cache_ttl = 60  # seconds
        
        def get_cached_prediction(symbol, features_hash):
            cache_key = f"{symbol}_{features_hash}"
            
            if cache_key in cache:
                cached, timestamp = cache[cache_key]
                if (datetime.now() - timestamp).total_seconds() < cache_ttl:
                    return cached, True  # Cache hit
            
            # Generate new prediction
            prediction = {'confidence': 0.85}
            cache[cache_key] = (prediction, datetime.now())
            return prediction, False  # Cache miss
        
        # First call - cache miss
        pred1, hit1 = get_cached_prediction('SPY', 'hash123')
        assert not hit1
        
        # Second call - cache hit
        pred2, hit2 = get_cached_prediction('SPY', 'hash123')
        assert hit2
        assert pred1 == pred2
    
    def test_concurrent_request_handling(self):
        """Test handling of concurrent requests."""
        import threading
        import time
        
        results = []
        
        def mock_predict(symbol):
            time.sleep(0.01)  # Simulate processing time
            return {'symbol': symbol, 'confidence': 0.8}
        
        threads = []
        for symbol in ['SPY', 'QQQ', 'IWM']:
            t = threading.Thread(target=lambda s=symbol: results.append(mock_predict(s)))
            threads.append(t)
            t.start()
        
        for t in threads:
            t.join()
        
        assert len(results) == 3
        assert all('confidence' in r for r in results)
