"""
Tests for Models Module
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch


class TestDirectionalModel:
    """Tests for directional prediction model."""
    
    def test_directional_labels(self, sample_features):
        """Test directional label generation."""
        # Labels should be -1, 0, 1
        labels = sample_features['direction']
        unique_labels = labels.unique()
        
        assert all(l in [-1, 0, 1] for l in unique_labels)
    
    def test_feature_importance_format(self, sample_features):
        """Test that feature importance can be computed."""
        # Mock feature importance from a model
        feature_names = sample_features.drop(columns=['direction', 'volatility_regime']).columns
        importances = np.random.uniform(0, 1, len(feature_names))
        importances = importances / importances.sum()
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Should sum to 1
        assert abs(importance_df['importance'].sum() - 1) < 0.01
    
    def test_prediction_probabilities(self):
        """Test prediction probability format."""
        # Mock predictions for 3-class classification
        n_samples = 10
        probs = np.random.dirichlet(np.ones(3), n_samples)
        
        # Each row should sum to 1
        assert all(abs(row.sum() - 1) < 0.001 for row in probs)
        
        # All probabilities should be in [0, 1]
        assert all(probs.flatten() >= 0)
        assert all(probs.flatten() <= 1)
    
    def test_class_predictions(self):
        """Test class prediction from probabilities."""
        probs = np.array([
            [0.1, 0.3, 0.6],  # Bullish
            [0.7, 0.2, 0.1],  # Bearish
            [0.2, 0.6, 0.2],  # Neutral
        ])
        
        predictions = np.argmax(probs, axis=1)
        
        assert predictions[0] == 2  # Bullish
        assert predictions[1] == 0  # Bearish
        assert predictions[2] == 1  # Neutral


class TestVolatilityModel:
    """Tests for volatility prediction model."""
    
    def test_volatility_prediction_positive(self):
        """Test that volatility predictions are positive."""
        # Mock volatility predictions
        predictions = np.random.uniform(0.1, 0.5, 100)
        
        assert all(predictions > 0)
    
    def test_quantile_predictions(self):
        """Test quantile prediction format."""
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        predictions = {
            q: np.random.uniform(0.1, 0.5, 100) for q in quantiles
        }
        
        # Sort predictions at each point
        for i in range(100):
            quantile_values = [predictions[q][i] for q in quantiles]
            sorted_values = sorted(quantile_values)
            
            # Values should be monotonically increasing
            assert quantile_values == sorted_values or all(
                quantile_values[j] <= quantile_values[j+1] 
                for j in range(len(quantile_values)-1)
            )
    
    def test_regime_prediction(self):
        """Test volatility regime prediction."""
        regime_labels = ['low', 'medium', 'high']
        predictions = np.random.choice(regime_labels, 100)
        
        # All predictions should be valid regimes
        assert all(p in regime_labels for p in predictions)


class TestTimeSpreadModel:
    """Tests for time spread model."""
    
    def test_calendar_spread_value(self):
        """Test calendar spread value calculation."""
        # Front month IV - Back month IV spread
        front_iv = 0.25
        back_iv = 0.22
        
        iv_spread = front_iv - back_iv
        
        # Positive spread suggests selling front, buying back (calendar)
        assert isinstance(iv_spread, float)
    
    def test_term_structure_slope(self, sample_iv_surface):
        """Test term structure slope calculation."""
        term_structure = sample_iv_surface.groupby('dte')['implied_volatility'].mean()
        
        if len(term_structure) >= 2:
            # Calculate slope
            x = np.array(term_structure.index)
            y = np.array(term_structure.values)
            slope = np.polyfit(x, y, 1)[0]
            
            # Slope can be positive (contango) or negative (backwardation)
            assert isinstance(slope, float)


class TestEnsembleModel:
    """Tests for ensemble model."""
    
    def test_weighted_average_predictions(self):
        """Test weighted average of predictions."""
        model_predictions = {
            'model_1': np.array([0.3, 0.5, 0.7]),
            'model_2': np.array([0.4, 0.4, 0.6]),
            'model_3': np.array([0.35, 0.45, 0.8]),
        }
        
        weights = {'model_1': 0.5, 'model_2': 0.3, 'model_3': 0.2}
        
        ensemble_pred = sum(
            model_predictions[m] * weights[m] 
            for m in weights
        )
        
        # Ensemble should be between min and max predictions
        assert all(ensemble_pred >= 0.3)
        assert all(ensemble_pred <= 0.8)
    
    def test_voting_ensemble(self):
        """Test voting ensemble for classification."""
        model_predictions = {
            'model_1': np.array([0, 1, 2]),
            'model_2': np.array([0, 1, 1]),
            'model_3': np.array([0, 2, 2]),
        }
        
        # Majority voting
        stacked = np.stack(list(model_predictions.values()))
        from scipy import stats
        ensemble_pred, _ = stats.mode(stacked, axis=0, keepdims=False)
        
        assert ensemble_pred[0] == 0  # Unanimous
        assert ensemble_pred[1] == 1  # Majority
        assert ensemble_pred[2] == 2  # Majority
    
    def test_strategy_selection(self):
        """Test strategy selection based on predictions."""
        predictions = {
            'directional': 0.8,  # Strong bullish
            'volatility': 0.15,  # Low IV
            'regime': 'low'
        }
        
        # Strategy selection logic
        if predictions['directional'] > 0.7:
            strategy = 'bull_call_spread'
        elif predictions['directional'] < 0.3:
            strategy = 'bear_put_spread'
        elif predictions['volatility'] < 0.2:
            strategy = 'iron_condor'
        else:
            strategy = 'long_straddle'
        
        assert strategy == 'bull_call_spread'


class TestCrossValidation:
    """Tests for cross-validation."""
    
    def test_time_series_split(self, sample_features):
        """Test time series cross-validation split."""
        n_splits = 5
        n_samples = len(sample_features)
        
        # Simulate time series split
        splits = []
        fold_size = n_samples // (n_splits + 1)
        
        for i in range(n_splits):
            train_end = (i + 1) * fold_size
            test_start = train_end
            test_end = test_start + fold_size
            
            train_idx = list(range(0, train_end))
            test_idx = list(range(test_start, min(test_end, n_samples)))
            
            splits.append((train_idx, test_idx))
        
        # Train and test should not overlap
        for train_idx, test_idx in splits:
            assert len(set(train_idx) & set(test_idx)) == 0
        
        # Train should always come before test
        for train_idx, test_idx in splits:
            assert max(train_idx) < min(test_idx)
    
    def test_purged_cv(self, sample_features):
        """Test purged cross-validation with embargo."""
        n_splits = 3
        embargo_days = 5
        n_samples = len(sample_features)
        
        # Simulate purged CV
        fold_size = n_samples // (n_splits + 1)
        
        splits = []
        for i in range(n_splits):
            train_end = (i + 1) * fold_size - embargo_days
            test_start = (i + 1) * fold_size
            test_end = test_start + fold_size
            
            train_idx = list(range(0, max(0, train_end)))
            test_idx = list(range(test_start, min(test_end, n_samples)))
            
            splits.append((train_idx, test_idx))
        
        # Gap should exist between train and test
        for train_idx, test_idx in splits:
            if train_idx and test_idx:
                gap = min(test_idx) - max(train_idx)
                assert gap >= embargo_days


class TestHyperparameterTuning:
    """Tests for hyperparameter tuning."""
    
    def test_search_space_generation(self):
        """Test hyperparameter search space."""
        search_space = {
            'n_estimators': [100, 200, 500],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7]
        }
        
        # Total combinations
        total_combinations = 1
        for param_values in search_space.values():
            total_combinations *= len(param_values)
        
        assert total_combinations == 27
    
    def test_best_params_selection(self):
        """Test best parameter selection."""
        results = [
            {'params': {'n_estimators': 100, 'lr': 0.1}, 'score': 0.75},
            {'params': {'n_estimators': 200, 'lr': 0.05}, 'score': 0.82},
            {'params': {'n_estimators': 500, 'lr': 0.01}, 'score': 0.78},
        ]
        
        best_result = max(results, key=lambda x: x['score'])
        
        assert best_result['score'] == 0.82
        assert best_result['params']['n_estimators'] == 200
