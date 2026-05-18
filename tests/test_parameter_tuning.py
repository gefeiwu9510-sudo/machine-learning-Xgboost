import pytest
import numpy as np
from sklearn.datasets import make_classification
from src.parameter_tuning import ParameterTuner


class TestParameterTuner:
    @pytest.fixture
    def sample_data(self):
        X, y = make_classification(n_samples=200, n_features=10, random_state=42)
        return X, y

    def test_grid_search(self, sample_data):
        X, y = sample_data
        tuner = ParameterTuner(task='classification')
        
        params, score = tuner.grid_search(X, y, param_grid={
            'max_depth': [3],
            'learning_rate': [0.1],
            'n_estimators': [50]
        }, cv=2)
        
        assert params is not None
        assert 'max_depth' in params
        assert 0 <= score <= 1

    def test_random_search(self, sample_data):
        X, y = sample_data
        tuner = ParameterTuner(task='classification')
        
        params, score = tuner.random_search(X, y, n_iter=5, cv=2)
        
        assert params is not None
        assert 0 <= score <= 1

    def test_optuna_tuning(self, sample_data):
        X, y = sample_data
        tuner = ParameterTuner(task='classification')
        
        params, score = tuner.optuna_tuning(X, y, n_trials=5)
        
        assert params is not None
        assert 'max_depth' in params
        assert 'learning_rate' in params


if __name__ == "__main__":
    pytest.main([__file__, "-v"])