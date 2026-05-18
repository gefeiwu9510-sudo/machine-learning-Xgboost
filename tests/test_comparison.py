import pytest
import numpy as np
from sklearn.datasets import make_classification, make_regression
from src.comparison import AlgorithmComparator


class TestAlgorithmComparator:
    @pytest.fixture
    def classification_data(self):
        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        return X, y

    @pytest.fixture
    def regression_data(self):
        X, y = make_regression(n_samples=100, n_features=10, noise=0.1, random_state=42)
        return X, y

    def test_classification_compare(self, classification_data):
        X, y = classification_data
        comparator = AlgorithmComparator(task='classification')
        
        results = comparator.compare(X, y, n_runs=1)
        assert 'XGBoost' in results
        assert 'LightGBM' in results
        assert 'CatBoost' in results

    def test_regression_compare(self, regression_data):
        X, y = regression_data
        comparator = AlgorithmComparator(task='regression')
        
        results = comparator.compare(X, y, n_runs=1)
        assert 'XGBoost' in results
        assert 'LightGBM' in results
        assert 'CatBoost' in results


if __name__ == "__main__":
    pytest.main([__file__, "-v"])