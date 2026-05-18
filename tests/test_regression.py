import pytest
import numpy as np
from sklearn.datasets import make_regression
from src.regression import XGBRegressor


class TestXGBRegressor:
    @pytest.fixture
    def regression_data(self):
        X, y = make_regression(n_samples=100, n_features=10, noise=0.1, random_state=42)
        return X, y

    def test_train_regressor(self, regression_data):
        X, y = regression_data
        reg = XGBRegressor()
        
        model = reg.train_regressor(X, y)
        assert model is not None
        assert reg.feature_importances_ is not None

    def test_predict(self, regression_data):
        X, y = regression_data
        reg = XGBRegressor()
        reg.train_regressor(X, y)
        
        predictions = reg.predict(X)
        assert len(predictions) == len(y)
        assert np.isfinite(predictions).all()

    def test_evaluate(self, regression_data):
        X, y = regression_data
        reg = XGBRegressor()
        reg.train_regressor(X, y)
        
        results = reg.evaluate(X, y)
        assert 'mse' in results
        assert 'rmse' in results
        assert 'r2' in results
        assert results['r2'] <= 1

    def test_cross_validation(self, regression_data):
        X, y = regression_data
        reg = XGBRegressor()
        
        scores = reg.cross_validation(X, y, cv=2)
        assert len(scores) == 2
        assert all(s > 0 for s in scores)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])