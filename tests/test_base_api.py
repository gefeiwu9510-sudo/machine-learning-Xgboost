import pytest
import numpy as np
import pandas as pd
import xgboost as xgb
from src.base_api import XGBoostBasicAPI


class TestXGBoostBasicAPI:
    @pytest.fixture
    def sample_data(self):
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        return X, y

    def test_create_dmatrix(self, sample_data):
        X, y = sample_data
        api = XGBoostBasicAPI()
        
        dmat = api.create_dmatrix(X, y)
        assert isinstance(dmat, xgb.DMatrix)
        assert dmat.num_row() == 100
        assert dmat.num_col() == 10

    def test_train_basic(self, sample_data):
        X, y = sample_data
        api = XGBoostBasicAPI()
        
        model = api.train_basic(X, y, num_round=10)
        assert model is not None
        assert hasattr(model, 'predict')

    def test_predict(self, sample_data):
        X, y = sample_data
        api = XGBoostBasicAPI()
        api.train_basic(X, y, num_round=10)
        
        predictions = api.predict(X)
        assert len(predictions) == len(y)
        assert predictions.min() >= 0
        assert predictions.max() <= 1

    def test_sklearn_api_example(self, sample_data):
        X, y = sample_data
        api = XGBoostBasicAPI()
        
        model, accuracy = api.sklearn_api_example(X, y, task='classification')
        assert model is not None
        assert 0 <= accuracy <= 1

    def test_get_feature_importance(self, sample_data):
        X, y = sample_data
        api = XGBoostBasicAPI()
        api.train_basic(X, y, num_round=10)
        
        importance = api.get_feature_importance()
        assert isinstance(importance, dict)
        assert len(importance) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])