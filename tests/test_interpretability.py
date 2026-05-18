import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import xgboost as xgb
from src.interpretability import ModelInterpreter


class TestModelInterpreter:
    @pytest.fixture
    def model_and_data(self):
        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
        
        model = xgb.XGBClassifier(
            objective='binary:logistic',
            max_depth=3,
            n_estimators=50,
            random_state=42
        )
        model.fit(X, y)
        
        return model, X, y

    def test_init(self, model_and_data):
        model, X, y = model_and_data
        interpreter = ModelInterpreter(model)
        
        assert interpreter.model is model
        assert interpreter.shap_values is None

    def test_plot_feature_importance(self, model_and_data):
        model, X, y = model_and_data
        interpreter = ModelInterpreter(model)
        
        importance_df = interpreter.plot_feature_importance(top_n=5)
        assert isinstance(importance_df, pd.DataFrame)
        assert len(importance_df) == 5

    def test_analyze_shap(self, model_and_data):
        model, X, y = model_and_data
        interpreter = ModelInterpreter(model)
        
        shap_values = interpreter.analyze_shap(X, sample_size=50)
        assert shap_values is not None
        assert len(shap_values) == 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])