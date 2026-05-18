import pytest
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from src.feature_engineering import FeatureEngineer


class TestFeatureEngineer:
    @pytest.fixture
    def sample_data(self):
        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
        X['categorical'] = np.random.choice(['A', 'B', 'C'], size=100)
        X.loc[::10, 'feature_0'] = np.nan
        return X, y

    def test_handle_missing_values(self, sample_data):
        X, y = sample_data
        engineer = FeatureEngineer()
        
        X_processed = engineer.handle_missing_values(X.copy())
        assert X_processed['feature_0'].isna().sum() == 0

    def test_encode_categorical(self, sample_data):
        X, y = sample_data
        engineer = FeatureEngineer()
        
        X_processed = engineer.encode_categorical(X.copy(), method='label')
        assert 'categorical' in X_processed.columns
        assert X_processed['categorical'].dtype in ['int64', 'int32']

    def test_create_interaction_features(self, sample_data):
        X, y = sample_data
        engineer = FeatureEngineer()
        
        X_processed = engineer.create_interaction_features(X.copy(), [('feature_0', 'feature_1')])
        assert 'feature_0_x_feature_1' in X_processed.columns

    def test_select_features_by_importance(self, sample_data):
        X, y = sample_data
        engineer = FeatureEngineer()
        X_numeric = X.select_dtypes(include=['int64', 'float64'])
        
        X_selected, importance = engineer.select_features_by_importance(X_numeric, y, n_features=5)
        assert X_selected.shape[1] == 5
        assert len(importance) == X_numeric.shape[1]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])