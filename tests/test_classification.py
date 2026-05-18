import pytest
import numpy as np
from sklearn.datasets import make_classification
from src.classification import XGBClassifier


class TestXGBClassifier:
    @pytest.fixture
    def binary_data(self):
        X, y = make_classification(n_samples=100, n_features=10, n_classes=2, random_state=42)
        return X, y

    @pytest.fixture
    def multiclass_data(self):
        X, y = make_classification(n_samples=100, n_features=10, n_classes=3, n_informative=5, random_state=42)
        return X, y

    def test_train_binary_classifier(self, binary_data):
        X, y = binary_data
        clf = XGBClassifier()
        
        model = clf.train_binary_classifier(X, y)
        assert model is not None
        assert clf.feature_importances_ is not None

    def test_train_multiclass_classifier(self, multiclass_data):
        X, y = multiclass_data
        clf = XGBClassifier()
        
        model = clf.train_multiclass_classifier(X, y)
        assert model is not None

    def test_predict_binary(self, binary_data):
        X, y = binary_data
        clf = XGBClassifier()
        clf.train_binary_classifier(X, y)
        
        predictions = clf.predict(X)
        assert len(predictions) == len(y)
        assert set(predictions).issubset({0, 1})

    def test_evaluate_binary(self, binary_data):
        X, y = binary_data
        clf = XGBClassifier()
        clf.train_binary_classifier(X, y)
        
        results = clf.evaluate(X, y)
        assert 'accuracy' in results
        assert 'roc_auc' in results
        assert 0 <= results['accuracy'] <= 1

    def test_cross_validation(self, binary_data):
        X, y = binary_data
        clf = XGBClassifier()
        
        scores = clf.cross_validation(X, y, cv=2)
        assert len(scores) == 2
        assert all(0 <= score <= 1 for score in scores)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])