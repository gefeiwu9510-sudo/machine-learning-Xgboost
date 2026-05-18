import xgboost as xgb
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error


class XGBoostBasicAPI:
    def __init__(self):
        self.model = None
        self.dtrain = None
        self.dtest = None
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

    def load_classification_data(self, filename='classification_sample.csv'):
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        df = pd.read_csv(filepath)
        X = df.drop('purchase', axis=1)
        y = df['purchase']
        
        print(f"成功加载分类数据: {filepath}")
        print(f"数据形状: {X.shape}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        
        return X, y

    def load_regression_data(self, filename='regression_sample.csv'):
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        df = pd.read_csv(filepath)
        X = df.drop('price', axis=1)
        y = df['price']
        
        print(f"成功加载回归数据: {filepath}")
        print(f"数据形状: {X.shape}")
        print(f"目标值范围: [{y.min():.2f}, {y.max():.2f}]")
        
        return X, y

    def create_dmatrix(self, X, y=None, feature_names=None):
        if isinstance(X, pd.DataFrame):
            feature_names = X.columns.tolist() if feature_names is None else feature_names
            X = X.values
        
        if y is not None:
            if isinstance(y, pd.Series):
                y = y.values
            return xgb.DMatrix(data=X, label=y, feature_names=feature_names)
        else:
            return xgb.DMatrix(data=X, feature_names=feature_names)

    def train_basic(self, X_train, y_train, params=None, num_round=100, verbose_eval=10):
        if params is None:
            params = {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'max_depth': 3,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'seed': 42
            }
        
        self.dtrain = self.create_dmatrix(X_train, y_train)
        self.model = xgb.train(params, self.dtrain, num_round, verbose_eval=verbose_eval)
        return self.model

    def train_with_validation(self, X_train, y_train, X_val, y_val, params=None, 
                              num_round=100, early_stopping_rounds=10, verbose_eval=10):
        if params is None:
            params = {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'max_depth': 3,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'seed': 42
            }
        
        self.dtrain = self.create_dmatrix(X_train, y_train)
        self.dtest = self.create_dmatrix(X_val, y_val)
        
        evallist = [(self.dtrain, 'train'), (self.dtest, 'eval')]
        self.model = xgb.train(
            params, 
            self.dtrain, 
            num_round, 
            evallist, 
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=verbose_eval
        )
        return self.model

    def predict(self, X, output_margin=False):
        dmat = self.create_dmatrix(X)
        return self.model.predict(dmat, output_margin=output_margin)

    def predict_proba(self, X):
        return self.predict(X)

    def sklearn_api_example(self, X, y, task='classification'):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        if task == 'classification':
            model = xgb.XGBClassifier(
                objective='binary:logistic',
                max_depth=3,
                learning_rate=0.1,
                n_estimators=100,
                random_state=42
            )
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            print(f"分类准确率: {accuracy:.4f}")
            return model, accuracy
        
        elif task == 'regression':
            model = xgb.XGBRegressor(
                objective='reg:squarederror',
                max_depth=3,
                learning_rate=0.1,
                n_estimators=100,
                random_state=42
            )
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
            y_pred = model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            print(f"回归MSE: {mse:.4f}")
            return model, mse

    def save_model(self, filepath):
        if self.model is not None:
            self.model.save_model(filepath)
            print(f"模型已保存到: {filepath}")

    def load_model(self, filepath):
        self.model = xgb.Booster()
        self.model.load_model(filepath)
        print(f"模型已从 {filepath} 加载")

    def get_feature_importance(self, importance_type='weight'):
        if self.model is not None:
            return self.model.get_score(importance_type=importance_type)

    def plot_feature_importance(self, importance_type='weight'):
        if self.model is not None:
            import matplotlib.pyplot as plt
            xgb.plot_importance(self.model, importance_type=importance_type)
            plt.show()

    def plot_tree(self, tree_index=0):
        if self.model is not None:
            import matplotlib.pyplot as plt
            xgb.plot_tree(self.model, num_trees=tree_index)
            plt.show()


def demo_basic_api():
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    
    api = XGBoostBasicAPI()
    
    print("=== 基础训练示例 ===")
    api.train_basic(X, y, num_round=50)
    
    print("\n=== 特征重要性 ===")
    importance = api.get_feature_importance()
    print(importance)
    
    print("\n=== sklearn API示例 ===")
    api.sklearn_api_example(X, y, task='classification')


if __name__ == "__main__":
    demo_basic_api()