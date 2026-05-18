import xgboost as xgb
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns


class XGBRegressor:
    def __init__(self):
        self.model = None
        self.params = None
        self.feature_importances_ = None
        self.label_encoders = {}
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

    def load_data(self, filename='regression_sample.csv', target_column='price'):
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        df = pd.read_csv(filepath)
        
        if target_column not in df.columns:
            raise ValueError(f"目标列 {target_column} 不存在于数据中")
        
        X = df.drop(target_column, axis=1)
        y = df[target_column]
        
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
        
        print(f"成功加载回归数据: {filepath}")
        print(f"数据形状: {X.shape}")
        print(f"目标值范围: [{y.min():.2f}, {y.max():.2f}]")
        print(f"目标值均值: {y.mean():.2f}")
        
        return X, y

    def train_regressor(self, X, y, params=None, eval_set=None,
                       early_stopping_rounds=10, verbose=False):
        if params is None:
            self.params = {
                'objective': 'reg:squarederror',
                'eval_metric': 'rmse',
                'max_depth': 3,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        else:
            self.params = params
        
        if early_stopping_rounds is not None:
            self.params['early_stopping_rounds'] = early_stopping_rounds
        
        self.model = xgb.XGBRegressor(**self.params)
        
        if eval_set is not None:
            self.model.fit(X, y, eval_set=eval_set, verbose=verbose)
        else:
            self.model.fit(X, y)
        
        self.feature_importances_ = self.model.feature_importances_
        return self.model

    def train_custom_objective(self, X, y, custom_obj=None, eval_set=None):
        if custom_obj is None:
            def custom_obj(y_true, y_pred):
                error = y_true - y_pred
                grad = -2 * error
                hess = 2 * np.ones_like(y_true)
                return grad, hess
        
        self.params = {
            'objective': custom_obj,
            'eval_metric': 'rmse',
            'max_depth': 3,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'random_state': 42
        }
        
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(X, y, eval_set=eval_set, verbose=False)
        
        return self.model

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y):
        y_pred = self.predict(X)
        
        results = {
            'mse': mean_squared_error(y, y_pred),
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'mae': mean_absolute_error(y, y_pred),
            'r2': r2_score(y, y_pred)
        }
        
        print(f"均方误差 (MSE): {results['mse']:.4f}")
        print(f"均方根误差 (RMSE): {results['rmse']:.4f}")
        print(f"平均绝对误差 (MAE): {results['mae']:.4f}")
        print(f"决定系数 (R²): {results['r2']:.4f}")
        
        return results

    def cross_validation(self, X, y, cv=5, params=None):
        if params is None:
            params = self.params if self.params else {
                'objective': 'reg:squarederror',
                'random_state': 42
            }
        
        model = xgb.XGBRegressor(**params)
        scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error')
        rmse_scores = np.sqrt(-scores)
        
        print(f"交叉验证 RMSE 分数: {rmse_scores}")
        print(f"平均 RMSE: {rmse_scores.mean():.4f} (+/- {rmse_scores.std():.4f})")
        
        return rmse_scores

    def plot_prediction_error(self, X, y):
        y_pred = self.predict(X)
        
        plt.figure(figsize=(10, 6))
        plt.scatter(y, y_pred, alpha=0.6)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        plt.xlabel('真实值')
        plt.ylabel('预测值')
        plt.title('真实值 vs 预测值')
        plt.show()

    def plot_residuals(self, X, y):
        y_pred = self.predict(X)
        residuals = y - y_pred
        
        plt.figure(figsize=(10, 6))
        sns.histplot(residuals, kde=True)
        plt.xlabel('残差')
        plt.ylabel('频数')
        plt.title('残差分布')
        plt.show()

    def plot_feature_importance(self):
        if self.model is not None:
            xgb.plot_importance(self.model)
            plt.title('特征重要性')
            plt.show()

    def hyperparameter_tuning(self, X, y):
        from sklearn.model_selection import GridSearchCV
        
        param_grid = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'n_estimators': [100, 200, 300],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
        
        model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
        grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
        grid_search.fit(X, y)
        
        self.best_params = grid_search.best_params_
        self.model = grid_search.best_estimator_
        
        print(f"最佳参数: {self.best_params}")
        print(f"最佳 RMSE: {np.sqrt(-grid_search.best_score_):.4f}")
        
        return self.best_params


def demo_regression():
    from sklearn.datasets import make_regression
    
    X, y = make_regression(n_samples=1000, n_features=20, n_informative=10, noise=0.1, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    reg = XGBRegressor()
    
    print("=== 回归任务演示 ===")
    
    print("\n1. 基础训练")
    reg.train_regressor(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    print("\n2. 模型评估")
    results = reg.evaluate(X_test, y_test)
    
    print("\n3. 交叉验证")
    reg.cross_validation(X, y, cv=5)
    
    print("\n4. 超参数调优")
    reg.hyperparameter_tuning(X, y)
    
    print("\n5. 调优后评估")
    results = reg.evaluate(X_test, y_test)


if __name__ == "__main__":
    demo_regression()