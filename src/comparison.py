import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import pandas as pd
import numpy as np
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score
from sklearn.preprocessing import LabelEncoder


class AlgorithmComparator:
    def __init__(self, task='classification'):
        self.task = task
        self.results = {}
        self.models = {}
        self.label_encoders = {}
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

    def load_data(self, filename, target_column):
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
        
        print(f"成功加载数据: {filepath}")
        print(f"数据形状: {X.shape}")
        
        return X, y

    def train_xgboost(self, X_train, y_train, X_val, y_val, params=None):
        if params is None:
            params = {
                'objective': 'binary:logistic' if self.task == 'classification' else 'reg:squarederror',
                'eval_metric': 'logloss' if self.task == 'classification' else 'rmse',
                'max_depth': 3,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        
        start_time = time.time()
        model = xgb.XGBClassifier(**params) if self.task == 'classification' else xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        train_time = time.time() - start_time
        
        return model, train_time

    def train_lightgbm(self, X_train, y_train, X_val, y_val, params=None):
        if params is None:
            params = {
                'objective': 'binary' if self.task == 'classification' else 'regression',
                'metric': 'binary_logloss' if self.task == 'classification' else 'rmse',
                'max_depth': 3,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        
        start_time = time.time()
        model = lgb.LGBMClassifier(**params) if self.task == 'classification' else lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        train_time = time.time() - start_time
        
        return model, train_time

    def train_catboost(self, X_train, y_train, X_val, y_val, params=None):
        if params is None:
            params = {
                'objective': 'Logloss' if self.task == 'classification' else 'RMSE',
                'depth': 3,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bylevel': 0.8,
                'random_state': 42,
                'verbose': 0
            }
        
        start_time = time.time()
        model = cb.CatBoostClassifier(**params) if self.task == 'classification' else cb.CatBoostRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        train_time = time.time() - start_time
        
        return model, train_time

    def evaluate_model(self, model, X_test, y_test):
        y_pred = model.predict(X_test)
        
        if self.task == 'classification':
            y_proba = model.predict_proba(X_test)[:, 1]
            accuracy = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_proba)
            return {'accuracy': accuracy, 'roc_auc': roc_auc}
        else:
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            return {'mse': mse, 'rmse': rmse}

    def compare(self, X, y, n_runs=3):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
        
        algorithms = ['XGBoost', 'LightGBM', 'CatBoost']
        self.results = {alg: {'train_time': [], 'metrics': []} for alg in algorithms}
        
        for _ in range(n_runs):
            print(f"第 {_ + 1} 轮运行...")
            
            xgb_model, xgb_time = self.train_xgboost(X_train, y_train, X_val, y_val)
            xgb_metrics = self.evaluate_model(xgb_model, X_test, y_test)
            self.results['XGBoost']['train_time'].append(xgb_time)
            self.results['XGBoost']['metrics'].append(xgb_metrics)
            
            lgb_model, lgb_time = self.train_lightgbm(X_train, y_train, X_val, y_val)
            lgb_metrics = self.evaluate_model(lgb_model, X_test, y_test)
            self.results['LightGBM']['train_time'].append(lgb_time)
            self.results['LightGBM']['metrics'].append(lgb_metrics)
            
            cb_model, cb_time = self.train_catboost(X_train, y_train, X_val, y_val)
            cb_metrics = self.evaluate_model(cb_model, X_test, y_test)
            self.results['CatBoost']['train_time'].append(cb_time)
            self.results['CatBoost']['metrics'].append(cb_metrics)
        
        self.summarize_results()
        return self.results

    def summarize_results(self):
        print("\n=== 算法对比结果汇总 ===")
        
        for alg, result in self.results.items():
            avg_time = np.mean(result['train_time'])
            std_time = np.std(result['train_time'])
            
            if self.task == 'classification':
                avg_acc = np.mean([m['accuracy'] for m in result['metrics']])
                avg_auc = np.mean([m['roc_auc'] for m in result['metrics']])
                print(f"{alg}:")
                print(f"  训练时间: {avg_time:.4f}s (+/- {std_time:.4f})")
                print(f"  准确率: {avg_acc:.4f}")
                print(f"  ROC-AUC: {avg_auc:.4f}")
            else:
                avg_mse = np.mean([m['mse'] for m in result['metrics']])
                avg_rmse = np.mean([m['rmse'] for m in result['metrics']])
                print(f"{alg}:")
                print(f"  训练时间: {avg_time:.4f}s (+/- {std_time:.4f})")
                print(f"  MSE: {avg_mse:.4f}")
                print(f"  RMSE: {avg_rmse:.4f}")
            print()

    def plot_comparison(self):
        algorithms = list(self.results.keys())
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        train_times = [np.mean(self.results[alg]['train_time']) for alg in algorithms]
        axes[0].bar(algorithms, train_times, color=['blue', 'green', 'orange'])
        axes[0].set_title('训练时间对比')
        axes[0].set_ylabel('时间 (秒)')
        
        if self.task == 'classification':
            metrics = [np.mean([m['roc_auc'] for m in self.results[alg]['metrics']]) for alg in algorithms]
            axes[1].bar(algorithms, metrics, color=['blue', 'green', 'orange'])
            axes[1].set_title('ROC-AUC 对比')
            axes[1].set_ylabel('ROC-AUC')
        else:
            metrics = [np.mean([m['rmse'] for m in self.results[alg]['metrics']]) for alg in algorithms]
            axes[1].bar(algorithms, metrics, color=['blue', 'green', 'orange'])
            axes[1].set_title('RMSE 对比')
            axes[1].set_ylabel('RMSE')
        
        plt.tight_layout()
        plt.show()

    def plot_feature_importance_comparison(self, X):
        feature_names = X.columns if isinstance(X, pd.DataFrame) else [f'feature_{i}' for i in range(X.shape[1])]
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (alg, model) in enumerate(self.models.items()):
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False).head(10)
                
                sns.barplot(x='importance', y='feature', data=importance_df, ax=axes[i])
                axes[i].set_title(f'{alg} 特征重要性')
        
        plt.tight_layout()
        plt.show()


def demo_classification_comparison():
    from sklearn.datasets import make_classification
    
    print("=== 分类任务算法对比 ===")
    X, y = make_classification(n_samples=2000, n_features=20, n_informative=10, random_state=42)
    
    comparator = AlgorithmComparator(task='classification')
    comparator.compare(X, y, n_runs=3)
    comparator.plot_comparison()


def demo_regression_comparison():
    from sklearn.datasets import make_regression
    
    print("\n=== 回归任务算法对比 ===")
    X, y = make_regression(n_samples=2000, n_features=20, n_informative=10, noise=0.1, random_state=42)
    
    comparator = AlgorithmComparator(task='regression')
    comparator.compare(X, y, n_runs=3)
    comparator.plot_comparison()


if __name__ == "__main__":
    demo_classification_comparison()
    demo_regression_comparison()