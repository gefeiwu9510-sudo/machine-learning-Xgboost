import xgboost as xgb
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import optuna
import time


class ParameterTuner:
    def __init__(self, task='classification'):
        self.task = task
        self.best_params = None
        self.best_model = None
        self.best_score = None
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

    def grid_search(self, X, y, param_grid=None, cv=5, n_jobs=-1):
        if param_grid is None:
            param_grid = {
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2],
                'n_estimators': [50, 100, 200],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            }
        
        if self.task == 'classification':
            model = xgb.XGBClassifier(objective='binary:logistic', random_state=42)
            scoring = 'roc_auc'
        else:
            model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
            scoring = 'neg_mean_squared_error'
        
        start_time = time.time()
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1
        )
        grid_search.fit(X, y)
        
        self.best_params = grid_search.best_params_
        self.best_model = grid_search.best_estimator_
        self.best_score = grid_search.best_score_
        
        print(f"网格搜索完成，耗时: {time.time() - start_time:.2f}秒")
        print(f"最佳参数: {self.best_params}")
        print(f"最佳分数: {self.best_score:.4f}")
        
        return self.best_params, self.best_score

    def random_search(self, X, y, param_distributions=None, n_iter=50, cv=5, n_jobs=-1):
        if param_distributions is None:
            param_distributions = {
                'max_depth': np.arange(3, 10),
                'learning_rate': np.logspace(-3, 0, 10),
                'n_estimators': np.arange(50, 300, 50),
                'subsample': np.linspace(0.5, 1.0, 6),
                'colsample_bytree': np.linspace(0.5, 1.0, 6),
                'gamma': np.linspace(0, 5, 6),
                'reg_alpha': np.logspace(-4, 1, 6),
                'reg_lambda': np.logspace(-4, 1, 6)
            }
        
        if self.task == 'classification':
            model = xgb.XGBClassifier(objective='binary:logistic', random_state=42)
            scoring = 'roc_auc'
        else:
            model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
            scoring = 'neg_mean_squared_error'
        
        start_time = time.time()
        random_search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=42,
            verbose=1
        )
        random_search.fit(X, y)
        
        self.best_params = random_search.best_params_
        self.best_model = random_search.best_estimator_
        self.best_score = random_search.best_score_
        
        print(f"随机搜索完成，耗时: {time.time() - start_time:.2f}秒")
        print(f"最佳参数: {self.best_params}")
        print(f"最佳分数: {self.best_score:.4f}")
        
        return self.best_params, self.best_score

    def optuna_tuning(self, X, y, n_trials=100, cv=5):
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        def objective(trial):
            params = {
                'objective': 'binary:logistic' if self.task == 'classification' else 'reg:squarederror',
                'eval_metric': 'logloss' if self.task == 'classification' else 'rmse',
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
                'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'gamma': trial.suggest_float('gamma', 0, 10),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10, log=True),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10)
            }
            
            model = xgb.XGBClassifier(**params) if self.task == 'classification' else xgb.XGBRegressor(**params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            
            if self.task == 'classification':
                y_pred_proba = model.predict_proba(X_val)[:, 1]
                score = roc_auc_score(y_val, y_pred_proba)
            else:
                y_pred = model.predict(X_val)
                score = -mean_squared_error(y_val, y_pred)
            
            return score
        
        start_time = time.time()
        study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner())
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        self.best_params = study.best_params
        self.best_score = study.best_value
        
        print(f"Optuna调参完成，耗时: {time.time() - start_time:.2f}秒")
        print(f"最佳参数: {self.best_params}")
        print(f"最佳分数: {self.best_score:.4f}")
        
        return self.best_params, self.best_score

    def analyze_parameter_importance(self, optuna_study):
        import optuna.visualization as vis
        
        fig = vis.plot_param_importances(optuna_study)
        fig.show()
        
        return optuna_study.get_param_importances()

    def compare_tuning_methods(self, X, y):
        results = {}
        
        print("=== 网格搜索 ===")
        params_grid, score_grid = self.grid_search(X, y, param_grid={
            'max_depth': [3, 5],
            'learning_rate': [0.01, 0.1],
            'n_estimators': [50, 100]
        })
        results['grid_search'] = {'params': params_grid, 'score': score_grid}
        
        print("\n=== 随机搜索 ===")
        params_random, score_random = self.random_search(X, y, n_iter=20)
        results['random_search'] = {'params': params_random, 'score': score_random}
        
        print("\n=== Optuna调参 ===")
        params_optuna, score_optuna = self.optuna_tuning(X, y, n_trials=30)
        results['optuna'] = {'params': params_optuna, 'score': score_optuna}
        
        print("\n=== 调优方法对比 ===")
        for method, result in results.items():
            print(f"{method}: 分数={result['score']:.4f}")
        
        return results


def demo_parameter_tuning():
    from sklearn.datasets import make_classification
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    
    tuner = ParameterTuner(task='classification')
    
    print("=== 参数调优演示 ===")
    
    print("\n1. 网格搜索示例")
    tuner.grid_search(X, y, param_grid={
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.1],
        'n_estimators': [50, 100]
    })
    
    print("\n2. 随机搜索示例")
    tuner.random_search(X, y, n_iter=20)
    
    print("\n3. Optuna调参示例")
    tuner.optuna_tuning(X, y, n_trials=30)


if __name__ == "__main__":
    demo_parameter_tuning()