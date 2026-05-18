import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif, mutual_info_regression, RFE
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score
import xgboost as xgb


class FeatureEngineer:
    def __init__(self):
        self.transformers = {}
        self.selected_features = None
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

    def load_csv_data(self, filename, target_column=None):
        filepath = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        df = pd.read_csv(filepath)
        
        print(f"成功加载数据: {filepath}")
        print(f"数据形状: {df.shape}")
        print(f"特征列: {df.columns.tolist()}")
        
        if target_column is not None:
            if target_column not in df.columns:
                raise ValueError(f"目标列 {target_column} 不存在于数据中")
            
            X = df.drop(target_column, axis=1)
            y = df[target_column]
            print(f"目标列: {target_column}")
            return X, y
        else:
            return df

    def handle_missing_values(self, df, strategy='mean', columns=None):
        if columns is None:
            columns = df.columns
        
        for col in columns:
            if df[col].dtype in ['int64', 'float64']:
                if strategy == 'mean':
                    df[col] = df[col].fillna(df[col].mean())
                elif strategy == 'median':
                    df[col] = df[col].fillna(df[col].median())
                elif strategy == 'mode':
                    df[col] = df[col].fillna(df[col].mode()[0])
                elif strategy == 'zero':
                    df[col] = df[col].fillna(0)
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
        
        return df

    def encode_categorical(self, df, method='label', columns=None):
        if columns is None:
            columns = df.select_dtypes(include=['object', 'category']).columns
        
        for col in columns:
            if method == 'label':
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.transformers[f'label_encoder_{col}'] = le
            elif method == 'onehot':
                ohe = OneHotEncoder(sparse_output=False, drop='first')
                encoded = ohe.fit_transform(df[[col]])
                feature_names = [f"{col}_{cat}" for cat in ohe.categories_[0][1:]]
                encoded_df = pd.DataFrame(encoded, columns=feature_names, index=df.index)
                df = df.drop(col, axis=1)
                df = pd.concat([df, encoded_df], axis=1)
                self.transformers[f'onehot_encoder_{col}'] = ohe
        
        return df

    def create_interaction_features(self, df, feature_pairs):
        for pair in feature_pairs:
            col1, col2 = pair
            if col1 in df.columns and col2 in df.columns:
                df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
                df[f'{col1}_plus_{col2}'] = df[col1] + df[col2]
                df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-10)
        
        return df

    def create_polynomial_features(self, df, columns=None, degree=2):
        if columns is None:
            columns = df.select_dtypes(include=['int64', 'float64']).columns
        
        for col in columns:
            for d in range(2, degree + 1):
                df[f'{col}^{d}'] = df[col] ** d
        
        return df

    def feature_scaling(self, df, method='standard', columns=None):
        if columns is None:
            columns = df.select_dtypes(include=['int64', 'float64']).columns
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        
        df[columns] = scaler.fit_transform(df[columns])
        self.transformers['scaler'] = scaler
        
        return df

    def select_features_by_importance(self, X, y, task='classification', n_features=10):
        if task == 'classification':
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        
        model.fit(X, y)
        importances = model.feature_importances_
        
        feature_importance_df = pd.DataFrame({
            'feature': X.columns if isinstance(X, pd.DataFrame) else [f'feature_{i}' for i in range(X.shape[1])],
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        self.selected_features = feature_importance_df['feature'].head(n_features).tolist()
        
        if isinstance(X, pd.DataFrame):
            return X[self.selected_features], feature_importance_df
        else:
            return X[:, :n_features], feature_importance_df

    def select_features_by_mi(self, X, y, task='classification', k=10):
        if task == 'classification':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
        else:
            selector = SelectKBest(score_func=mutual_info_regression, k=k)
        
        selector.fit(X, y)
        
        if isinstance(X, pd.DataFrame):
            mask = selector.get_support()
            self.selected_features = X.columns[mask].tolist()
            return X[self.selected_features], selector.scores_
        else:
            return selector.transform(X), selector.scores_

    def select_features_by_rfe(self, X, y, task='classification', n_features=10):
        if task == 'classification':
            estimator = xgb.XGBClassifier(objective='binary:logistic', random_state=42)
        else:
            estimator = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
        
        selector = RFE(estimator, n_features_to_select=n_features)
        selector.fit(X, y)
        
        if isinstance(X, pd.DataFrame):
            self.selected_features = X.columns[selector.support_].tolist()
            return X[self.selected_features], selector.ranking_
        else:
            return selector.transform(X), selector.ranking_

    def create_statistical_features(self, df, group_cols, target_col):
        agg_funcs = {
            target_col: ['mean', 'median', 'std', 'min', 'max', 'count']
        }
        group_stats = df.groupby(group_cols).agg(agg_funcs).reset_index()
        group_stats.columns = ['_'.join(col).strip() for col in group_stats.columns.values]
        df = df.merge(group_stats, on=group_cols, how='left')
        
        return df

    def create_time_features(self, df, datetime_col):
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df[f'{datetime_col}_year'] = df[datetime_col].dt.year
        df[f'{datetime_col}_month'] = df[datetime_col].dt.month
        df[f'{datetime_col}_day'] = df[datetime_col].dt.day
        df[f'{datetime_col}_hour'] = df[datetime_col].dt.hour
        df[f'{datetime_col}_dayofweek'] = df[datetime_col].dt.dayofweek
        df[f'{datetime_col}_is_weekend'] = (df[datetime_col].dt.dayofweek >= 5).astype(int)
        
        return df

    def pipeline(self, df, y=None, task='classification'):
        df = self.handle_missing_values(df)
        df = self.encode_categorical(df)
        df = self.create_polynomial_features(df, degree=2)
        
        if y is not None:
            df, importance_df = self.select_features_by_importance(df, y, task, n_features=min(20, df.shape[1]))
            return df, importance_df
        else:
            return df


def demo_feature_engineering():
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=10, random_state=42)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    
    engineer = FeatureEngineer()
    
    print("=== 特征工程演示 ===")
    
    X_processed, importance = engineer.pipeline(X, y, task='classification')
    print(f"原始特征数: {X.shape[1]}, 处理后特征数: {X_processed.shape[1]}")
    print("\n特征重要性排名:")
    print(importance.head(10))
    
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    model = xgb.XGBClassifier(objective='binary:logistic', random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n使用处理后的特征训练模型，准确率: {accuracy:.4f}")


if __name__ == "__main__":
    demo_feature_engineering()