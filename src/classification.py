import xgboost as xgb
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.utils import class_weight
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns


class XGBClassifier:
    def __init__(self):
        self.model = None
        self.params = None
        self.feature_importances_ = None
        self.label_encoders = {}
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

    def load_data(self, filename='classification_sample.csv', target_column='purchase'):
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
        
        print(f"成功加载分类数据: {filepath}")
        print(f"数据形状: {X.shape}")
        print(f"类别分布: {y.value_counts().to_dict()}")
        
        return X, y

    def train_binary_classifier(self, X, y, params=None, eval_set=None, 
                               early_stopping_rounds=10, verbose=False):
        if params is None:
            self.params = {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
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
        
        self.model = xgb.XGBClassifier(**self.params)
        
        if eval_set is not None:
            self.model.fit(X, y, eval_set=eval_set, verbose=verbose)
        else:
            self.model.fit(X, y)
        
        self.feature_importances_ = self.model.feature_importances_
        return self.model

    def train_multiclass_classifier(self, X, y, params=None, eval_set=None,
                                    early_stopping_rounds=10, verbose=False):
        num_classes = len(np.unique(y))
        
        if params is None:
            self.params = {
                'objective': 'multi:softmax',
                'eval_metric': 'mlogloss',
                'num_class': num_classes,
                'max_depth': 3,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        else:
            self.params = params
            self.params['objective'] = 'multi:softmax'
            self.params['num_class'] = num_classes
        
        if early_stopping_rounds is not None:
            self.params['early_stopping_rounds'] = early_stopping_rounds
        
        self.model = xgb.XGBClassifier(**self.params)
        
        if eval_set is not None:
            self.model.fit(X, y, eval_set=eval_set, verbose=verbose)
        else:
            self.model.fit(X, y)
        
        self.feature_importances_ = self.model.feature_importances_
        return self.model

    def handle_imbalanced_data(self, X, y, strategy='class_weight'):
        if strategy == 'class_weight':
            classes = np.unique(y)
            weights = class_weight.compute_class_weight('balanced', classes=classes, y=y)
            class_weights = dict(zip(classes, weights))
            return class_weights
        
        elif strategy == 'scale_pos_weight':
            pos_ratio = (y == 1).sum() / (y == 0).sum()
            return pos_ratio
        
        elif strategy == 'smote':
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            return X_resampled, y_resampled

    def predict(self, X, threshold=0.5):
        if self.params.get('objective') == 'multi:softmax':
            return self.model.predict(X)
        else:
            probs = self.model.predict_proba(X)[:, 1]
            return (probs >= threshold).astype(int)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def evaluate(self, X, y, threshold=0.5):
        y_pred = self.predict(X, threshold)
        y_proba = self.predict_proba(X)[:, 1] if len(y_proba.shape) > 1 else None
        
        results = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='weighted'),
            'recall': recall_score(y, y_pred, average='weighted'),
            'f1': f1_score(y, y_pred, average='weighted')
        }
        
        if len(np.unique(y)) == 2:
            results['roc_auc'] = roc_auc_score(y, y_proba)
        
        print("分类报告:")
        print(classification_report(y, y_pred))
        print("\n混淆矩阵:")
        print(confusion_matrix(y, y_pred))
        
        return results

    def cross_validation(self, X, y, cv=5, params=None):
        if params is None:
            params = self.params if self.params else {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'random_state': 42
            }
        
        model = xgb.XGBClassifier(**params)
        scores = cross_val_score(model, X, y, cv=StratifiedKFold(cv), scoring='accuracy')
        
        print(f"交叉验证分数: {scores}")
        print(f"平均准确率: {scores.mean():.4f} (+/- {scores.std():.4f})")
        
        return scores

    def plot_confusion_matrix(self, X, y, threshold=0.5):
        y_pred = self.predict(X, threshold)
        cm = confusion_matrix(y, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('混淆矩阵')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.show()

    def plot_roc_curve(self, X, y):
        from sklearn.metrics import roc_curve
        
        y_proba = self.predict_proba(X)[:, 1]
        fpr, tpr, thresholds = roc_curve(y, y_proba)
        roc_auc = roc_auc_score(y, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率')
        plt.ylabel('真阳性率')
        plt.title('ROC曲线')
        plt.legend(loc='lower right')
        plt.show()


def demo_binary_classification():
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=10,
        n_classes=2, weights=[0.7, 0.3], random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = XGBClassifier()
    
    print("=== 二分类任务演示 ===")
    
    print("\n1. 基础训练")
    clf.train_binary_classifier(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    print("\n2. 模型评估")
    results = clf.evaluate(X_test, y_test)
    print(f"\n评估结果: {results}")
    
    print("\n3. 交叉验证")
    clf.cross_validation(X, y, cv=5)


def demo_multiclass_classification():
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=15,
        n_classes=3, n_clusters_per_class=1, random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = XGBClassifier()
    
    print("\n=== 多分类任务演示 ===")
    
    clf.train_multiclass_classifier(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    results = clf.evaluate(X_test, y_test)
    print(f"\n评估结果: {results}")


if __name__ == "__main__":
    demo_binary_classification()
    demo_multiclass_classification()