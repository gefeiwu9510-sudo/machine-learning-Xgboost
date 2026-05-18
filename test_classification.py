"""
XGBoost 分类任务测试脚本
"""
import sys
import os
import pandas as pd
import numpy as np
import xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.classification import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder


def test_with_src_classifier():
    print("=" * 60)
    print("    测试 1: 使用 src.classification.XGBClassifier")
    print("=" * 60)

    clf = XGBClassifier()

    print("\n1. 加载数据...")
    X, y = clf.load_data('classification_sample.csv', target_column='purchase')
    print(f"   数据形状: {X.shape}")
    print(f"   特征列: {X.columns.tolist()}")
    print(f"   类别分布: {y.value_counts().to_dict()}")

    print("\n2. 划分训练集和测试集...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"   训练集: {X_train.shape}, 测试集: {X_test.shape}")

    print("\n3. 训练二分类模型...")
    clf.train_binary_classifier(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    print("   训练完成!")

    print("\n4. 模型预测...")
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   测试集准确率: {accuracy:.4f}")

    print("\n5. 特征重要性排名:")
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': clf.feature_importances_
    }).sort_values('importance', ascending=False)
    print(importance_df)

    return accuracy


def test_with_standalone_api():
    print("\n" + "=" * 60)
    print("    测试 2: 直接使用 XGBoost API")
    print("=" * 60)

    print("\n1. 加载数据...")
    data_path = './data/classification_sample.csv'
    df = pd.read_csv(data_path)
    print(f"   数据形状: {df.shape}")
    print(f"   特征列: {df.columns.tolist()}")

    print("\n2. 数据预处理...")
    X = df.drop('purchase', axis=1)
    y = df['purchase']

    categorical_cols = X.select_dtypes(include=['object']).columns
    print(f"   需要编码的类别特征: {categorical_cols.tolist()}")
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
    print(f"   类别分布: {y.value_counts().to_dict()}")

    print("\n3. 划分训练集和测试集...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"   训练集: {X_train.shape}, 测试集: {X_test.shape}")

    print("\n4. 训练 XGBoost 模型...")
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        max_depth=3,
        learning_rate=0.1,
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    print("   训练完成!")

    print("\n5. 模型预测...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"   测试集准确率: {accuracy:.4f}")

    print("\n6. 分类报告:")
    print(classification_report(y_test, y_pred))

    print("\n7. 特征重要性:")
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(importance_df)

    return accuracy


def main():
    print("\n" + "#" * 60)
    print("     XGBoost 分类任务完整测试")
    print("#" * 60)

    result1 = test_with_src_classifier()
    result2 = test_with_standalone_api()

    print("\n" + "=" * 60)
    print("    测试结果汇总")
    print("=" * 60)
    print(f"  src.classifier 测试准确率: {result1:.4f}")
    print(f"  Standalone API 测试准确率: {result2:.4f}")
    print("\n  所有测试完成!")


if __name__ == "__main__":
    main()