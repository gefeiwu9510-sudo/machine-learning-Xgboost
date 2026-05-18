"""
XGBoost 回归任务测试脚本
"""
import sys
import os
import pandas as pd
import numpy as np
import xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.regression import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder


def test_with_src_regressor():
    print("=" * 60)
    print("    测试 1: 使用 src.regression.XGBRegressor")
    print("=" * 60)

    reg = XGBRegressor()

    print("\n1. 加载数据...")
    X, y = reg.load_data('regression_sample.csv', target_column='price')
    print(f"   数据形状: {X.shape}")
    print(f"   特征列: {X.columns.tolist()}")

    print("\n2. 划分训练集和测试集...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"   训练集: {X_train.shape}, 测试集: {X_test.shape}")

    print("\n3. 训练回归模型...")
    reg.train_regressor(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    print("   训练完成!")

    print("\n4. 模型预测...")
    y_pred = reg.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"   MSE: {mse:.4f}")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE: {mae:.4f}")
    print(f"   R2: {r2:.4f}")

    print("\n5. 特征重要性排名:")
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': reg.feature_importances_
    }).sort_values('importance', ascending=False)
    print(importance_df)

    return rmse, r2


def test_with_standalone_api():
    print("\n" + "=" * 60)
    print("    测试 2: 直接使用 XGBoost API")
    print("=" * 60)

    print("\n1. 加载数据...")
    data_path = './data/regression_sample.csv'
    df = pd.read_csv(data_path)
    print(f"   数据形状: {df.shape}")
    print(f"   特征列: {df.columns.tolist()}")

    print("\n2. 数据预处理...")
    X = df.drop('price', axis=1)
    y = df['price']

    categorical_cols = X.select_dtypes(include=['object']).columns
    print(f"   需要编码的类别特征: {categorical_cols.tolist()}")
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
    print(f"   目标值范围: [{y.min():.2f}, {y.max():.2f}]")
    print(f"   目标值均值: {y.mean():.2f}")

    print("\n3. 划分训练集和测试集...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"   训练集: {X_train.shape}, 测试集: {X_test.shape}")

    print("\n4. 训练 XGBoost 回归模型...")
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        max_depth=3,
        learning_rate=0.1,
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    print("   训练完成!")

    print("\n5. 模型预测...")
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"   MSE: {mse:.4f}")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE: {mae:.4f}")
    print(f"   R2: {r2:.4f}")

    print("\n6. 特征重要性:")
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(importance_df)

    return rmse, r2


def main():
    print("\n" + "#" * 60)
    print("     XGBoost 回归任务完整测试")
    print("#" * 60)

    rmse1, r2_1 = test_with_src_regressor()
    rmse2, r2_2 = test_with_standalone_api()

    print("\n" + "=" * 60)
    print("    测试结果汇总")
    print("=" * 60)
    print(f"  src.regressor 测试 - RMSE: {rmse1:.4f}, R2: {r2_1:.4f}")
    print(f"  Standalone API 测试 - RMSE: {rmse2:.4f}, R2: {r2_2:.4f}")
    print("\n  所有测试完成!")


if __name__ == "__main__":
    main()