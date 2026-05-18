# XGBoost 代码库

一个全面的 XGBoost 学习和实践代码库，包含基础 API 使用、参数调优、特征工程、分类/回归任务实战、模型可解释性分析以及与其他集成学习算法的对比实验。

## 项目结构

```
xgboost/
├── data/                    # 数据文件夹
│   ├── classification_sample.csv # 分类任务示例数据
│   ├── regression_sample.csv     # 回归任务示例数据
│   └── README.md              # 数据说明
├── src/                    # 源代码目录
│   ├── __init__.py
│   ├── base_api.py         # XGBoost基础API使用
│   ├── parameter_tuning.py # 参数调优
│   ├── feature_engineering.py # 特征工程
│   ├── classification.py   # 分类任务实战
│   ├── regression.py       # 回归任务实战
│   ├── interpretability.py # 模型可解释性分析
│   └── comparison.py       # 与LightGBM、CatBoost对比
├── notebooks/              # Jupyter Notebook示例
│   ├── 01_xgboost_basics.ipynb
│   ├── 02_parameter_tuning.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_classification.ipynb
│   ├── 05_regression.ipynb
│   ├── 06_interpretability.ipynb
│   └── 07_algorithm_comparison.ipynb
├── tests/                  # 测试文件
│   ├── __init__.py
│   ├── test_base_api.py
│   ├── test_parameter_tuning.py
│   ├── test_feature_engineering.py
│   ├── test_classification.py
│   ├── test_regression.py
│   ├── test_interpretability.py
│   └── test_comparison.py
├── test_classification.py   # 分类任务测试脚本
├── test_regression.py       # 回归任务测试脚本
├── requirements.txt        # 依赖列表
└── README.md              # 项目说明
```

## 功能模块

### 1. 基础 API 使用
- XGBoost 安装与环境配置
- DMatrix 数据结构
- 基础训练与预测流程
- XGBoost 与 scikit-learn 接口

### 2. 参数调优
- 网格搜索 (Grid Search)
- 随机搜索 (Random Search)
- 贝叶斯优化 (Bayesian Optimization)
- Optuna 自动调参

### 3. 特征工程
- 缺失值处理
- 特征编码
- 特征选择
- 特征交互

### 4. 分类任务实战
- 二分类任务
- 多分类任务
- 不平衡数据处理
- 评估指标

### 5. 回归任务实战
- 线性回归
- 非线性回归
- 评估指标
- 自定义损失函数

### 6. 模型可解释性
- SHAP 值分析
- LIME 局部解释
- 特征重要性
- 部分依赖图

### 7. 算法对比
- XGBoost vs LightGBM
- XGBoost vs CatBoost
- 性能对比
- 结果可视化

### 8. 数据管理
- 支持从 `data/` 文件夹加载真实数据
- 分类任务数据：`classification_sample.csv`
- 回归任务数据：`regression_sample.csv`
- 自动处理类别特征编码

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方式

### 运行示例 Notebooks

```bash
cd notebooks
jupyter notebook
```

### 运行测试

```bash
cd tests
python -m pytest . -v
```

## 贡献

欢迎提交 Issue 和 Pull Request！

## 许可证

MIT License