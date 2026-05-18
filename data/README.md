# Data 文件夹

此文件夹包含用于测试和演示的示例数据集。

## 文件说明

- `classification_sample.csv` - 二分类任务示例数据集
- `regression_sample.csv` - 房价预测回归任务示例数据集

## 数据格式

### 分类数据 (classification_sample.csv)
列说明：
- age: 客户年龄
- income: 年收入
- education: 教育水平 (high_school, bachelor, master, phd)
- work_experience: 工作经验年限
- family_size: 家庭成员数量
- has_loan: 是否有贷款 (0 或 1)
- credit_score: 信用评分
- purchase: 目标变量 - 客户是否购买 (0 或 1)

### 回归数据 (regression_sample.csv)
列说明：
- square_footage: 房屋面积（平方英尺）
- bedrooms: 卧室数量
- bathrooms: 浴室数量
- year_built: 建造年份
- lot_size: 地块面积（英亩）
- garage_size: 车库空间数量
- price: 目标变量 - 房价

## 添加自定义数据

如需使用自己的数据集：
1. 将 CSV 文件放入此文件夹
2. 确保目标变量命名正确（如 'target', 'label', 'price' 等）
3. 在 src 文件的数据加载函数中指定正确的文件名和目标列名

## 使用示例

```python
from src.classification import XGBClassifier

clf = XGBClassifier()
X, y = clf.load_data('your_data.csv', target_column='your_target')
```