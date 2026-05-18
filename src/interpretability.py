import xgboost as xgb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class ModelInterpreter:
    def __init__(self, model):
        self.model = model
        self.shap_values = None
        self.explainer = None

    def plot_feature_importance(self, importance_type='weight', top_n=10):
        importances = self.model.get_score(importance_type=importance_type)
        importance_df = pd.DataFrame({
            'feature': list(importances.keys()),
            'importance': list(importances.values())
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x='importance', y='feature', data=importance_df)
        plt.title(f'特征重要性 ({importance_type})')
        plt.xlabel('重要性得分')
        plt.ylabel('特征')
        plt.show()
        
        return importance_df

    def analyze_shap(self, X, sample_size=100):
        import shap
        
        if isinstance(X, pd.DataFrame):
            X_sample = X.sample(min(sample_size, len(X)), random_state=42)
        else:
            X_sample = X[np.random.choice(X.shape[0], min(sample_size, X.shape[0]), replace=False)]
        
        self.explainer = shap.TreeExplainer(self.model)
        self.shap_values = self.explainer.shap_values(X_sample)
        
        return self.shap_values

    def plot_shap_summary(self, X, sample_size=100):
        import shap
        
        if self.shap_values is None:
            self.analyze_shap(X, sample_size)
        
        plt.figure(figsize=(12, 8))
        shap.summary_plot(self.shap_values, X, plot_type='bar')
        plt.title('SHAP 值汇总图')
        plt.show()

    def plot_shap_force(self, X, index=0):
        import shap
        
        if self.explainer is None:
            self.analyze_shap(X)
        
        if isinstance(X, pd.DataFrame):
            instance = X.iloc[[index]]
        else:
            instance = X[[index]]
        
        shap.force_plot(
            self.explainer.expected_value,
            self.shap_values[index],
            instance,
            matplotlib=True
        )
        plt.title(f'第 {index} 个样本的 SHAP 力图')
        plt.show()

    def plot_shap_dependence(self, X, feature_index=0, sample_size=100):
        import shap
        
        if self.shap_values is None:
            self.analyze_shap(X, sample_size)
        
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(feature_index, self.shap_values, X)
        plt.title(f'特征 {feature_index} 的 SHAP 依赖图')
        plt.show()

    def analyze_lime(self, X, y, index=0, num_features=10):
        from lime import lime_tabular
        
        if isinstance(X, pd.DataFrame):
            feature_names = X.columns.tolist()
            X_np = X.values
            instance = X.iloc[[index]].values[0]
        else:
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
            X_np = X
            instance = X[index]
        
        explainer = lime_tabular.LimeTabularExplainer(
            X_np,
            feature_names=feature_names,
            class_names=['0', '1'],
            mode='classification'
        )
        
        explanation = explainer.explain_instance(
            instance,
            self.model.predict_proba,
            num_features=num_features
        )
        
        explanation.show_in_notebook(show_table=True)
        return explanation

    def plot_partial_dependence(self, X, feature_index=0, grid_resolution=100):
        from sklearn.inspection import partial_dependence, plot_partial_dependence
        
        if isinstance(X, pd.DataFrame):
            features = [feature_index]
        else:
            features = [feature_index]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        plot_partial_dependence(
            self.model, X, features,
            grid_resolution=grid_resolution, ax=ax
        )
        plt.title(f'特征 {feature_index} 的部分依赖图')
        plt.show()

    def plot_tree(self, tree_index=0, rankdir='UT'):
        xgb.plot_tree(self.model, num_trees=tree_index, rankdir=rankdir)
        plt.title(f'决策树可视化 (第 {tree_index} 棵树)')
        plt.show()

    def get_decision_path(self, X):
        dmatrix = xgb.DMatrix(X)
        return self.model.predict(dmatrix, pred_leaf=True)

    def explain_prediction(self, X, index=0, method='shap'):
        if method == 'shap':
            self.plot_shap_force(X, index)
        elif method == 'lime':
            self.analyze_lime(X, None, index)
        
        return None


def demo_interpretability():
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    X, y = make_classification(n_samples=500, n_features=10, n_informative=5, random_state=42)
    X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        max_depth=3,
        learning_rate=0.1,
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    interpreter = ModelInterpreter(model)
    
    print("=== 模型可解释性分析演示 ===")
    
    print("\n1. 特征重要性")
    interpreter.plot_feature_importance()
    
    print("\n2. SHAP 汇总图")
    interpreter.plot_shap_summary(X_test)
    
    print("\n3. SHAP 力图")
    interpreter.plot_shap_force(X_test, index=0)
    
    print("\n4. SHAP 依赖图")
    interpreter.plot_shap_dependence(X_test, feature_index=0)
    
    print("\n5. 决策树可视化")
    interpreter.plot_tree(tree_index=0)


if __name__ == "__main__":
    demo_interpretability()