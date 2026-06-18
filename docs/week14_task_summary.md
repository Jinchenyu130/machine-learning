# 任务完成情况总结

## 一、任务概述

本次任务基于车险投保数据集，完成了从评估指标确定、多模型对比实验、性能分析、超参数调优到实验报告撰写的完整机器学习建模流程。目标变量为"是否投保车险（移动房车险数量）"，属于典型的二分类问题。

## 二、任务完成情况

### 1. 评估指标确定（任务1）

针对车险投保预测这一不平衡二分类任务，选用了 **Accuracy、Precision、Recall、F1-score、AUC** 五个指标。选择依据充分考虑了业务场景：精确率控制营销成本，召回率减少客户流失，F1-score 综合平衡两者，AUC 评估模型排序能力。类别不平衡（正负比约15:1）使得单一准确率指标容易产生误导，因此采用多维度评估体系。

### 2. 多模型对比实验（任务2）

完成了 **6种模型** 的对比实验，包括：
- **Logistic Regression**（逻辑回归）
- **Decision Tree**（决策树）
- **Random Forest**（随机森林）
- **Gradient Boosting**（梯度提升树）
- **Naive Bayes**（朴素贝叶斯）
- **KNN**（K近邻）

各模型均使用 `class_weight='balanced'` 处理类别不平衡问题，确保实验公平性。

### 3. 性能对比与差异分析（任务3）

**Random Forest 以 F1=0.2156 取得最优表现**，主要得益于：
- Bagging 集成策略降低过拟合
- 特征随机性增强鲁棒性
- 自动特征重要性筛选

**Logistic Regression 召回率最高（0.5462）**，但精确率偏低，存在较多误报。**Gradient Boosting 和 KNN 虽然准确率高（>93%），但召回率极低（<4%）**，几乎无法识别投保客户，不适合本业务场景。差异根源在于模型对类别不平衡的处理能力不同。

### 4. 超参数调优（任务4）

对最优模型 Random Forest 使用 GridSearchCV 进行调优，搜索了 `n_estimators`、`max_depth`、`min_samples_split`、`criterion` 等关键参数。最优配置为 `gini, max_depth=10, min_samples_split=10, n_estimators=100`，交叉验证 F1 达到 0.2490，测试集 F1 提升至 0.2187。

### 5. 实验报告撰写（任务5）

已完成包含中英文的实验结果与分析文档，涵盖：评估指标选择依据、模型对比结果表格、性能差异深度分析、超参数调优过程、特征重要性解读、英文结果分析（Results Analysis in English）等完整内容。

## 三、关键发现

1. **数据不平衡是核心挑战**：正负样本比约15:1，导致所有模型的绝对F1分数偏低
2. **Random Forest 最适合本场景**：在精确率和召回率之间取得最佳平衡
3. **重要特征符合业务直觉**：投保车险数量、购买力水平、平均收入是Top 3预测因子
4. **高准确率≠好模型**：Gradient Boosting 准确率93.97%但F1仅0.055，说明评估指标选择至关重要

## 四、文件清单

| 文件名 | 说明 |
|--------|------|
| model_comparison_v2.py | 主程序代码 |
| model_comparison_results.csv | 模型对比结果 |
| model_comparison.png | 模型性能对比图 |
| roc_curves.png | ROC曲线对比图 |
| feature_importance.png | 特征重要性图 |
| 实验结果与分析.md | 完整实验报告 |
| 任务完成总结.md | 本总结文档 |

## 五、改进方向

1. 采用 SMOTE/ADASYN 等过采样技术缓解类别不平衡
2. 尝试 XGBoost/LightGBM/CatBoost 等更先进的梯度提升框架
3. 引入交叉验证评估替代单一训练测试划分
4. 构建模型融合策略（Stacking/Voting）进一步提升性能
