# 实验结果与分析

## 一、评估指标选择依据

本实验针对车险投保预测这一二分类任务，选用了 **Accuracy（准确率）、Precision（精确率）、Recall（召回率）、F1-score（F1分数）和 AUC（曲线下面积）** 五个评估指标，选择依据如下：

1. **Accuracy**：衡量模型整体分类正确率，反映模型的综合预测能力。但由于数据集存在类别不平衡（正负样本比例约 15:1），单独使用准确率可能产生误导。

2. **Precision & Recall**：在保险营销场景中，精确率反映"预测会投保的客户中实际投保的比例"，召回率反映"实际投保的客户中被成功预测出的比例"。两者分别对应业务中的"营销资源浪费"和"潜在客户流失"风险。

3. **F1-score**：精确率和召回率的调和平均，综合衡量模型在不平衡数据上的性能，是本次实验选择最优模型的主要依据。

4. **AUC**：反映模型区分正负样本的能力，对类别不平衡不敏感，适合作为模型排序能力的评价标准。

---

## 二、模型对比实验结果

本次实验共对比了 6 种机器学习模型，各模型在测试集上的性能表现如下：

| 模型 | Accuracy | Precision | Recall | F1 | AUC | 训练时间(s) |
|------|----------|-----------|--------|-----|-----|------------|
| Logistic Regression | 0.7230 | 0.1150 | **0.5462** | 0.1901 | 0.7088 | 0.557 |
| Decision Tree | 0.6925 | 0.0981 | 0.5084 | 0.1644 | 0.6330 | 0.030 |
| **Random Forest** | 0.8818 | **0.1781** | 0.2731 | **0.2156** | 0.7180 | 0.205 |
| Gradient Boosting | **0.9397** | 0.4118 | 0.0294 | 0.0549 | **0.7216** | 0.857 |
| Naive Bayes | 0.5803 | 0.0922 | 0.6849 | 0.1626 | 0.6772 | 0.013 |
| KNN | 0.9387 | 0.3600 | 0.0378 | 0.0684 | 0.6024 | 2.580 |

---

## 三、各模型性能差异分析

### 3.1 整体表现

从 F1-score 来看，**Random Forest（随机森林）** 表现最优（F1=0.2156），其次是 Logistic Regression（F1=0.1901）。Gradient Boosting 和 KNN 虽然准确率较高（>0.93），但召回率极低（<0.04），导致 F1 分数很差，说明这两种模型对少数类（投保客户）几乎无法识别。

### 3.2 差异原因分析

**（1）Random Forest 表现最优的原因**

- **集成学习优势**：随机森林通过 Bagging 策略集成多棵决策树，有效降低过拟合风险，提升泛化能力。
- **特征随机性**：每棵树随机选择特征子集进行分裂，增强了模型对高维数据的鲁棒性。
- **类别不平衡处理**：通过 `class_weight='balanced'` 自动调整样本权重，使模型更关注少数类。
- **特征重要性筛选**：能自动识别对预测贡献大的特征，如"投保车险数量"、"购买力水平"等。

**（2）Logistic Regression 召回率最高的原因**

- 作为线性模型，对数据分布假设较强，在类别不平衡时倾向于将更多样本预测为正类，因此召回率最高（0.5462），但精确率较低（0.1150），存在较多误报。

**（3）Gradient Boosting / KNN 召回率极低的原因**

- **Gradient Boosting**：通过串行训练弱学习器，对多数类（不投保）拟合过好，在严重不平衡数据上容易"忽视"少数类。
- **KNN**：基于局部邻域投票，在不平衡数据中，正样本容易被周围的大量负样本"淹没"。

**（4）Naive Bayes 表现分析**

- 假设特征间条件独立，但实际数据中特征相关性较强，导致模型性能受限。但其召回率较高（0.6849），说明对正样本有一定识别能力。

**（5）Decision Tree 表现分析**

- 单棵决策树容易过拟合，且对类别不平衡敏感，因此整体性能一般。但训练速度最快（0.03s），适合作为基线模型。

---

## 四、最优模型超参数调优

以 Random Forest 为最优模型，使用 GridSearchCV 进行超参数调优，搜索空间如下：

| 参数 | 搜索范围 |
|------|---------|
| n_estimators | [50, 100, 200] |
| max_depth | [5, 10, 15, None] |
| min_samples_split | [2, 5, 10] |
| criterion | ['gini', 'entropy'] |

### 调优结果

- **最优参数**：`criterion='gini', max_depth=10, min_samples_split=10, n_estimators=100`
- **最优交叉验证 F1 分数**：0.2490

### 调优前后性能对比

| 指标 | 调优前 | 调优后 | 变化 |
|------|--------|--------|------|
| Accuracy | 0.8818 | **0.8892** | ↑ +0.74% |
| Precision | 0.1781 | **0.1884** | ↑ +1.03% |
| Recall | 0.2731 | **0.2605** | ↓ -1.26% |
| **F1** | 0.2156 | **0.2187** | ↑ +0.31% |
| AUC | 0.7180 | **0.7153** | ↓ -0.27% |

调优后，模型在准确率和精确率上有所提升，F1 分数略有改善。`max_depth=10` 和 `min_samples_split=10` 的设置有效控制了树的复杂度，防止过拟合。

---

## 五、特征重要性分析

调优后的 Random Forest 模型中，Top 5 重要特征为：

1. **投保车险数量** - 客户已有车险数量是预测房车险投保的最强指标
2. **购买力水平** - 反映客户经济实力，与保险购买意愿正相关
3. **平均收入** - 收入水平直接影响保险消费能力
4. **投保家庭意外险数量** - 反映客户保险意识
5. **有子女** - 家庭结构影响保险需求

---

## 六、英文结果分析 (Results Analysis in English)

### 6.1 Experimental Setup

This experiment conducted a comparative analysis of six machine learning models for predicting car insurance purchases. The dataset contains 5,822 training samples and 4,000 test samples with 64 features. The target variable is highly imbalanced, with a positive-to-negative ratio of approximately 1:15.

### 6.2 Key Findings

**Random Forest emerged as the best-performing model** with an F1-score of 0.2156, outperforming all other models. This can be attributed to its ensemble learning mechanism, which effectively reduces overfitting through bootstrap aggregating and random feature selection. The balanced class weight strategy also helped mitigate the impact of class imbalance.

**Logistic Regression achieved the highest recall (0.5462)** but suffered from low precision (0.1150), indicating a high false positive rate. This is typical for linear models on imbalanced datasets, as they tend to classify more samples as positive to maximize recall.

**Gradient Boosting and KNN showed poor recall (<0.04)** despite high accuracy (>0.93). These models were dominated by the majority class and failed to identify potential insurance buyers, making them unsuitable for this business scenario.

### 6.3 Hyperparameter Tuning Results

Grid search optimization improved the Random Forest model's F1-score from 0.2156 to 0.2187. The optimal configuration (`max_depth=10`, `min_samples_split=10`, `n_estimators=100`) effectively controlled model complexity and prevented overfitting. The relatively modest improvement suggests that the default parameters were already well-suited for this dataset.

### 6.4 Business Implications

The top predictive features—existing insurance count, purchasing power level, and average income—align with business intuition. Insurance companies should prioritize marketing efforts toward customers with multiple existing policies and higher purchasing power, as they demonstrate stronger insurance awareness and financial capacity.

### 6.5 Limitations and Future Work

The overall F1-scores remain relatively low due to severe class imbalance. Future work could explore advanced resampling techniques (SMOTE, ADASYN), cost-sensitive learning, or deep learning approaches to further improve minority class detection. Additionally, incorporating temporal features and customer behavior data could enhance prediction accuracy.

---

## 七、结论

本实验通过对比 6 种机器学习模型，确定了 **Random Forest** 为车险投保预测任务的最优模型，并通过超参数调优进一步提升了模型性能。实验结果表明，在严重类别不平衡的数据集上，集成学习方法（如随机森林）结合适当的类别权重调整，能够有效平衡精确率和召回率，取得最佳的综合性能。
