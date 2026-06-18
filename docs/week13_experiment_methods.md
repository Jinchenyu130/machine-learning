# 第3章 实验方法

## 3.1 实验设计

本实验旨在构建保险客户移动房车险购买预测模型，通过机器学习算法对客户数据进行分类预测。实验采用监督学习方法，将客户购买移动房车险的行为作为二分类问题进行处理。

### 3.1.1 数据划分策略

为确保模型的泛化能力和评估的可靠性，本实验采用分层划分策略将数据集划分为训练集、验证集和测试集三部分：

1. **训练集（Training Set）**：占总数据的80%，用于模型参数的学习和训练
2. **验证集（Validation Set）**：从原始训练集中划分20%，用于模型选择、超参数调优和防止过拟合
3. **测试集（Test Set）**：独立的4000条样本，用于最终模型性能评估

数据划分采用分层抽样（Stratified Sampling）方法，确保各数据集中正负样本比例保持一致。具体划分结果如下：

| 数据集 | 样本数量 | 占比 | 正样本数 | 负样本数 |
|--------|----------|------|----------|----------|
| 训练集 | 1,432 | 80.0% | 556 | 876 |
| 验证集 | 359 | 20.0% | 140 | 219 |
| 测试集 | 4,000 | - | 1,573 | 2,427 |

### 3.1.2 特征预处理

由于逻辑回归等算法对特征尺度敏感，本实验对数值型特征进行标准化处理。采用Z-score标准化方法，将特征转换为均值为0、标准差为1的分布：

$$x_{scaled} = \frac{x - \mu}{\sigma}$$

其中，$\mu$为特征均值，$\sigma$为特征标准差。标准化参数仅基于训练集计算，然后应用于验证集和测试集，以避免数据泄露。

## 3.2 候选算法选择

基于数据特点（高维特征、结构化数据、二分类任务），本实验选择以下三种机器学习算法作为候选模型：

### 3.2.1 逻辑回归（Logistic Regression）

逻辑回归作为基线模型，具有以下优势：
- 模型简单，可解释性强
- 训练速度快，适合大规模数据
- 输出概率值，便于业务理解

**初始超参数配置：**
- C（正则化强度）：1.0
- penalty（正则化类型）：L2
- solver（优化算法）：lbfgs
- max_iter（最大迭代次数）：1000

### 3.2.2 随机森林（Random Forest）

随机森林是集成学习方法，通过构建多棵决策树并投票得出最终结果：
- 能够处理高维特征，自动进行特征选择
- 对异常值和噪声具有较强鲁棒性
- 不易过拟合，泛化能力好

**初始超参数配置：**
- n_estimators（树的数量）：100
- max_depth（最大深度）：10
- min_samples_split（内部节点再划分所需最小样本数）：5
- min_samples_leaf（叶子节点最小样本数）：2
- max_features（特征采样比例）：sqrt

### 3.2.3 XGBoost

XGBoost（eXtreme Gradient Boosting）是梯度提升决策树的高效实现：
- 在结构化数据上表现优异
- 支持正则化，防止过拟合
- 具有特征重要性评估功能

**初始超参数配置：**
- n_estimators（迭代次数）：100
- max_depth（树的最大深度）：6
- learning_rate（学习率）：0.1
- subsample（样本采样比例）：0.8
- colsample_bytree（特征采样比例）：0.8

## 3.3 模型评估指标

为全面评估模型性能，本实验采用以下评估指标：

1. **准确率（Accuracy）**：预测正确的样本占总样本的比例
2. **精确率（Precision）**：预测为正样本中实际为正样本的比例
3. **召回率（Recall）**：实际为正样本中被正确预测的比例
4. **F1-Score**：精确率和召回率的调和平均数
5. **AUC-ROC**：ROC曲线下面积，衡量模型区分正负样本的能力

## 3.4 超参数调优

为获得最优模型性能，本实验采用网格搜索（Grid Search）结合交叉验证进行超参数调优。以XGBoost为例，调优参数空间包括：

- max_depth: [3, 5, 7]
- learning_rate: [0.05, 0.1, 0.2]
- n_estimators: [50, 100, 200]

采用3折交叉验证，以F1-Score作为优化目标，选择使验证集性能最优的超参数组合。

---

## 3.5 Experimental Methods

### 3.5.1 Dataset Partitioning

In this study, we employed a stratified sampling strategy to partition the dataset into training, validation, and test sets. The training set comprises 80% of the data (1,432 samples) for model parameter learning, while the validation set (359 samples, 20%) is used for model selection and hyperparameter tuning. An independent test set of 4,000 samples is reserved for final performance evaluation. Stratified sampling ensures consistent positive-to-negative sample ratios across all subsets.

### 3.5.2 Feature Preprocessing

Z-score standardization was applied to normalize numerical features, transforming them into distributions with zero mean and unit standard deviation. The standardization parameters were computed exclusively from the training set and then applied to validation and test sets to prevent data leakage.

### 3.5.3 Candidate Algorithms

Three machine learning algorithms were selected as candidate models based on the characteristics of the dataset (high-dimensional features, structured data, binary classification task):

1. **Logistic Regression**: Serving as the baseline model with strong interpretability
2. **Random Forest**: An ensemble method robust to high-dimensional data and outliers
3. **XGBoost**: A gradient boosting framework optimized for structured data

### 3.5.4 Model Evaluation

Comprehensive evaluation metrics were employed including Accuracy, Precision, Recall, F1-Score, and AUC-ROC. Grid Search combined with 3-fold cross-validation was utilized for hyperparameter optimization, with F1-Score as the optimization objective.

### 3.5.5 Initial Hyperparameter Configurations

The initial hyperparameter settings for each algorithm are summarized in Table 1.

**Table 1: Initial Hyperparameter Configurations**

| Algorithm | Parameter | Value |
|-----------|-----------|-------|
| Logistic Regression | C | 1.0 |
| | penalty | L2 |
| | solver | lbfgs |
| | max_iter | 1000 |
| Random Forest | n_estimators | 100 |
| | max_depth | 10 |
| | min_samples_split | 5 |
| | min_samples_leaf | 2 |
| | max_features | sqrt |
| XGBoost | n_estimators | 100 |
| | max_depth | 6 |
| | learning_rate | 0.1 |
| | subsample | 0.8 |
| | colsample_bytree | 0.8 |
