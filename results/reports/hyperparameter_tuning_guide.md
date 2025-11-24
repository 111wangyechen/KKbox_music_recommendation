# 超参数调试系统使用指南 / Hyperparameter Tuning System Guide

## 系统概述 / System Overview

本超参数调试系统专为KKBOX音乐推荐系统设计，支持多种机器学习模型的超参数优化、结果对比分析和可视化展示。

This hyperparameter tuning system is specifically designed for the KKBOX music recommendation system, supporting hyperparameter optimization, result comparison analysis, and visualization for multiple machine learning models.

## 支持的模型类型 / Supported Model Types

### 1. LightGBM
- **可调超参数**:
  - `n_estimators`: 树的数量 [50, 100, 200, 300]
  - `learning_rate`: 学习率 [0.001, 0.01, 0.05, 0.1, 0.2]
  - `max_depth`: 树的最大深度 [3, 5, 7, 9, -1]
  - `num_leaves`: 叶子节点数 [15, 31, 63, 127]
  - `subsample`: 样本采样比例 [0.6, 0.8, 0.9, 1.0]
  - `colsample_bytree`: 特征采样比例 [0.6, 0.8, 0.9, 1.0]
  - `reg_alpha`: L1正则化 [0, 0.1, 0.5, 1.0]
  - `reg_lambda`: L2正则化 [0, 0.1, 0.5, 1.0]
  - `min_child_samples`: 最小子样本数 [5, 10, 20, 30]

### 2. Logistic Regression
- **可调超参数**:
  - `C`: 正则化强度 [0.001, 0.01, 0.1, 1, 10, 100]
  - `penalty`: 正则化类型 ['l1', 'l2', 'elasticnet']
  - `solver`: 优化器 ['liblinear', 'saga', 'lbfgs']
  - `max_iter`: 最大迭代次数 [100, 500, 1000, 2000]
  - `class_weight`: 类权重 [None, 'balanced']

## 核心功能 / Core Features

### 1. 超参数搜索方法 / Hyperparameter Search Methods

#### 网格搜索 (Grid Search)
```python
tuner = HyperparameterTuner(model_type='lightgbm')
results = tuner.grid_search_tuning(X_train, X_test, y_train, y_test)
```

#### 随机搜索 (Random Search)
```python
results = tuner.random_search_tuning(X_train, X_test, y_train, y_test, n_iter=20)
```

#### 手动调试 (Manual Tuning)
```python
param_combinations = [
    {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 5},
    {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 7}
]
results = tuner.manual_tuning(X_train, X_test, y_train, y_test, param_combinations)
```

### 2. 性能评估指标 / Performance Metrics

系统自动计算以下核心指标：
- **Accuracy (准确率)**: 分类正确的样本比例
- **Precision (精确率)**: 预测为正例中实际为正例的比例
- **Recall (召回率)**: 实际正例中被正确预测的比例
- **F1 Score**: 精确率和召回率的调和平均
- **AUC Score**: ROC曲线下面积
- **Log Loss**: 对数损失

### 3. 可视化功能 / Visualization Features

#### 单模型对比图表
- **柱状图**: 不同参数组合的性能对比
- **折线图**: 训练过程中的损失变化
- **雷达图**: 多维度性能展示

#### 多模型对比图表
- **并排柱状图**: LightGBM vs Logistic Regression
- **性能对比矩阵**: 多指标综合对比
- **最佳模型雷达图**: 最优配置多维度分析

## 使用示例 / Usage Examples

### 基础使用流程
```python
# 1. 创建调试器
tuner = HyperparameterTuner(model_type='lightgbm', random_state=42)

# 2. 定义超参数组合
param_combinations = [
    {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 5},
    {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 7}
]

# 3. 执行调试
results = tuner.manual_tuning(X_train, X_test, y_train, y_test, param_combinations)

# 4. 查看结果
tuner.print_comparison_table(results)

# 5. 生成可视化
tuner.visualize_hyperparameter_comparison(results, save_path='comparison.png')

# 6. 生成报告
report = tuner.generate_tuning_report(results, save_path='tuning_report.json')
```

### 高级功能使用
```python
# 参数影响分析
param_analysis = tuner.create_parameter_impact_analysis(results)

# 创建对比表格
comparison_df = tuner.create_comparison_table(results)

# 保存最佳模型
best_params = tuner.best_params
best_model = tuner.create_model(best_params)
```

## 输出文件说明 / Output Files Description

### 1. 可视化图表 / Visualization Charts
- `lightgbm_hyperparameter_comparison.png`: LightGBM参数对比图
- `logistic_regression_hyperparameter_comparison.png`: Logistic Regression参数对比图
- `advanced_model_comparison.png`: 高级模型对比图

### 2. 调试报告 / Tuning Reports
- `lightgbm_tuning_report.json`: LightGBM调试详细报告
- `logistic_regression_tuning_report.json`: Logistic Regression调试详细报告
- `hyperparameter_tuning_summary.json`: 综合对比总结报告

### 3. 报告内容结构 / Report Structure
```json
{
  "Model_Type": "lightgbm",
  "Total_Combinations_Tested": 5,
  "Best_Parameters": {...},
  "Best_Metrics": {...},
  "Parameter_Impact_Analysis": {...},
  "All_Results": [...]
}
```

## 最佳实践建议 / Best Practice Recommendations

### 1. 超参数选择策略
- **学习率**: 从0.1开始，逐步降低到0.01、0.001
- **树的数量**: 从100开始，根据性能需求增加到200、300
- **深度控制**: 避免过深，通常5-9层为佳
- **正则化**: 根据过拟合情况调整L1/L2正则化强度

### 2. 搜索策略优化
- **粗调**: 使用随机搜索快速定位最优区间
- **精调**: 使用网格搜索在最优区间内精细搜索
- **验证**: 使用交叉验证确保结果稳定性

### 3. 性能监控要点
- **AUC > 0.8**: 优秀性能
- **AUC 0.7-0.8**: 良好性能
- **AUC < 0.7**: 需要改进

### 4. 可视化分析技巧
- 关注参数变化对AUC的影响趋势
- 对比不同参数组合的综合性能
- 识别过拟合和欠拟合模式

## 系统优势 / System Advantages

### 1. 全面的指标覆盖
- 涵盖分类任务的6个核心指标
- 支持多维度性能评估
- 提供参数影响分析

### 2. 丰富的可视化
- 英文标注，避免乱码问题
- 多种图表类型满足不同分析需求
- 高质量图片输出支持

### 3. 灵活的调试方式
- 支持网格搜索、随机搜索和手动调试
- 可自定义超参数范围
- 支持多种模型类型

### 4. 完整的报告生成
- JSON格式详细报告
- 包含最佳参数和性能指标
- 提供优化建议

## 故障排除 / Troubleshooting

### 常见问题及解决方案

1. **内存不足**
   - 减少参数组合数量
   - 降低数据集大小
   - 使用随机搜索替代网格搜索

2. **训练时间过长**
   - 减少n_estimators数量
   - 使用并行计算 (n_jobs=-1)
   - 限制搜索范围

3. **图表显示异常**
   - 检查matplotlib后端设置
   - 确保输出路径存在
   - 验证数据格式正确性

4. **模型性能不佳**
   - 检查数据预处理质量
   - 尝试更大的参数范围
   - 考虑特征工程优化

## 扩展功能 / Extended Features

### 1. 自定义模型支持
```python
# 扩展支持新模型类型
def create_model(self, params):
    if self.model_type == 'custom_model':
        return CustomModel(**params)
```

### 2. 自定义评估指标
```python
def evaluate_model(self, model, X_train, X_test, y_train, y_test):
    # 添加自定义指标计算
    custom_metric = calculate_custom_metric(y_test, y_pred)
    metrics['custom_metric'] = custom_metric
```

### 3. 分布式训练支持
```python
# 支持分布式超参数搜索
from distributed import Client
client = Client()
```

---

## 联系信息 / Contact Information

如有问题或建议，请联系开发团队或查看项目文档。

For questions or suggestions, please contact the development team or refer to the project documentation.