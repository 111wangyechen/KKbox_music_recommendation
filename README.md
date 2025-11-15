# KKBOX音乐推荐挑战赛项目

## 项目概述

本项目实现了KKBOX音乐推荐挑战赛的解决方案，目标是预测用户是否会在首次收听某首歌曲后的一个月内重复收听。通过实现多种推荐算法并进行全面的评估分析，我们旨在构建一个高效的音乐推荐系统。

## 数据集说明

数据集来源于KKBOX，亚洲领先的音乐流媒体服务，包含以下主要特征：
- `msno`: 用户ID
- `song_id`: 歌曲ID
- `source_system_tab`: 触发事件的标签（如探索、我的音乐库等）
- `source_screen_name`: 用户看到的界面名称
- `source_type`: 用户首次播放音乐的入口点
- `target`: 目标变量（1表示重复收听，0表示不重复收听）

## 项目结构

```
├── data_preprocessing.py  # 数据探索和预处理脚本
├── models.py              # 推荐模型实现（LightGBM、矩阵分解、BPR）
├── result_analysis.py     # 结果分析和可视化脚本
├── main.py                # 主脚本，整合整个工作流程
├── requirements.txt       # 项目依赖
└── README.md              # 项目说明文档
```

## 安装依赖

使用以下命令安装所需依赖：

```bash
pip install -r requirements.txt
```

## 实现的算法

本项目实现了三种推荐算法：

1. **LightGBM**: 基于梯度提升决策树的算法，利用所有特征进行预测
2. **矩阵分解（ALS）**: 基于交替最小二乘法的协同过滤算法
3. **贝叶斯个性化排序（BPR）**: 针对隐式反馈的排序优化算法

## 使用方法

### 完整运行

执行主脚本运行完整的工作流程：

```bash
python main.py
```

这将自动执行以下步骤：
1. 数据探索和预处理
2. 模型训练和超参数调优
3. 模型评估和比较
4. 结果分析和报告生成

### 单独执行特定步骤

#### 数据预处理

```bash
python data_preprocessing.py
```

#### 模型训练和评估

```bash
python models.py
```

#### 结果分析

```bash
python result_analysis.py
```

## 输出文件

运行完成后，将生成以下文件：

1. `processed_train_data.csv` - 预处理后的数据
2. `models/` 目录 - 保存的模型文件
3. `roc_curves.png` - ROC曲线比较图
4. `precision_recall_curves.png` - 精确率-召回率曲线
5. `model_comparison.png` - 模型性能比较图
6. `feature_importance.png` - 特征重要性分析图
7. `confusion_matrix.png` - 混淆矩阵图
8. `classification_report.txt` - 详细分类报告
9. `summary_report.md` - 完整项目总结报告

## 评估指标

主要使用ROC AUC作为评估指标，该指标能够有效衡量二分类模型的性能，特别是在类别不平衡的情况下。

## 模型选择策略

1. **超参数调优**: 使用网格搜索对LightGBM进行参数优化
2. **交叉验证**: 采用分层抽样确保训练和测试集的类别分布一致
3. **模型比较**: 基于ROC AUC分数选择最佳模型

## 改进方向

1. **深度学习模型**: 实现DCN V2或DIN等深度学习架构
2. **特征工程**: 加入更多用户行为特征和物品元数据
3. **模型融合**: 结合多个模型的预测结果提升性能
4. **实时推荐**: 优化模型以支持实时推荐场景

## 注意事项

- 由于原始数据集较大，本脚本默认使用生成的示例数据进行演示
- 要使用真实数据集，请修改数据加载路径并确保内存充足
- 训练过程可能需要较长时间，特别是BPR模型

## 参考资料

- LightGBM: A Highly Efficient Gradient Boosting Decision Tree
- BPR: Bayesian Personalized Ranking from Implicit Feedback
- DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems