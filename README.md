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
├── code/                   # 核心代码目录
│   ├── data_preprocessing.py            # 数据探索和预处理脚本
│   ├── models.py                        # 传统推荐模型实现（LightGBM、矩阵分解、BPR）
│   ├── deep_learning_models.py          # 深度学习模型实现（DCN V2、DIN、Transformer）
│   ├── hyperparameter_tuning.py         # 超参数调优脚本
│   ├── model_evaluation_only.py         # 模型评估脚本
│   ├── data_visualization_analysis.py   # 数据可视化分析脚本
│   └── main.py                          # 主脚本，整合整个工作流程
├── config/                 # 配置文件目录
├── datasets/               # 数据集目录
├── docs/                   # 文档目录
├── results/                # 结果输出目录
│   ├── reports/           # 报告文件
│   └── visualizations/    # 可视化图表
├── requirements.txt        # 项目依赖
└── README.md               # 项目说明文档
```

## 安装依赖

使用以下命令安装所需依赖：

```bash
pip install -r requirements.txt
```

## 实现的算法

本项目实现了多种推荐算法，包括传统机器学习算法和深度学习算法：

### 传统机器学习算法
1. **LightGBM**: 基于梯度提升决策树的算法，利用所有特征进行预测，具有训练速度快、精度高的特点
2. **矩阵分解（ALS）**: 基于交替最小二乘法的协同过滤算法，适合处理大规模稀疏数据
3. **贝叶斯个性化排序（BPR）**: 针对隐式反馈的排序优化算法，专注于提升推荐的排序质量

### 深度学习算法
4. **DCN V2（Deep & Cross Network V2）**: 结合交叉网络和深度网络，同时学习显式和隐式特征交互
5. **DIN（Deep Interest Network）**: 专为推荐系统设计的深度神经网络，通过注意力机制动态建模用户兴趣
6. **Transformer-based Recommendation**: 基于Transformer架构的推荐模型，能够捕捉长序列依赖关系

## 使用方法

### 完整运行

执行主脚本运行完整的工作流程：

```bash
cd code
python main.py
```

这将自动执行以下步骤：
1. 数据探索和预处理
2. 模型训练（传统机器学习模型和深度学习模型）
3. 超参数调优
4. 模型评估和比较
5. 结果分析和报告生成
6. 可视化图表生成

### 单独执行特定步骤

#### 数据预处理

```bash
cd code
python data_preprocessing.py
```

#### 传统模型训练和评估

```bash
cd code
python models.py
```

#### 深度学习模型训练和评估

```bash
cd code
python deep_learning_models.py
```

#### 超参数调优

```bash
cd code
python hyperparameter_tuning.py
```

#### 结果分析和可视化

```bash
cd code
python data_visualization_analysis.py
```

## 输出文件

运行完成后，将在 `results/` 目录下生成以下文件：

### 数据处理结果
1. `processed_train_data.csv` - 预处理后的数据
2. `label_encoders.pkl` - 标签编码器
3. `scaler.pkl` - 数据标准化器

### 模型文件
1. `models/` 目录 - 保存的模型文件，包括LightGBM、ALS、BPR、DCN V2、DIN和Transformer模型

### 可视化图表
1. `updated_model_comparison_with_optimized_lightgbm.png` - 更新后的模型比较图
2. `lightgbm_parameter_interactions.png` - LightGBM参数交互图
3. `lightgbm_hyperparameter_analysis.png` - LightGBM超参数分析图
4. `detailed_metrics_analysis.png` - 详细指标分析图
5. `data_distribution_analysis.png` - 数据分布分析图

### 报告文件
1. `KKBOX项目最终总结报告.md` - 完整项目总结报告
2. `updated_model_comparison_summary.md` - 更新后的模型比较总结
3. `lightgbm_hyperparameter_optimization_report.md` - LightGBM超参数优化报告

## 评估指标

主要使用ROC AUC作为评估指标，该指标能够有效衡量二分类模型的性能，特别是在类别不平衡的情况下。

## 模型选择策略

1. **超参数调优**: 使用网格搜索对LightGBM进行参数优化
2. **交叉验证**: 采用分层抽样确保训练和测试集的类别分布一致
3. **模型比较**: 基于ROC AUC分数选择最佳模型

## 已实现的改进

1. **深度学习模型**: 已实现DCN V2、DIN和Transformer等深度学习架构
2. **特征工程**: 加入了用户-歌曲交互特征等更多特征
3. **模型融合**: 支持多种模型的比较和融合
4. **超参数调优**: 实现了自动化的超参数调优
5. **可视化分析**: 生成了详细的可视化图表

## 未来改进方向

1. **更复杂的特征工程**: 加入更多用户行为特征和物品元数据
2. **模型融合优化**: 进一步优化模型融合策略
3. **实时推荐**: 优化模型以支持实时推荐场景
4. **增量学习**: 支持模型的增量更新
5. **多模态融合**: 结合音频特征等多模态信息

## 注意事项

- 由于原始数据集较大，本脚本默认使用生成的示例数据进行演示
- 要使用真实数据集，请修改数据加载路径并确保内存充足
- 训练过程可能需要较长时间，特别是BPR模型

## 参考资料

- LightGBM: A Highly Efficient Gradient Boosting Decision Tree
- BPR: Bayesian Personalized Ranking from Implicit Feedback
- DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems