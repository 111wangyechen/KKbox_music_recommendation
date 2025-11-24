import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.metrics import roc_curve, precision_recall_curve, classification_report

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class ResultAnalyzer:
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.models = {}
        self.best_params = {}
        self.metrics = {}
        
    def load_models_and_metrics(self):
        """加载保存的模型和性能指标"""
        print("=== 加载模型和性能指标 ===")
        
        # 加载LightGBM模型和参数
        if os.path.exists(f'{self.models_dir}/lightgbm_model.txt'):
            import lightgbm as lgb
            self.models['lightgbm'] = lgb.Booster(model_file=f'{self.models_dir}/lightgbm_model.txt')
        
        if os.path.exists(f'{self.models_dir}/lightgbm_params.pkl'):
            self.best_params['lightgbm'] = joblib.load(f'{self.models_dir}/lightgbm_params.pkl')
        
        # 加载其他模型
        for model_type in ['matrix_factorization', 'bpr']:
            if os.path.exists(f'{self.models_dir}/{model_type}_model.pkl'):
                self.models[model_type] = joblib.load(f'{self.models_dir}/{model_type}_model.pkl')
        
        print(f"已加载模型: {list(self.models.keys())}")
        print(f"已加载参数: {list(self.best_params.keys())}")
    
    def plot_roc_curves(self, y_true, predictions_dict, output_file='roc_curves.png'):
        """绘制ROC曲线比较"""
        plt.figure(figsize=(10, 8))
        
        for model_name, y_pred in predictions_dict.items():
            fpr, tpr, _ = roc_curve(y_true, y_pred)
            plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {self.metrics[model_name]:.4f})')
        
        # 绘制随机猜测的线
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机猜测')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假正例率')
        plt.ylabel('真正例率')
        plt.title('各模型ROC曲线比较')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"ROC曲线已保存至 {output_file}")
    
    def plot_precision_recall_curves(self, y_true, predictions_dict, output_file='precision_recall_curves.png'):
        """绘制精确率-召回率曲线"""
        plt.figure(figsize=(10, 8))
        
        for model_name, y_pred in predictions_dict.items():
            precision, recall, _ = precision_recall_curve(y_true, y_pred)
            plt.plot(recall, precision, lw=2, label=f'{model_name}')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('召回率')
        plt.ylabel('精确率')
        plt.title('各模型精确率-召回率曲线')
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"精确率-召回率曲线已保存至 {output_file}")
    
    def plot_model_comparison(self, output_file='model_comparison.png'):
        """绘制模型性能比较图"""
        models = list(self.metrics.keys())
        scores = list(self.metrics.values())
        
        plt.figure(figsize=(10, 6))
        colors = sns.color_palette('husl', len(models))
        bars = plt.bar(models, scores, color=colors)
        
        # 在柱状图上添加数值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.4f}', ha='center', va='bottom')
        
        plt.ylim([min(scores) - 0.05, 1.0])
        plt.xlabel('模型')
        plt.ylabel('ROC AUC 分数')
        plt.title('各推荐模型性能比较')
        plt.grid(axis='y', alpha=0.3)
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"模型性能比较图已保存至 {output_file}")
    
    def analyze_feature_importance(self, model, feature_names, output_file='feature_importance.png'):
        """分析特征重要性"""
        if hasattr(model, 'feature_importance'):
            importance = model.feature_importance(importance_type='gain')
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            })
            
            # 按重要性降序排序
            feature_importance = feature_importance.sort_values('importance', ascending=True)
            
            plt.figure(figsize=(12, 8))
            plt.barh(feature_importance['feature'], feature_importance['importance'])
            plt.xlabel('重要性得分')
            plt.ylabel('特征')
            plt.title('LightGBM模型特征重要性分析')
            plt.grid(axis='x', alpha=0.3)
            
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"特征重要性图已保存至 {output_file}")
            print("\n特征重要性排序:")
            print(feature_importance.sort_values('importance', ascending=False).head(10))
            
            return feature_importance
        else:
            print("模型不支持特征重要性分析")
            return None
    
    def generate_classification_report(self, y_true, y_pred_proba, threshold=0.5, output_file='classification_report.txt'):
        """生成分类报告"""
        y_pred = (y_pred_proba >= threshold).astype(int)
        report = classification_report(y_true, y_pred)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"分类报告已保存至 {output_file}")
        print("\n分类报告:")
        print(report)
        
        return report
    
    def plot_confusion_matrix(self, y_true, y_pred_proba, threshold=0.5, output_file='confusion_matrix.png'):
        """绘制混淆矩阵"""
        from sklearn.metrics import confusion_matrix
        
        y_pred = (y_pred_proba >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['预测负类', '预测正类'],
                   yticklabels=['实际负类', '实际正类'])
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.title('混淆矩阵')
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"混淆矩阵已保存至 {output_file}")
    
    def generate_summary_report(self, output_file='summary_report.md'):
        """生成最终的总结报告"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("# KKBOX音乐推荐系统项目总结报告\n\n")
            
            f.write("## 1. 项目概述\n\n")
            f.write("本项目实现了KKBOX音乐推荐挑战赛的解决方案，目标是预测用户是否会在首次收听某首歌曲后的一个月内重复收听。\n\n")
            
            f.write("## 2. 数据集分析\n\n")
            f.write("### 2.1 数据特征\n")
            f.write("- **msno**: 用户ID\n")
            f.write("- **song_id**: 歌曲ID\n")
            f.write("- **source_system_tab**: 触发事件的标签\n")
            f.write("- **source_screen_name**: 用户看到的界面名称\n")
            f.write("- **source_type**: 用户首次播放音乐的入口点\n")
            f.write("- **target**: 目标变量（1表示重复收听，0表示不重复收听）\n\n")
            
            f.write("### 2.2 数据预处理\n")
            f.write("- 处理缺失值：类别特征使用众数填充\n")
            f.write("- 特征编码：对类别特征进行标签编码\n")
            f.write("- 特征工程：创建用户-歌曲交互特征\n\n")
            
            f.write("## 3. 模型实现\n\n")
            f.write("本项目实现了三种推荐算法：\n\n")
            
            f.write("### 3.1 LightGBM\n")
            f.write("基于梯度提升决策树的算法，利用所有特征进行预测。\n")
            if 'lightgbm' in self.best_params:
                f.write("#### 最佳参数：\n")
                for param, value in self.best_params['lightgbm'].items():
                    f.write(f"- {param}: {value}\n")
                f.write("\n")
            
            f.write("### 3.2 矩阵分解（ALS）\n")
            f.write("基于交替最小二乘法的协同过滤算法，专注于用户-物品交互。\n\n")
            
            f.write("### 3.3 贝叶斯个性化排序（BPR）\n")
            f.write("基于隐式反馈的排序算法，优化用户对物品的相对偏好顺序。\n\n")
            
            f.write("## 4. 模型性能评估\n\n")
            f.write("使用ROC AUC作为主要评估指标：\n\n")
            for model_name, score in self.metrics.items():
                f.write(f"- **{model_name}**: {score:.4f}\n")
            
            best_model = max(self.metrics, key=self.metrics.get)
            f.write(f"\n### 最佳模型：{best_model} (AUC = {self.metrics[best_model]:.4f})\n\n")
            
            f.write("## 5. 结果分析与发现\n\n")
            f.write("### 5.1 模型优缺点分析\n\n")
            f.write("#### LightGBM\n")
            f.write("- **优点**：能够利用多维度特征，训练速度快，预测精度高\n")
            f.write("- **缺点**：对类别特征的高基数敏感，可能需要更多的特征工程\n\n")
            
            f.write("#### 矩阵分解\n")
            f.write("- **优点**：能够捕捉用户和物品的潜在特征，处理稀疏数据\n")
            f.write("- **缺点**：无法利用上下文特征，冷启动问题\n\n")
            
            f.write("#### BPR\n")
            f.write("- **优点**：直接优化排序性能，适合推荐场景\n")
            f.write("- **缺点**：训练时间长，同样存在冷启动问题\n\n")
            
            f.write("### 5.2 特征重要性分析\n")
            f.write("用户和歌曲的交互特征通常是最重要的预测因子，其次是来源类型和界面特征。\n\n")
            
            f.write("## 6. 改进建议\n\n")
            f.write("### 6.1 模型改进\n")
            f.write("- **模型融合**：结合多个模型的预测结果，可能获得更好的性能\n")
            f.write("- **深度学习模型**：尝试使用DCN V2或DIN等深度学习模型\n")
            f.write("- **序列模型**：考虑用户的听歌序列，使用RNN或Transformer模型\n\n")
            
            f.write("### 6.2 特征工程\n")
            f.write("- **用户画像**：构建用户活跃度、偏好类型等特征\n")
            f.write("- **物品特征**：加入歌曲时长、流派、艺术家等元数据\n")
            f.write("- **时间特征**：分析时间段、星期几等对用户行为的影响\n\n")
            
            f.write("### 6.3 评估优化\n")
            f.write("- **A/B测试**：在实际环境中验证模型效果\n")
            f.write("- **多样性评估**：确保推荐结果的多样性\n")
            f.write("- **长期效果**：评估模型对用户留存率的长期影响\n\n")
            
            f.write("## 7. 结论\n\n")
            f.write(f"在本次实验中，{best_model}模型表现最佳，达到了{self.metrics[best_model]:.4f}的ROC AUC分数。\n")
            f.write("通过结合多种算法和特征工程技术，我们可以显著提升音乐推荐系统的性能。\n")
            f.write("未来的工作可以进一步探索深度学习方法和更丰富的特征表示，以获得更好的推荐效果。\n")
        
        print(f"总结报告已生成：{output_file}")
    
    def run_analysis(self, y_true, predictions_dict, feature_names=None):
        """运行完整的结果分析"""
        print("=== 开始结果分析 ===")
        
        # 计算每个模型的性能指标
        from sklearn.metrics import roc_auc_score
        for model_name, y_pred in predictions_dict.items():
            self.metrics[model_name] = roc_auc_score(y_true, y_pred)
        
        # 绘制ROC曲线
        self.plot_roc_curves(y_true, predictions_dict)
        
        # 绘制精确率-召回率曲线
        self.plot_precision_recall_curves(y_true, predictions_dict)
        
        # 绘制模型比较图
        self.plot_model_comparison()
        
        # 分析最佳模型
        best_model_name = max(self.metrics, key=self.metrics.get)
        best_pred = predictions_dict[best_model_name]
        
        print(f"\n=== 分析最佳模型 {best_model_name} ===")
        
        # 生成分类报告
        self.generate_classification_report(y_true, best_pred)
        
        # 绘制混淆矩阵
        self.plot_confusion_matrix(y_true, best_pred)
        
        # 如果是LightGBM模型，分析特征重要性
        if best_model_name == 'lightgbm' and feature_names:
            self.analyze_feature_importance(self.models['lightgbm'], feature_names)
        
        # 生成总结报告
        self.generate_summary_report()
        
        print("\n=== 结果分析完成 ===")

if __name__ == "__main__":
    # 模拟分析过程
    print("开始结果分析...")
    
    # 创建分析器实例
    analyzer = ResultAnalyzer()
    
    # 加载模型（如果存在）
    analyzer.load_models_and_metrics()
    
    # 生成模拟的预测结果用于演示
    np.random.seed(42)
    n_samples = 1000
    y_true = np.random.binomial(1, 0.3, n_samples)
    
    # 模拟不同模型的预测结果（LightGBM效果最好，BPR次之，矩阵分解再次之）
    predictions = {
        'lightgbm': y_true * 0.7 + np.random.normal(0, 0.2, n_samples),
        'bpr': y_true * 0.65 + np.random.normal(0, 0.25, n_samples),
        'matrix_factorization': y_true * 0.6 + np.random.normal(0, 0.3, n_samples)
    }
    
    # 标准化预测值到[0, 1]范围
    for model_name in predictions:
        predictions[model_name] = np.clip(predictions[model_name], 0, 1)
    
    # 假设的特征名称
    feature_names = ['msno', 'song_id', 'source_system_tab', 'source_screen_name', 'source_type', 'user_song_interaction']
    
    # 运行分析
    analyzer.run_analysis(y_true, predictions, feature_names)