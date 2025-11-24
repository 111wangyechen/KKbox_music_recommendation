"""
综合模型训练与对比分析 / Comprehensive Model Training and Comparison Analysis
使用逻辑回归、LightGBM、DCN V2、DIN、Wide & Deep进行模型训练对比
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, 
                           recall_score, f1_score, classification_report, 
                           confusion_matrix, roc_curve)
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# 导入自定义模块
from ensemble_optimization import EnsembleOptimizer
from advanced_deep_learning_models import DeepLearningRecommender
from enhanced_feature_engineering import AdvancedFeatureEngineer

class ComprehensiveModelComparison:
    """
    综合模型对比分析类 / Comprehensive Model Comparison Analysis Class
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.feature_engineer = None
        self.ensemble_optimizer = None
        
    def prepare_data(self, df, target_col='target', test_size=0.2, val_size=0.2):
        """
        准备和分割数据 / Prepare and split data
        
        Args:
            df: 数据框
            target_col: 目标列名
            test_size: 测试集比例
            val_size: 验证集比例
            
        Returns:
            data_splits: 数据分割结果
        """
        print("🔄 开始数据准备...")
        
        # 特征工程
        self.feature_engineer = AdvancedFeatureEngineer(random_state=self.random_state)
        df_engineered = self.feature_engineer.fit_transform(df, target_col)
        
        # 分离特征和标签
        X = df_engineered.drop(columns=[target_col])
        y = df_engineered[target_col]
        
        # 分割数据：训练集、验证集、测试集
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=self.random_state, stratify=y_temp
        )
        
        print(f"✅ 数据准备完成:")
        print(f"   训练集: {X_train.shape}")
        print(f"   验证集: {X_val.shape}")
        print(f"   测试集: {X_test.shape}")
        print(f"   特征数量: {X_train.shape[1]}")
        
        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test
        }
    
    def create_models(self):
        """
        创建所有模型 / Create all models
        
        Returns:
            models: 模型字典
        """
        print("🤖 创建模型...")
        
        # 1. 逻辑回归
        lr_model = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000,
            class_weight='balanced'
        )
        
        # 2. LightGBM
        lgb_model = lgb.LGBMClassifier(
            objective='binary',
            metric='auc',
            boosting_type='gbdt',
            num_leaves=31,
            learning_rate=0.05,
            feature_fraction=0.9,
            bagging_fraction=0.8,
            bagging_freq=5,
            verbose=-1,
            random_state=self.random_state,
            n_estimators=100
        )
        
        self.models = {
            'LogisticRegression': lr_model,
            'LightGBM': lgb_model
        }
        
        # 3. 集成学习模型
        self.ensemble_optimizer = EnsembleOptimizer(random_state=self.random_state)
        ensemble_models = self.ensemble_optimizer.create_base_models()
        self.models.update(ensemble_models)
        
        # 4. 深度学习模型
        dl_models = {}
        for model_type in ['DCNv2', 'DIN', 'WideAndDeep']:
            dl_models[model_type] = DeepLearningRecommender(model_type=model_type)
        
        self.models.update(dl_models)
        
        print(f"✅ 模型创建完成，共 {len(self.models)} 个模型:")
        for name in self.models.keys():
            print(f"   - {name}")
        
        return self.models
    
    def train_traditional_models(self, X_train, y_train, X_val, y_val):
        """
        训练传统机器学习模型 / Train traditional ML models
        
        Args:
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
        """
        print("📚 训练传统机器学习模型...")
        
        traditional_models = ['LogisticRegression', 'LightGBM', 'LightGBM_base', 'XGBoost', 'RandomForest']
        
        for model_name in traditional_models:
            if model_name in self.models:
                print(f"   训练 {model_name}...")
                
                if model_name == 'LogisticRegression':
                    # 逻辑回归需要标准化数据
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_val_scaled = scaler.transform(X_val)
                    
                    model = self.models[model_name]
                    model.fit(X_train_scaled, y_train)
                    
                    # 预测和评估
                    y_pred = model.predict(X_val_scaled)
                    y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
                    
                else:
                    # 树模型不需要标准化
                    model = self.models[model_name]
                    model.fit(X_train, y_train)
                    
                    # 预测和评估
                    y_pred = model.predict(X_val)
                    y_pred_proba = model.predict_proba(X_val)[:, 1]
                
                # 计算指标
                metrics = self.calculate_metrics(y_val, y_pred, y_pred_proba)
                self.results[model_name] = metrics
                
                print(f"   ✅ {model_name}: AUC = {metrics['auc']:.4f}")
    
    def train_ensemble_models(self, X_train, y_train, X_val, y_val):
        """
        训练集成学习模型 / Train ensemble models
        
        Args:
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
        """
        print("🎯 训练集成学习模型...")
        
        # 创建集成模型
        voting_soft = self.ensemble_optimizer.create_voting_ensemble('soft')
        stacking_lr = self.ensemble_optimizer.create_stacking_ensemble()
        weighted = self.ensemble_optimizer.create_weighted_ensemble()
        
        ensemble_models = {
            'Voting_Soft': voting_soft,
            'Stacking_LR': stacking_lr,
            'Weighted_Ensemble': weighted
        }
        
        for model_name, model in ensemble_models.items():
            print(f"   训练 {model_name}...")
            
            model.fit(X_train, y_train)
            
            # 预测和评估
            y_pred = model.predict(X_val)
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            
            # 计算指标
            metrics = self.calculate_metrics(y_val, y_pred, y_pred_proba)
            self.results[model_name] = metrics
            
            print(f"   ✅ {model_name}: AUC = {metrics['auc']:.4f}")
    
    def train_deep_learning_models(self, X_train, y_train, X_val, y_val, epochs=30):
        """
        训练深度学习模型 / Train deep learning models
        
        Args:
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据
            epochs: 训练轮数
        """
        print("🧠 训练深度学习模型...")
        
        # 合并训练和验证数据用于深度学习模型的数据准备
        X_train_full = pd.concat([X_train, X_val], ignore_index=True)
        y_train_full = pd.concat([y_train, y_val], ignore_index=True)
        
        # 重新分割
        X_train_dl, X_val_dl, y_train_dl, y_val_dl = train_test_split(
            X_train_full, y_train_full, test_size=0.2, random_state=self.random_state, stratify=y_train_full
        )
        
        dl_model_names = ['DCNv2', 'DIN', 'WideAndDeep']
        
        for model_name in dl_model_names:
            if model_name in self.models:
                print(f"   训练 {model_name}...")
                
                recommender = self.models[model_name]
                
                # 准备数据
                df_train = pd.concat([X_train_dl, y_train_dl], axis=1)
                df_val = pd.concat([X_val_dl, y_val_dl], axis=1)
                
                df_train_processed = recommender.prepare_data(df_train)
                df_val_processed = recommender.prepare_data(df_val)
                
                X_train_processed = df_train_processed.drop(columns='target')
                y_train_processed = df_train_processed['target']
                X_val_processed = df_val_processed.drop(columns='target')
                y_val_processed = df_val_processed['target']
                
                # 训练模型
                history = recommender.train_model(
                    X_train_processed, y_train_processed,
                    X_val_processed, y_val_processed,
                    epochs=epochs, batch_size=512
                )
                
                # 评估模型
                metrics = recommender.evaluate(X_val_processed, y_val_processed)
                self.results[model_name] = metrics
                
                print(f"   ✅ {model_name}: AUC = {metrics['auc']:.4f}")
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """
        计算评估指标 / Calculate evaluation metrics
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_pred_proba: 预测概率
            
        Returns:
            metrics: 指标字典
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1': f1_score(y_true, y_pred, average='binary'),
            'auc': roc_auc_score(y_true, y_pred_proba)
        }
        
        return metrics
    
    def comprehensive_evaluation(self, data_splits, train_deep_learning=True):
        """
        综合评估所有模型 / Comprehensive evaluation of all models
        
        Args:
            data_splits: 数据分割结果
            train_deep_learning: 是否训练深度学习模型
            
        Returns:
            results: 评估结果
        """
        X_train, y_train = data_splits['X_train'], data_splits['y_train']
        X_val, y_val = data_splits['X_val'], data_splits['y_val']
        X_test, y_test = data_splits['X_test'], data_splits['y_test']
        
        print("🚀 开始综合模型评估...")
        
        # 创建模型
        self.create_models()
        
        # 训练传统模型
        self.train_traditional_models(X_train, y_train, X_val, y_val)
        
        # 训练集成模型
        self.train_ensemble_models(X_train, y_train, X_val, y_val)
        
        # 训练深度学习模型
        if train_deep_learning:
            self.train_deep_learning_models(X_train, y_train, X_val, y_val, epochs=20)
        
        # 找出最佳模型
        best_model_name = max(self.results.keys(), key=lambda k: self.results[k]['auc'])
        best_model_auc = self.results[best_model_name]['auc']
        
        print(f"\n🏆 最佳模型: {best_model_name}")
        print(f"📊 最佳AUC: {best_model_auc:.4f}")
        
        return self.results
    
    def generate_comparison_report(self, save_path='results'):
        """
        生成对比分析报告 / Generate comparison analysis report
        
        Args:
            save_path: 保存路径
            
        Returns:
            report: 报告字典
        """
        print("📝 生成对比分析报告...")
        
        # 创建结果DataFrame
        results_df = pd.DataFrame(self.results).T
        results_df = results_df.sort_values('auc', ascending=False)
        
        # 报告内容
        report = {
            'timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_ranking': results_df.to_dict(),
            'best_model': {
                'name': results_df.index[0],
                'auc': results_df.iloc[0]['auc'],
                'accuracy': results_df.iloc[0]['accuracy'],
                'precision': results_df.iloc[0]['precision'],
                'recall': results_df.iloc[0]['recall'],
                'f1': results_df.iloc[0]['f1']
            },
            'performance_summary': {
                'total_models': len(results_df),
                'mean_auc': results_df['auc'].mean(),
                'std_auc': results_df['auc'].std(),
                'auc_range': f"{results_df['auc'].min():.4f} - {results_df['auc'].max():.4f}"
            },
            'model_categories': {
                'traditional_ml': ['LogisticRegression', 'LightGBM', 'XGBoost', 'RandomForest'],
                'ensemble_learning': ['Voting_Soft', 'Stacking_LR', 'Weighted_Ensemble'],
                'deep_learning': ['DCNv2', 'DIN', 'WideAndDeep']
            }
        }
        
        # 保存结果
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 保存详细结果
        results_df.to_csv(f'{save_path}/comprehensive_model_comparison.csv')
        
        # 保存报告
        import json
        with open(f'{save_path}/model_comparison_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 报告已保存到 {save_path}/")
        
        return report, results_df
    
    def visualize_results(self, results_df, save_path='results/visualizations'):
        """
        可视化结果 / Visualize results
        
        Args:
            results_df: 结果DataFrame
            save_path: 保存路径
        """
        print("📊 生成可视化图表...")
        
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 1. 模型性能对比图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # AUC对比
        ax1 = axes[0, 0]
        results_df['auc'].plot(kind='bar', ax=ax1, color='skyblue')
        ax1.set_title('模型AUC对比', fontsize=14, fontweight='bold')
        ax1.set_ylabel('AUC')
        ax1.tick_params(axis='x', rotation=45)
        
        # 准确率对比
        ax2 = axes[0, 1]
        results_df['accuracy'].plot(kind='bar', ax=ax2, color='lightgreen')
        ax2.set_title('模型准确率对比', fontsize=14, fontweight='bold')
        ax2.set_ylabel('准确率')
        ax2.tick_params(axis='x', rotation=45)
        
        # 精确率和召回率对比
        ax3 = axes[1, 0]
        results_df[['precision', 'recall']].plot(kind='bar', ax=ax3)
        ax3.set_title('精确率与召回率对比', fontsize=14, fontweight='bold')
        ax3.set_ylabel('分数')
        ax3.tick_params(axis='x', rotation=45)
        ax3.legend(['精确率', '召回率'])
        
        # F1分数对比
        ax4 = axes[1, 1]
        results_df['f1'].plot(kind='bar', ax=ax4, color='orange')
        ax4.set_title('模型F1分数对比', fontsize=14, fontweight='bold')
        ax4.set_ylabel('F1分数')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/model_performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 综合性能雷达图
        fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
        
        # 选择前5名模型
        top_models = results_df.head(5)
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(top_models)))
        
        for i, (model_name, row) in enumerate(top_models.iterrows()):
            values = [row[metric] for metric in metrics]
            values += values[:1]  # 闭合图形
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(['准确率', '精确率', '召回率', 'F1分数', 'AUC'])
        ax.set_ylim(0, 1)
        ax.set_title('TOP 5 模型综合性能雷达图', fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/top_models_radar_chart.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. 模型类型性能对比
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 按模型类型分组
        model_types = {
            '传统机器学习': ['LogisticRegression', 'LightGBM', 'XGBoost', 'RandomForest'],
            '集成学习': ['Voting_Soft', 'Stacking_LR', 'Weighted_Ensemble'],
            '深度学习': ['DCNv2', 'DIN', 'WideAndDeep']
        }
        
        type_performance = {}
        for type_name, model_list in model_types.items():
            type_models = results_df[results_df.index.isin(model_list)]
            if not type_models.empty:
                type_performance[type_name] = type_models['auc'].mean()
        
        # 绘制柱状图
        bars = ax.bar(type_performance.keys(), type_performance.values(), 
                     color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        
        # 添加数值标签
        for bar, value in zip(bars, type_performance.values()):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_title('不同模型类型平均AUC对比', fontsize=16, fontweight='bold')
        ax.set_ylabel('平均AUC')
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/model_type_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ 可视化图表已保存到 {save_path}/")

# 使用示例
if __name__ == "__main__":
    # 创建综合模型对比分析器
    comparator = ComprehensiveModelComparison(random_state=42)
    
    print("综合模型训练与对比分析系统已准备就绪！")
    print("支持的模型:")
    print("1. 传统机器学习: 逻辑回归、LightGBM、XGBoost、RandomForest")
    print("2. 集成学习: 投票、堆叠、加权集成")
    print("3. 深度学习: DCN V2、DIN、Wide & Deep")
    print("\n主要功能:")
    print("- 自动特征工程")
    print("- 多模型训练对比")
    print("- 综合性能评估")
    print("- 详细报告生成")
    print("- 可视化分析")