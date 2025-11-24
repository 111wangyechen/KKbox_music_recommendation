#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KKBOX 模型评估和可视化脚本
只运行模型评估、对比可视化和报告生成，不重新训练模型
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class ModelEvaluator:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.processed_data = None
        self.sample_size = 100000  # 与训练时保持一致
        
    def load_processed_data(self):
        """加载处理后的数据"""
        print("📂 加载处理后的数据...")
        
        # 尝试加载处理后的数据
        try:
            # 检查是否有保存的处理后数据
            if os.path.exists('../results/processed_data.pkl'):
                with open('../results/processed_data.pkl', 'rb') as f:
                    self.processed_data = pickle.load(f)
                print(f"✅ 成功加载处理后的数据，形状: {self.processed_data.shape}")
            else:
                print("❌ 未找到处理后的数据文件")
                return None
                
        except Exception as e:
            print(f"❌ 加载数据失败: {str(e)}")
            return None
            
        return self.processed_data
    
    def split_data(self):
        """划分训练集和测试集"""
        print("🔄 划分数据集...")
        
        if self.processed_data is None:
            print("❌ 没有处理后的数据")
            return None, None, None, None
            
        # 准备特征和目标变量
        X = self.processed_data.drop('target', axis=1)
        y = self.processed_data['target']
        
        # 划分数据集
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"✅ 数据划分完成:")
        print(f"   训练集: {X_train.shape}")
        print(f"   测试集: {X_test.shape}")
        print(f"   目标变量分布 - 训练集: {y_train.mean():.3f}, 测试集: {y_test.mean():.3f}")
        
        return X_train, X_test, y_train, y_test
    
    def load_trained_models(self):
        """加载已训练的模型"""
        print("🔄 加载已训练的模型...")
        
        model_files = {
            'LightGBM': '../results/models/lightgbm_model.pkl',
            'Logistic Regression': '../results/models/logistic_regression_model.pkl',
            'DCN V2': '../results/models/dcn_v2_model.h5',
            'DIN': '../results/models/din_model.h5'
        }
        
        loaded_models = {}
        
        for model_name, model_path in model_files.items():
            try:
                if os.path.exists(model_path):
                    if model_name in ['DCN V2', 'DIN']:
                        # 加载TensorFlow模型
                        model = tf.keras.models.load_model(model_path)
                        print(f"✅ 成功加载 {model_name} 模型 (H5格式)")
                    else:
                        # 加载sklearn模型
                        model = joblib.load(model_path)
                        print(f"✅ 成功加载 {model_name} 模型 (PKL格式)")
                    
                    loaded_models[model_name] = model
                else:
                    print(f"⚠️  未找到 {model_name} 模型文件: {model_path}")
                    
            except Exception as e:
                print(f"❌ 加载 {model_name} 模型失败: {str(e)}")
        
        self.models = loaded_models
        print(f"📊 总共加载了 {len(loaded_models)} 个模型")
        return loaded_models
    
    def evaluate_models(self, X_test, y_test):
        """评估所有模型"""
        print("\n📊 评估模型性能...")
        
        if not self.models:
            print("❌ 没有可评估的模型")
            return
            
        for name, model in self.models.items():
            print(f"\n🔍 评估 {name}...")
            
            try:
                if name in ['DCN V2', 'DIN']:
                    # TensorFlow模型预测
                    y_pred_proba = model.predict(X_test, batch_size=1024, verbose=0).flatten()
                    y_pred = (y_pred_proba > 0.5).astype(int)
                else:
                    # sklearn模型预测
                    y_pred = model.predict(X_test)
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X_test)[:, 1]
                    else:
                        y_pred_proba = y_pred
                
                # 计算评估指标
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                auc = roc_auc_score(y_test, y_pred_proba)
                
                # 保存结果
                self.results[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'auc': auc,
                    'y_pred': y_pred,
                    'y_pred_proba': y_pred_proba
                }
                
                print(f"✅ {name} 评估完成:")
                print(f"   Accuracy: {accuracy:.4f}")
                print(f"   Precision: {precision:.4f}")
                print(f"   Recall: {recall:.4f}")
                print(f"   F1-Score: {f1:.4f}")
                print(f"   AUC: {auc:.4f}")
                
            except Exception as e:
                print(f"❌ 评估 {name} 失败: {str(e)}")
                continue
        
        print(f"\n📈 总共评估了 {len(self.results)} 个模型")
    
    def create_comparison_visualization(self, y_test):
        """创建模型对比可视化"""
        print("\n🎨 生成模型对比可视化...")
        
        if not self.results:
            print("❌ 没有评估结果，无法创建可视化")
            return
        
        # 确保可视化目录存在
        os.makedirs('../results/visualizations', exist_ok=True)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('模型性能对比分析', fontsize=16, fontweight='bold')
        
        # 提取模型名称和指标
        models = list(self.results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        
        # AUC分数对比
        ax1 = axes[0, 0]
        auc_scores = [self.results[model]['auc'] for model in models]
        bars = ax1.bar(models, auc_scores, color='skyblue')
        ax1.set_title('AUC Score Comparison')
        ax1.set_ylabel('AUC Score')
        ax1.tick_params(axis='x', rotation=45)
        
        # 添加数值标签
        for bar, score in zip(bars, auc_scores):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.3f}', ha='center', va='bottom')
        
        # 所有指标对比
        ax2 = axes[0, 1]
        x = np.arange(len(models))
        width = 0.15
        
        for i, metric in enumerate(metrics):
            values = [self.results[model][metric] for model in models]
            ax2.bar(x + i*width, values, width, label=metric.capitalize())
        
        ax2.set_title('All Metrics Comparison')
        ax2.set_ylabel('Score')
        ax2.set_xlabel('Models')
        ax2.set_xticks(x + width * 2)
        ax2.set_xticklabels(models, rotation=45)
        ax2.legend()
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # ROC曲线对比
        ax3 = axes[1, 0]
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (model_name, result) in enumerate(self.results.items()):
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
            auc_score = result['auc']
            ax3.plot(fpr, tpr, color=colors[i % len(colors)], 
                    label=f'{model_name} (AUC = {auc_score:.3f})', linewidth=2)
        
        ax3.plot([0, 1], [0, 1], 'k--', linewidth=1)
        ax3.set_title('ROC Curves Comparison')
        ax3.set_xlabel('False Positive Rate')
        ax3.set_ylabel('True Positive Rate')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 性能雷达图
        ax4 = axes[1, 1]
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        for i, model_name in enumerate(models):
            values = [self.results[model_name][metric] for metric in metrics]
            values += values[:1]  # 闭合图形
            ax4.plot(angles, values, 'o-', linewidth=2, label=model_name)
            ax4.fill(angles, values, alpha=0.1)
        
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(metrics)
        ax4.set_title('Performance Radar Chart')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig('../results/visualizations/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ 模型对比可视化已保存")
    
    def select_best_model(self):
        """选择最佳模型"""
        print("\n🏆 选择最佳模型...")
        
        if not self.results:
            print("❌ 没有评估结果")
            return None, None, None
        
        # 基于AUC选择最佳模型
        best_model_name = max(self.results.keys(), key=lambda x: self.results[x]['auc'])
        best_model = self.models.get(best_model_name)
        best_score = self.results[best_model_name]['auc']
        
        print(f"🥇 最佳模型: {best_model_name}")
        print(f"📊 AUC Score: {best_score:.4f}")
        
        # 保存最佳模型信息
        os.makedirs('../results/models', exist_ok=True)
        
        with open('../results/models/best_model_info.json', 'w', encoding='utf-8') as f:
            json.dump({
                'model_name': best_model_name,
                'best_score': best_score,
                'all_metrics': self.results[best_model_name]
            }, f, indent=2, ensure_ascii=False)
        
        return best_model_name, best_model, best_score
    
    def generate_final_report(self):
        """生成最终报告"""
        print("\n📋 生成最终报告...")
        
        if not self.results:
            print("❌ 没有评估结果")
            return None
        
        # 确保报告目录存在
        os.makedirs('../results/reports', exist_ok=True)
        
        report = {
            "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "数据集信息": {
                "原始数据大小": self.sample_size,
                "处理后数据大小": self.processed_data.shape if self.processed_data is not None else None,
                "特征数量": self.processed_data.shape[1] - 1 if self.processed_data is not None else None
            },
            "模型性能对比": {}
        }
        
        for model_name, result in self.results.items():
            report["模型性能对比"][model_name] = {
                "准确率": result['accuracy'],
                "精确率": result['precision'],
                "召回率": result['recall'],
                "F1分数": result['f1'],
                "AUC": result['auc']
            }
        
        # 找出最佳模型
        best_model_name = max(report["模型性能对比"].keys(), 
                            key=lambda x: report["模型性能对比"][x]["AUC"])
        
        report["最佳模型"] = {
            "模型名称": best_model_name,
            "AUC分数": report["模型性能对比"][best_model_name]["AUC"],
            "所有指标": report["模型性能对比"][best_model_name]
        }
        
        # 保存报告
        with open('../results/reports/final_model_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print("✅ 最终报告已生成")
        return report
    
    def run_evaluation_pipeline(self):
        """运行评估流程"""
        print("🚀 开始模型评估和可视化流程...")
        
        try:
            # 1. 加载处理后的数据
            if self.load_processed_data() is None:
                print("❌ 无法加载数据，流程终止")
                return None
            
            # 2. 划分数据
            X_train, X_test, y_train, y_test = self.split_data()
            if X_test is None:
                print("❌ 数据划分失败，流程终止")
                return None
            
            # 3. 加载已训练的模型
            self.load_trained_models()
            if not self.models:
                print("❌ 没有可用的模型，流程终止")
                return None
            
            # 4. 评估模型
            self.evaluate_models(X_test, y_test)
            if not self.results:
                print("❌ 模型评估失败，流程终止")
                return None
            
            # 5. 创建可视化
            self.create_comparison_visualization(y_test)
            
            # 6. 选择最佳模型
            best_model_name, best_model, best_score = self.select_best_model()
            
            # 7. 生成报告
            report = self.generate_final_report()
            
            print("\n" + "="*60)
            print("✅ 评估流程执行成功!")
            print("="*60)
            if best_model_name:
                print(f"🏆 最佳模型: {best_model_name}")
                print(f"📊 AUC Score: {best_score:.4f}")
            print(f"📁 结果保存在: ../results/")
            
            return report
            
        except Exception as e:
            print(f"\n❌ 评估流程执行失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.run_evaluation_pipeline()