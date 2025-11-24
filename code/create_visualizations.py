#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KKBOX 模型结果可视化脚本
基于已有的训练结果生成可视化图表
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 已有的模型评估结果
model_results = {
    'LightGBM': {
        'accuracy': 0.6373,
        'precision': 0.6365,
        'recall': 0.6520,
        'f1': 0.6442,
        'auc': 0.6841
    },
    'Logistic Regression': {
        'accuracy': 0.5942,
        'precision': 0.5913,
        'recall': 0.6283,
        'f1': 0.6092,
        'auc': 0.5920
    },
    'DCN V2': {
        'accuracy': 0.6349,
        'precision': 0.6364,
        'recall': 0.6415,
        'f1': 0.6389,
        'auc': 0.6845
    },
    'DIN': {
        'accuracy': 0.6393,
        'precision': 0.6383,
        'recall': 0.6545,
        'f1': 0.6463,
        'auc': 0.6926
    }
}

def create_model_comparison_visualization():
    """创建模型对比可视化"""
    print("🎨 生成模型对比可视化...")
    
    # 确保可视化目录存在
    os.makedirs('../results/visualizations', exist_ok=True)
    
    # 创建2x2的子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('KKBOX Model Performance Comparison Analysis', fontsize=16, fontweight='bold')
    
    # 提取模型名称和指标
    models = list(model_results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    
    # 1. AUC分数对比
    ax1 = axes[0, 0]
    auc_scores = [model_results[model]['auc'] for model in models]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    bars = ax1.bar(models, auc_scores, color=colors)
    ax1.set_title('AUC Score Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('AUC Score', fontsize=12)
    ax1.set_ylim(0.5, 0.75)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar, score in zip(bars, auc_scores):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. 所有指标对比
    ax2 = axes[0, 1]
    x = np.arange(len(models))
    width = 0.15
    
    metric_colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99']
    
    for i, metric in enumerate(metrics):
        values = [model_results[model][metric] for model in models]
        ax2.bar(x + i*width, values, width, label=metric.capitalize(), 
                color=metric_colors[i], alpha=0.8)
    
    ax2.set_title('All Performance Metrics Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_xlabel('Models', fontsize=12)
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels(models, rotation=45)
    ax2.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
    ax2.grid(True, alpha=0.3)
    
    # 3. 性能雷达图
    ax3 = axes[1, 0]
    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形
    
    for i, model_name in enumerate(models):
        values = [model_results[model_name][metric] for metric in metrics]
        values += values[:1]  # 闭合图形
        ax3.plot(angles, values, 'o-', linewidth=2.5, label=model_name, 
                color=colors[i], markersize=8)
        ax3.fill(angles, values, alpha=0.1, color=colors[i])
    
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
    ax3.set_title('Performance Radar Chart', fontsize=14, fontweight='bold')
    ax3.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0.5, 0.75)
    
    # 4. 模型排名表
    ax4 = axes[1, 1]
    ax4.axis('tight')
    ax4.axis('off')
    
    # 创建排名数据
    ranking_data = []
    for metric in ['auc', 'accuracy', 'precision', 'recall', 'f1']:
        sorted_models = sorted(models, key=lambda x: model_results[x][metric], reverse=True)
        for rank, model in enumerate(sorted_models, 1):
            ranking_data.append({
                'Metric': metric.upper(),
                'Rank': rank,
                'Model': model,
                'Score': f"{model_results[model][metric]:.4f}"
            })
    
    # 创建表格
    df_ranking = pd.DataFrame(ranking_data)
    
    # 只显示每个指标的前2名
    top_rankings = df_ranking[df_ranking['Rank'] <= 2].pivot_table(
        index='Metric', columns='Rank', values='Model', aggfunc='first'
    ).fillna('')
    
    table = ax4.table(cellText=top_rankings.values,
                     rowLabels=top_rankings.index,
                     colLabels=['1st Place', '2nd Place'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.4, 0.4])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # 设置表格样式
    for i in range(len(top_rankings) + 1):
        for j in range(len(top_rankings.columns) + 1):
            if (i, j) in table._cells:  # 确保单元格存在
                cell = table[(i, j)]
                if i == 0:  # 表头
                    cell.set_facecolor('#4CAF50')
                    cell.set_text_props(weight='bold', color='white')
                else:
                    cell.set_facecolor('#f0f0f0')
    
    ax4.set_title('Model Ranking by Metrics', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('../results/visualizations/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig('../results/visualizations/model_comparison.pdf', bbox_inches='tight')
    plt.show()
    
    print("✅ 模型对比可视化已保存")
    print("📁 保存路径: ../results/visualizations/model_comparison.png")

def create_detailed_metrics_chart():
    """创建详细的指标对比图表"""
    print("📊 生成详细指标对比图表...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('KKBOX Model Detailed Performance Analysis', fontsize=16, fontweight='bold')
    
    models = list(model_results.keys())
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    
    # 1. 准确率和召回率对比
    ax1 = axes[0]
    accuracy = [model_results[model]['accuracy'] for model in models]
    recall = [model_results[model]['recall'] for model in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    ax1.bar(x - width/2, accuracy, width, label='Accuracy', color='#FF9999', alpha=0.8)
    ax1.bar(x + width/2, recall, width, label='Recall', color='#66B2FF', alpha=0.8)
    
    ax1.set_xlabel('Models')
    ax1.set_ylabel('Score')
    ax1.set_title('Accuracy vs Recall')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, (acc, rec) in enumerate(zip(accuracy, recall)):
        ax1.text(i - width/2, acc + 0.005, f'{acc:.3f}', ha='center', va='bottom')
        ax1.text(i + width/2, rec + 0.005, f'{rec:.3f}', ha='center', va='bottom')
    
    # 2. 精确率和F1分数对比
    ax2 = axes[1]
    precision = [model_results[model]['precision'] for model in models]
    f1 = [model_results[model]['f1'] for model in models]
    
    ax2.bar(x - width/2, precision, width, label='Precision', color='#99FF99', alpha=0.8)
    ax2.bar(x + width/2, f1, width, label='F1-Score', color='#FFCC99', alpha=0.8)
    
    ax2.set_xlabel('Models')
    ax2.set_ylabel('Score')
    ax2.set_title('Precision vs F1-Score')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, (prec, f1_score) in enumerate(zip(precision, f1)):
        ax2.text(i - width/2, prec + 0.005, f'{prec:.3f}', ha='center', va='bottom')
        ax2.text(i + width/2, f1_score + 0.005, f'{f1_score:.3f}', ha='center', va='bottom')
    
    # 3. 综合性能热力图
    ax3 = axes[2]
    
    # 创建热力图数据
    metrics_data = []
    for model in models:
        row = [model_results[model][metric] for metric in ['accuracy', 'precision', 'recall', 'f1', 'auc']]
        metrics_data.append(row)
    
    metrics_df = pd.DataFrame(metrics_data, 
                             index=models, 
                             columns=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC'])
    
    sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax3, 
                cbar_kws={'label': 'Score'})
    ax3.set_title('Performance Metrics Heatmap')
    ax3.set_xlabel('Metrics')
    ax3.set_ylabel('Models')
    
    plt.tight_layout()
    plt.savefig('../results/visualizations/detailed_metrics_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ 详细指标分析图表已保存")

def generate_performance_report():
    """生成性能报告"""
    print("📋 生成性能报告...")
    
    # 确保报告目录存在
    os.makedirs('../results/reports', exist_ok=True)
    
    # 找出最佳模型
    models = list(model_results.keys())
    best_auc_model = max(model_results.keys(), key=lambda x: model_results[x]['auc'])
    best_accuracy_model = max(model_results.keys(), key=lambda x: model_results[x]['accuracy'])
    best_f1_model = max(model_results.keys(), key=lambda x: model_results[x]['f1'])
    
    report = {
        "Generation_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Model_Evaluation_Results": model_results,
        "Performance_Analysis": {
            "Best_AUC_Model": {
                "Model_Name": best_auc_model,
                "AUC_Score": model_results[best_auc_model]['auc']
            },
            "Best_Accuracy_Model": {
                "Model_Name": best_accuracy_model,
                "Accuracy": model_results[best_accuracy_model]['accuracy']
            },
            "Best_F1_Score_Model": {
                "Model_Name": best_f1_model,
                "F1_Score": model_results[best_f1_model]['f1']
            }
        },
        "Model_Ranking": {
            "By_AUC": sorted(models, key=lambda x: model_results[x]['auc'], reverse=True),
            "By_Accuracy": sorted(models, key=lambda x: model_results[x]['accuracy'], reverse=True),
            "By_F1_Score": sorted(models, key=lambda x: model_results[x]['f1'], reverse=True)
        }
    }
    
    # 保存报告
    with open('../results/reports/model_performance_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # 打印报告摘要
    print("\n" + "="*60)
    print("📊 KKBOX Model Performance Report Summary")
    print("="*60)
    print(f"🏆 Best AUC Model: {best_auc_model} (AUC: {model_results[best_auc_model]['auc']:.4f})")
    print(f"🎯 Best Accuracy Model: {best_accuracy_model} (Accuracy: {model_results[best_accuracy_model]['accuracy']:.4f})")
    print(f"⚖️  Best F1 Score Model: {best_f1_model} (F1: {model_results[best_f1_model]['f1']:.4f})")
    
    print(f"\n📈 Ranking by AUC:")
    for i, model in enumerate(sorted(models, key=lambda x: model_results[x]['auc'], reverse=True), 1):
        print(f"   {i}. {model}: {model_results[model]['auc']:.4f}")
    
    print(f"\n📁 Detailed report saved: ../results/reports/model_performance_report.json")
    
    return report

if __name__ == "__main__":
    print("🚀 Starting model visualization generation...")
    
    # 1. 创建主要对比可视化
    create_model_comparison_visualization()
    
    # 2. 创建详细指标分析
    create_detailed_metrics_chart()
    
    # 3. 生成性能报告
    report = generate_performance_report()
    
    print("\n✅ All visualization charts and reports have been generated!")
    print("📁 View results: ../results/visualizations/")