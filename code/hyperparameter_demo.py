"""
超参数调试演示脚本 / Hyperparameter Tuning Demo Script
演示如何使用超参数调试系统进行模型优化
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from hyperparameter_tuning import HyperparameterTuner, create_sample_hyperparameter_combinations
import matplotlib.pyplot as plt

# 设置随机种子
np.random.seed(42)

def create_sample_dataset(n_samples=10000, n_features=20):
    """创建示例数据集"""
    print("📊 Creating sample dataset...")
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=3,
        n_clusters_per_class=2,
        random_state=42
    )
    
    # 创建特征名称
    feature_names = [f'feature_{i+1}' for i in range(n_features)]
    
    X_df = pd.DataFrame(X, columns=feature_names)
    y_df = pd.Series(y, name='target')
    
    print(f"Dataset created: {X_df.shape[0]} samples, {X_df.shape[1]} features")
    print(f"Target distribution: {y_df.value_counts().to_dict()}")
    
    return X_df, y_df

def demonstrate_lightgbm_tuning(X_train, X_test, y_train, y_test):
    """演示LightGBM超参数调试"""
    print("\n" + "="*60)
    print("LIGHTGBM HYPERPARAMETER TUNING DEMO")
    print("="*60)
    
    # 创建调试器
    tuner = HyperparameterTuner(model_type='lightgbm', random_state=42)
    
    # 获取示例超参数组合
    sample_combinations = create_sample_hyperparameter_combinations()['lightgbm']
    
    # 手动调试
    print("\n🔧 Manual Hyperparameter Tuning...")
    results = tuner.manual_tuning(X_train, X_test, y_train, y_test, sample_combinations)
    
    # 打印对比表格
    tuner.print_comparison_table(results)
    
    # 生成可视化
    print("\n📊 Generating visualizations...")
    tuner.visualize_hyperparameter_comparison(
        results, 
        save_path='D:/Tare_projects/5481project/KKBOX/results/reports/lightgbm_hyperparameter_comparison.png'
    )
    
    # 生成报告
    print("\n📄 Generating tuning report...")
    report = tuner.generate_tuning_report(
        results,
        save_path='D:/Tare_projects/5481project/KKBOX/results/reports/lightgbm_tuning_report.json'
    )
    
    return results, report

def demonstrate_logistic_regression_tuning(X_train, X_test, y_train, y_test):
    """演示Logistic Regression超参数调试"""
    print("\n" + "="*60)
    print("LOGISTIC REGRESSION HYPERPARAMETER TUNING DEMO")
    print("="*60)
    
    # 创建调试器
    tuner = HyperparameterTuner(model_type='logistic_regression', random_state=42)
    
    # 获取示例超参数组合
    sample_combinations = create_sample_hyperparameter_combinations()['logistic_regression']
    
    # 手动调试
    print("\n🔧 Manual Hyperparameter Tuning...")
    results = tuner.manual_tuning(X_train, X_test, y_train, y_test, sample_combinations)
    
    # 打印对比表格
    tuner.print_comparison_table(results)
    
    # 生成可视化
    print("\n📊 Generating visualizations...")
    tuner.visualize_hyperparameter_comparison(
        results,
        save_path='D:/Tare_projects/5481project/KKBOX/results/reports/logistic_regression_hyperparameter_comparison.png'
    )
    
    # 生成报告
    print("\n📄 Generating tuning report...")
    report = tuner.generate_tuning_report(
        results,
        save_path='D:/Tare_projects/5481project/KKBOX/results/reports/logistic_regression_tuning_report.json'
    )
    
    return results, report

def create_advanced_visualization(lgb_results, lr_results):
    """创建高级可视化对比"""
    print("\n📈 Creating advanced comparison visualizations...")
    
    # 确保两个模型的结果数量一致
    min_combinations = min(len(lgb_results), len(lr_results))
    lgb_results = lgb_results[:min_combinations]
    lr_results = lr_results[:min_combinations]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Advanced Hyperparameter Comparison: LightGBM vs Logistic Regression', 
                 fontsize=16, fontweight='bold')
    
    # 1. AUC Score Comparison
    ax1 = axes[0, 0]
    lgb_auc = [r['metrics']['auc'] for r in lgb_results]
    lr_auc = [r['metrics']['auc'] for r in lr_results]
    
    x_pos = np.arange(len(lgb_auc))
    width = 0.35
    
    ax1.bar(x_pos - width/2, lgb_auc, width, label='LightGBM', color='skyblue', alpha=0.7)
    ax1.bar(x_pos + width/2, lr_auc, width, label='Logistic Regression', color='lightcoral', alpha=0.7)
    
    ax1.set_title('AUC Score Comparison', fontweight='bold')
    ax1.set_xlabel('Parameter Combination')
    ax1.set_ylabel('AUC Score')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"C{i+1}" for i in range(len(lgb_auc))])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Accuracy Comparison
    ax2 = axes[0, 1]
    lgb_acc = [r['metrics']['accuracy'] for r in lgb_results]
    lr_acc = [r['metrics']['accuracy'] for r in lr_results]
    
    ax2.bar(x_pos - width/2, lgb_acc, width, label='LightGBM', color='lightgreen', alpha=0.7)
    ax2.bar(x_pos + width/2, lr_acc, width, label='Logistic Regression', color='gold', alpha=0.7)
    
    ax2.set_title('Accuracy Comparison', fontweight='bold')
    ax2.set_xlabel('Parameter Combination')
    ax2.set_ylabel('Accuracy')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"C{i+1}" for i in range(len(lgb_acc))])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. F1 Score Comparison
    ax3 = axes[1, 0]
    lgb_f1 = [r['metrics']['f1'] for r in lgb_results]
    lr_f1 = [r['metrics']['f1'] for r in lr_results]
    
    ax3.bar(x_pos - width/2, lgb_f1, width, label='LightGBM', color='plum', alpha=0.7)
    ax3.bar(x_pos + width/2, lr_f1, width, label='Logistic Regression', color='orange', alpha=0.7)
    
    ax3.set_title('F1 Score Comparison', fontweight='bold')
    ax3.set_xlabel('Parameter Combination')
    ax3.set_ylabel('F1 Score')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"C{i+1}" for i in range(len(lgb_f1))])
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Performance Radar Chart
    ax4 = axes[1, 1]
    
    # 选择最佳结果进行雷达图对比
    best_lgb = max(lgb_results, key=lambda x: x['metrics']['auc'])
    best_lr = max(lr_results, key=lambda x: x['metrics']['auc'])
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
    lgb_values = [
        best_lgb['metrics']['accuracy'],
        best_lgb['metrics']['precision'],
        best_lgb['metrics']['recall'],
        best_lgb['metrics']['f1'],
        best_lgb['metrics']['auc']
    ]
    lr_values = [
        best_lr['metrics']['accuracy'],
        best_lr['metrics']['precision'],
        best_lr['metrics']['recall'],
        best_lr['metrics']['f1'],
        best_lr['metrics']['auc']
    ]
    
    # 创建雷达图
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形
    
    lgb_values += lgb_values[:1]
    lr_values += lr_values[:1]
    
    ax4.plot(angles, lgb_values, 'o-', linewidth=2, label='LightGBM', color='skyblue')
    ax4.fill(angles, lgb_values, alpha=0.25, color='skyblue')
    
    ax4.plot(angles, lr_values, 'o-', linewidth=2, label='Logistic Regression', color='lightcoral')
    ax4.fill(angles, lr_values, alpha=0.25, color='lightcoral')
    
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(metrics)
    ax4.set_ylim(0, 1)
    ax4.set_title('Best Model Performance Comparison', fontweight='bold')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('D:/Tare_projects/5481project/KKBOX/results/reports/advanced_model_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def generate_summary_report(lgb_results, lr_results, lgb_report, lr_report):
    """生成总结报告"""
    print("\n📋 Generating Summary Report...")
    
    summary = {
        "Hyperparameter_Tuning_Summary": {
            "Date": "2025-11-18",
            "Models_Tested": ["LightGBM", "Logistic Regression"],
            "Total_Combinations": len(lgb_results) + len(lr_results),
            "Best_Overall_Model": "",
            "Best_Overall_AUC": 0,
            "Model_Performance": {},
            "Recommendations": []
        }
    }
    
    # 比较最佳模型
    best_lgb = max(lgb_results, key=lambda x: x['metrics']['auc'])
    best_lr = max(lr_results, key=lambda x: x['metrics']['auc'])
    
    if best_lgb['metrics']['auc'] > best_lr['metrics']['auc']:
        summary["Hyperparameter_Tuning_Summary"]["Best_Overall_Model"] = "LightGBM"
        summary["Hyperparameter_Tuning_Summary"]["Best_Overall_AUC"] = best_lgb['metrics']['auc']
        best_params = best_lgb['params']
    else:
        summary["Hyperparameter_Tuning_Summary"]["Best_Overall_Model"] = "Logistic Regression"
        summary["Hyperparameter_Tuning_Summary"]["Best_Overall_AUC"] = best_lr['metrics']['auc']
        best_params = best_lr['params']
    
    # 添加模型性能
    summary["Hyperparameter_Tuning_Summary"]["Model_Performance"]["LightGBM"] = {
        "Best_AUC": best_lgb['metrics']['auc'],
        "Best_Accuracy": best_lgb['metrics']['accuracy'],
        "Best_F1": best_lgb['metrics']['f1'],
        "Best_Parameters": best_lgb['params']
    }
    
    summary["Hyperparameter_Tuning_Summary"]["Model_Performance"]["Logistic_Regression"] = {
        "Best_AUC": best_lr['metrics']['auc'],
        "Best_Accuracy": best_lr['metrics']['accuracy'],
        "Best_F1": best_lr['metrics']['f1'],
        "Best_Parameters": best_lr['params']
    }
    
    # 生成建议
    recommendations = []
    
    if best_lgb['metrics']['auc'] > best_lr['metrics']['auc']:
        recommendations.append("LightGBM shows superior performance for this dataset")
        recommendations.append("Consider using LightGBM for production deployment")
    else:
        recommendations.append("Logistic Regression performs well and offers better interpretability")
        recommendations.append("Consider Logistic Regression for simpler, more interpretable models")
    
    if best_lgb['metrics']['auc'] > 0.8:
        recommendations.append("Excellent model performance achieved (AUC > 0.8)")
    elif best_lgb['metrics']['auc'] > 0.7:
        recommendations.append("Good model performance achieved (AUC > 0.7)")
    else:
        recommendations.append("Consider feature engineering or more complex models for better performance")
    
    summary["Hyperparameter_Tuning_Summary"]["Recommendations"] = recommendations
    
    # 保存总结报告
    import json
    with open('D:/Tare_projects/5481project/KKBOX/results/reports/hyperparameter_tuning_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print("✅ Summary report generated successfully!")
    
    return summary

def main():
    """主函数"""
    print("🚀 Starting Hyperparameter Tuning Demo")
    print("="*60)
    
    # 1. 创建示例数据集
    X, y = create_sample_dataset(n_samples=5000, n_features=15)
    
    # 2. 分割数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # 3. LightGBM超参数调试
    lgb_results, lgb_report = demonstrate_lightgbm_tuning(X_train, X_test, y_train, y_test)
    
    # 4. Logistic Regression超参数调试
    lr_results, lr_report = demonstrate_logistic_regression_tuning(X_train, X_test, y_train, y_test)
    
    # 5. 创建高级可视化
    create_advanced_visualization(lgb_results, lr_results)
    
    # 6. 生成总结报告
    summary = generate_summary_report(lgb_results, lr_results, lgb_report, lr_report)
    
    print("\n🎉 Hyperparameter Tuning Demo Completed!")
    print("📁 Results saved to: D:/Tare_projects/5481project/KKBOX/results/reports/")
    print("\nGenerated files:")
    print("- lightgbm_hyperparameter_comparison.png")
    print("- logistic_regression_hyperparameter_comparison.png")
    print("- advanced_model_comparison.png")
    print("- lightgbm_tuning_report.json")
    print("- logistic_regression_tuning_report.json")
    print("- hyperparameter_tuning_summary.json")

if __name__ == "__main__":
    main()