"""
超参数调试与优化系统 / Hyperparameter Tuning and Optimization System
支持多种模型的超参数搜索、结果对比分析和可视化
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, log_loss, classification_report)
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import json
import warnings
warnings.filterwarnings('ignore')

# 设置matplotlib支持英文显示
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

class HyperparameterTuner:
    """
    超参数调试类 / Hyperparameter Tuning Class
    """
    
    def __init__(self, model_type='lightgbm', random_state=42):
        self.model_type = model_type
        self.random_state = random_state
        self.best_params = {}
        self.tuning_results = []
        self.training_history = {}
        
    def define_hyperparameter_space(self):
        """定义超参数搜索空间"""
        spaces = {
            'lightgbm': {
                'n_estimators': [50, 100, 200, 300],
                'learning_rate': [0.001, 0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7, 9, -1],
                'num_leaves': [15, 31, 63, 127],
                'subsample': [0.6, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.6, 0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 0.5, 1.0],
                'reg_lambda': [0, 0.1, 0.5, 1.0],
                'min_child_samples': [5, 10, 20, 30]
            },
            'logistic_regression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['liblinear', 'saga', 'lbfgs'],
                'max_iter': [100, 500, 1000, 2000],
                'class_weight': [None, 'balanced']
            },
            'deep_learning': {
                'learning_rate': [0.001, 0.01, 0.1],
                'batch_size': [32, 64, 128, 256],
                'epochs': [10, 20, 50, 100],
                'dropout_rate': [0.1, 0.2, 0.3, 0.5],
                'hidden_units': [[64, 32], [128, 64], [256, 128], [512, 256]],
                'activation': ['relu', 'tanh', 'sigmoid'],
                'optimizer': ['adam', 'sgd', 'rmsprop']
            }
        }
        return spaces.get(self.model_type, {})
    
    def create_model(self, params):
        """根据参数创建模型"""
        if self.model_type == 'lightgbm':
            model = lgb.LGBMClassifier(
                random_state=self.random_state,
                verbose=-1,
                **params
            )
        elif self.model_type == 'logistic_regression':
            model = LogisticRegression(
                random_state=self.random_state,
                **params
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        return model
    
    def evaluate_model(self, model, X_train, X_test, y_train, y_test):
        """评估模型性能"""
        # 训练模型
        model.fit(X_train, y_train)
        
        # 预测
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # 计算指标
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary'),
            'recall': recall_score(y_test, y_pred, average='binary'),
            'f1': f1_score(y_test, y_pred, average='binary'),
            'auc': roc_auc_score(y_test, y_pred_proba),
            'log_loss': log_loss(y_test, y_pred_proba)
        }
        
        return metrics, y_pred, y_pred_proba
    
    def grid_search_tuning(self, X_train, X_test, y_train, y_test, param_grid=None, cv=3):
        """网格搜索超参数优化"""
        print(f"🔍 Starting Grid Search for {self.model_type}...")
        
        if param_grid is None:
            param_space = self.define_hyperparameter_space()
            # 限制搜索范围以避免计算时间过长
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [5, 7, 9]
            } if self.model_type == 'lightgbm' else {
                'C': [0.1, 1, 10],
                'penalty': ['l1', 'l2']
            }
        
        base_model = self.create_model({})
        
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # 评估最佳模型
        best_model = grid_search.best_estimator_
        metrics, _, _ = self.evaluate_model(best_model, X_train, X_test, y_train, y_test)
        
        self.best_params = grid_search.best_params_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'test_metrics': metrics,
            'cv_results': grid_search.cv_results_
        }
    
    def random_search_tuning(self, X_train, X_test, y_train, y_test, n_iter=20, cv=3):
        """随机搜索超参数优化"""
        print(f"🎲 Starting Random Search for {self.model_type}...")
        
        param_space = self.define_hyperparameter_space()
        
        base_model = self.create_model({})
        
        random_search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_space,
            n_iter=n_iter,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1,
            random_state=self.random_state
        )
        
        random_search.fit(X_train, y_train)
        
        # 评估最佳模型
        best_model = random_search.best_estimator_
        metrics, _, _ = self.evaluate_model(best_model, X_train, X_test, y_train, y_test)
        
        self.best_params = random_search.best_params_
        
        return {
            'best_params': random_search.best_params_,
            'best_score': random_search.best_score_,
            'test_metrics': metrics,
            'cv_results': random_search.cv_results_
        }
    
    def manual_tuning(self, X_train, X_test, y_train, y_test, param_combinations):
        """手动指定超参数组合进行对比"""
        print(f"🔧 Starting Manual Tuning for {self.model_type}...")
        
        results = []
        
        for i, params in enumerate(param_combinations):
            print(f"Testing combination {i+1}/{len(param_combinations)}: {params}")
            
            try:
                model = self.create_model(params)
                metrics, _, _ = self.evaluate_model(model, X_train, X_test, y_train, y_test)
                
                result = {
                    'combination_id': i + 1,
                    'params': params,
                    'metrics': metrics
                }
                results.append(result)
                
                print(f"  Accuracy: {metrics['accuracy']:.4f}")
                print(f"  AUC: {metrics['auc']:.4f}")
                print(f"  F1: {metrics['f1']:.4f}")
                
            except Exception as e:
                print(f"  Error: {str(e)}")
                continue
        
        self.tuning_results = results
        return results
    
    def create_comparison_table(self, results=None):
        """创建超参数对比表格"""
        if results is None:
            results = self.tuning_results
        
        if not results:
            print("No tuning results available. Please run tuning first.")
            return None
        
        # 创建对比表格
        comparison_data = []
        
        for result in results:
            row = {
                'Combination ID': result['combination_id']
            }
            
            # 添加超参数
            for param, value in result['params'].items():
                row[param] = value
            
            # 添加指标
            row['Accuracy'] = f"{result['metrics']['accuracy']:.4f}"
            row['Precision'] = f"{result['metrics']['precision']:.4f}"
            row['Recall'] = f"{result['metrics']['recall']:.4f}"
            row['F1 Score'] = f"{result['metrics']['f1']:.4f}"
            row['AUC'] = f"{result['metrics']['auc']:.4f}"
            row['Log Loss'] = f"{result['metrics']['log_loss']:.4f}"
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        return df
    
    def visualize_hyperparameter_comparison(self, results=None, save_path=None):
        """可视化超参数对比结果"""
        if results is None:
            results = self.tuning_results
        
        if not results:
            print("No tuning results available for visualization.")
            return
        
        # 准备数据
        df = self.create_comparison_table(results)
        
        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Hyperparameter Comparison Results', fontsize=16, fontweight='bold')
        
        # 1. Accuracy Comparison
        ax1 = axes[0, 0]
        ax1.bar(range(len(results)), [r['metrics']['accuracy'] for r in results], 
                color='skyblue', alpha=0.7)
        ax1.set_title('Accuracy Comparison', fontweight='bold')
        ax1.set_xlabel('Parameter Combination')
        ax1.set_ylabel('Accuracy')
        ax1.set_xticks(range(len(results)))
        ax1.set_xticklabels([f"C{r['combination_id']}" for r in results])
        ax1.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, acc in enumerate([r['metrics']['accuracy'] for r in results]):
            ax1.text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')
        
        # 2. AUC Comparison
        ax2 = axes[0, 1]
        ax2.bar(range(len(results)), [r['metrics']['auc'] for r in results], 
                color='lightcoral', alpha=0.7)
        ax2.set_title('AUC Comparison', fontweight='bold')
        ax2.set_xlabel('Parameter Combination')
        ax2.set_ylabel('AUC Score')
        ax2.set_xticks(range(len(results)))
        ax2.set_xticklabels([f"C{r['combination_id']}" for r in results])
        ax2.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, auc in enumerate([r['metrics']['auc'] for r in results]):
            ax2.text(i, auc + 0.01, f'{auc:.3f}', ha='center', va='bottom')
        
        # 3. F1 Score Comparison
        ax3 = axes[1, 0]
        ax3.bar(range(len(results)), [r['metrics']['f1'] for r in results], 
                color='lightgreen', alpha=0.7)
        ax3.set_title('F1 Score Comparison', fontweight='bold')
        ax3.set_xlabel('Parameter Combination')
        ax3.set_ylabel('F1 Score')
        ax3.set_xticks(range(len(results)))
        ax3.set_xticklabels([f"C{r['combination_id']}" for r in results])
        ax3.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, f1 in enumerate([r['metrics']['f1'] for r in results]):
            ax3.text(i, f1 + 0.01, f'{f1:.3f}', ha='center', va='bottom')
        
        # 4. Log Loss Comparison
        ax4 = axes[1, 1]
        ax4.bar(range(len(results)), [r['metrics']['log_loss'] for r in results], 
                color='gold', alpha=0.7)
        ax4.set_title('Log Loss Comparison', fontweight='bold')
        ax4.set_xlabel('Parameter Combination')
        ax4.set_ylabel('Log Loss')
        ax4.set_xticks(range(len(results)))
        ax4.set_xticklabels([f"C{r['combination_id']}" for r in results])
        ax4.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, loss in enumerate([r['metrics']['log_loss'] for r in results]):
            ax4.text(i, loss + 0.01, f'{loss:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
    
    def create_parameter_impact_analysis(self, results=None):
        """分析超参数对性能的影响"""
        if results is None:
            results = self.tuning_results
        
        if not results:
            print("No tuning results available for analysis.")
            return
        
        # 分析每个超参数的影响
        param_analysis = {}
        
        # 获取所有超参数名称
        all_params = set()
        for result in results:
            all_params.update(result['params'].keys())
        
        for param in all_params:
            param_values = []
            metric_values = []
            
            for result in results:
                if param in result['params']:
                    param_values.append(result['params'][param])
                    metric_values.append(result['metrics']['auc'])
            
            if param_values:
                # 创建DataFrame进行分析
                param_df = pd.DataFrame({
                    param: param_values,
                    'AUC': metric_values
                })
                
                # 按参数值分组计算平均AUC
                param_analysis[param] = param_df.groupby(param)['AUC'].mean().sort_values(ascending=False)
        
        return param_analysis
    
    def generate_tuning_report(self, results=None, save_path=None):
        """生成超参数调试报告"""
        if results is None:
            results = self.tuning_results
        
        if not results:
            print("No tuning results available for report generation.")
            return
        
        # 找出最佳结果
        best_result = max(results, key=lambda x: x['metrics']['auc'])
        
        # 创建报告
        report = {
            "Model_Type": self.model_type,
            "Total_Combinations_Tested": len(results),
            "Best_Parameters": best_result['params'],
            "Best_Metrics": {
                "Accuracy": best_result['metrics']['accuracy'],
                "Precision": best_result['metrics']['precision'],
                "Recall": best_result['metrics']['recall'],
                "F1_Score": best_result['metrics']['f1'],
                "AUC": best_result['metrics']['auc'],
                "Log_Loss": best_result['metrics']['log_loss']
            },
            "Parameter_Impact_Analysis": {},
            "All_Results": []
        }
        
        # 添加参数影响分析
        param_analysis = self.create_parameter_impact_analysis(results)
        for param, analysis in param_analysis.items():
            report["Parameter_Impact_Analysis"][param] = analysis.to_dict()
        
        # 添加所有结果
        for result in results:
            report["All_Results"].append({
                "Combination_ID": result['combination_id'],
                "Parameters": result['params'],
                "Metrics": result['metrics']
            })
        
        # 保存报告
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"Tuning report saved to {save_path}")
        
        return report
    
    def print_comparison_table(self, results=None):
        """打印超参数对比表格"""
        if results is None:
            results = self.tuning_results
        
        if not results:
            print("No tuning results available.")
            return
        
        df = self.create_comparison_table(results)
        
        print("\n" + "="*80)
        print("HYPERPARAMETER COMPARISON RESULTS")
        print("="*80)
        
        # 显示表格
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', 20)
        
        print(df.to_string(index=False))
        
        # 显示最佳结果
        best_result = max(results, key=lambda x: x['metrics']['auc'])
        print(f"\nBEST COMBINATION (ID: {best_result['combination_id']}):")
        print(f"Parameters: {best_result['params']}")
        print(f"AUC: {best_result['metrics']['auc']:.4f}")
        print(f"Accuracy: {best_result['metrics']['accuracy']:.4f}")
        print(f"F1 Score: {best_result['metrics']['f1']:.4f}")
        print("="*80)


def create_sample_hyperparameter_combinations():
    """创建示例超参数组合"""
    
    # LightGBM示例组合
    lgb_combinations = [
        {'n_estimators': 50, 'learning_rate': 0.1, 'max_depth': 5},
        {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 7},
        {'n_estimators': 200, 'learning_rate': 0.05, 'max_depth': 9},
        {'n_estimators': 100, 'learning_rate': 0.01, 'max_depth': 5},
        {'n_estimators': 150, 'learning_rate': 0.05, 'max_depth': 7}
    ]
    
    # Logistic Regression示例组合
    lr_combinations = [
        {'C': 0.1, 'penalty': 'l2', 'max_iter': 1000},
        {'C': 1.0, 'penalty': 'l2', 'max_iter': 1000},
        {'C': 10.0, 'penalty': 'l2', 'max_iter': 1000},
        {'C': 1.0, 'penalty': 'l1', 'max_iter': 1000},
        {'C': 0.1, 'penalty': 'l1', 'max_iter': 2000}
    ]
    
    return {
        'lightgbm': lgb_combinations,
        'logistic_regression': lr_combinations
    }


# 使用示例
if __name__ == "__main__":
    print("🚀 Hyperparameter Tuning System Initialized")
    print("Available model types: lightgbm, logistic_regression")
    print("Use the HyperparameterTuner class to optimize your models!")