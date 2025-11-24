#!/usr/bin/env python3
"""
LightGBM Full Dataset Hyperparameter Training
使用全部数据集对LightGBM进行正式超参数训练
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import lightgbm as lgb
import pickle

class LightGBMFullDatasetTrainer:
    def __init__(self, data_path="D:/Tare_projects/5481project/KKBOX/datasets/data/raw"):
        """初始化训练器"""
        self.data_path = data_path
        self.data = {}
        self.processed_data = None
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_params = None
        
        # 创建输出目录
        os.makedirs('../results', exist_ok=True)
        os.makedirs('../results/models', exist_ok=True)
        os.makedirs('../results/reports', exist_ok=True)
        os.makedirs('../results/visualizations', exist_ok=True)
        
        print(f"🚀 LightGBM全数据集训练器初始化完成")
        print(f"📁 数据路径: {self.data_path}")
    
    def load_all_data(self):
        """加载所有数据文件"""
        print("\n📂 开始加载全部数据集...")
        
        files = {
            'train': 'train.csv',
            'test': 'test.csv', 
            'songs': 'songs.csv',
            'members': 'members.csv',
            'song_extra_info': 'song_extra_info.csv'
        }
        
        for name, file in files.items():
            file_path = os.path.join(self.data_path, file)
            if os.path.exists(file_path):
                print(f"📊 加载 {file}...")
                self.data[name] = pd.read_csv(file_path)
                print(f"✅ {name}: {self.data[name].shape}")
            else:
                print(f"❌ 文件不存在: {file_path}")
                return False
        
        return True
    
    def merge_data(self):
        """合并数据"""
        print("\n🔗 合并数据...")
        
        train_df = self.data['train'].copy()
        
        # 合并用户信息
        if 'members' in self.data:
            train_df = train_df.merge(self.data['members'], on='msno', how='left')
            print(f"✅ 合并用户信息: {train_df.shape}")
        
        # 合并歌曲信息
        if 'songs' in self.data:
            train_df = train_df.merge(self.data['songs'], on='song_id', how='left')
            print(f"✅ 合并歌曲信息: {train_df.shape}")
        
        # 合并歌曲额外信息
        if 'song_extra_info' in self.data:
            train_df = train_df.merge(self.data['song_extra_info'], on='song_id', how='left')
            print(f"✅ 合并歌曲额外信息: {train_df.shape}")
        
        self.processed_data = train_df
        return train_df
    
    def clean_data(self):
        """数据清洗"""
        print("\n🧹 数据清洗...")
        
        df = self.processed_data.copy()
        
        # 1. 处理缺失值
        print("🔍 处理缺失值...")
        missing_before = df.isnull().sum().sum()
        
        # 数值型特征用中位数填充
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
        
        # 类别型特征用众数填充
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'unknown'
                df[col].fillna(mode_val, inplace=True)
        
        missing_after = df.isnull().sum().sum()
        print(f"✅ 缺失值处理: {missing_before} → {missing_after}")
        
        # 2. 特征编码
        print("🏷️ 特征编码...")
        
        # 对类别型特征进行标签编码
        label_encoders = {}
        categorical_features = ['source_system_tab', 'source_screen_name', 'source_type', 'gender', 'genre_ids']
        
        for feature in categorical_features:
            if feature in df.columns:
                le = LabelEncoder()
                df[feature] = le.fit_transform(df[feature].astype(str))
                label_encoders[feature] = le
        
        # 保存标签编码器
        with open('../results/label_encoders_full.pkl', 'wb') as f:
            pickle.dump(label_encoders, f)
        
        self.processed_data = df
        return df
    
    def feature_engineering(self):
        """特征工程"""
        print("\n⚡ 特征工程...")
        
        df = self.processed_data.copy()
        
        # 1. 时间特征
        if 'registration_init_time' in df.columns:
            df['registration_year'] = pd.to_datetime(df['registration_init_time'], format='%Y%m%d', errors='coerce').dt.year
            df['registration_month'] = pd.to_datetime(df['registration_init_time'], format='%Y%m%d', errors='coerce').dt.month
        
        if 'expiration_date' in df.columns:
            df['expiration_year'] = pd.to_datetime(df['expiration_date'], format='%Y%m%d', errors='coerce').dt.year
            df['expiration_month'] = pd.to_datetime(df['expiration_date'], format='%Y%m%d', errors='coerce').dt.month
        
        # 2. 歌曲时长特征
        if 'song_length' in df.columns:
            df['song_length_minutes'] = df['song_length'] / 60000  # 转换为分钟
        
        # 3. 删除不需要的列
        columns_to_drop = ['msno', 'song_id', 'artist_name', 'composer', 'lyricist', 'name', 'isrc']
        existing_columns = [col for col in columns_to_drop if col in df.columns]
        df = df.drop(columns=existing_columns)
        
        print(f"✅ 特征工程完成: {df.shape}")
        
        self.processed_data = df
        return df
    
    def prepare_data(self):
        """准备训练数据"""
        print("\n📊 准备训练数据...")
        
        df = self.processed_data.copy()
        
        # 分离特征和目标变量
        X = df.drop('target', axis=1)
        y = df['target']
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=0.2, 
            random_state=42, 
            stratify=y
        )
        
        print(f"✅ 数据划分完成:")
        print(f"  训练集: {X_train.shape}")
        print(f"  测试集: {X_test.shape}")
        print(f"  目标变量分布 - 训练集: {y_train.value_counts().to_dict()}")
        print(f"  目标变量分布 - 测试集: {y_test.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def define_hyperparameter_space(self):
        """定义超参数搜索空间"""
        return {
            'n_estimators': [100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7, 9, 11],
            'num_leaves': [31, 63, 127, 255],
            'min_child_samples': [20, 50, 100],
            'subsample': [0.6, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 0.5, 1.0],
            'reg_lambda': [0, 0.1, 0.5, 1.0]
        }
    
    def evaluate_model(self, y_true, y_pred, y_pred_proba):
        """评估模型性能"""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'auc': roc_auc_score(y_true, y_pred_proba)
        }
    
    def train_with_cross_validation(self, X_train, y_train, params, cv_folds=5):
        """使用交叉验证训练模型"""
        print(f"\n🔄 使用{cv_folds}折交叉验证训练模型...")
        print(f"📋 超参数: {params}")
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            print(f"  Fold {fold + 1}/{cv_folds}")
            
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            
            # 创建LightGBM数据集
            train_data = lgb.Dataset(X_fold_train, label=y_fold_train)
            val_data = lgb.Dataset(X_fold_val, label=y_fold_val, reference=train_data)
            
            # 训练模型
            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
            )
            
            # 预测和评估
            y_pred_proba = model.predict(X_fold_val)
            y_pred = (y_pred_proba > 0.5).astype(int)
            
            score = roc_auc_score(y_fold_val, y_pred_proba)
            cv_scores.append(score)
            
            print(f"    AUC: {score:.4f}")
        
        mean_score = np.mean(cv_scores)
        std_score = np.std(cv_scores)
        
        print(f"✅ 交叉验证完成:")
        print(f"  平均AUC: {mean_score:.4f} ± {std_score:.4f}")
        
        return mean_score, std_score
    
    def hyperparameter_search(self, X_train, y_train, search_type='grid', n_trials=50):
        """超参数搜索"""
        print(f"\n🔍 开始超参数搜索 ({search_type})...")
        
        param_space = self.define_hyperparameter_space()
        results = []
        
        if search_type == 'grid':
            # 网格搜索 - 选择关键参数进行组合
            key_params = {
                'n_estimators': [200, 300, 500],
                'learning_rate': [0.05, 0.1],
                'max_depth': [7, 9, 11],
                'num_leaves': [127, 255]
            }
            
            import itertools
            param_combinations = list(itertools.product(*key_params.values()))
            param_names = list(key_params.keys())
            
            for i, param_values in enumerate(param_combinations[:20]):  # 限制组合数量
                params = dict(zip(param_names, param_values))
                
                # 添加固定参数
                base_params = {
                    'objective': 'binary',
                    'metric': 'auc',
                    'boosting_type': 'gbdt',
                    'random_state': 42,
                    'verbose': -1
                }
                params.update(base_params)
                
                mean_score, std_score = self.train_with_cross_validation(X_train, y_train, params)
                
                results.append({
                    'params': params,
                    'mean_auc': mean_score,
                    'std_auc': std_score
                })
                
                print(f"  组合 {i+1}: AUC = {mean_score:.4f} ± {std_score:.4f}")
        
        elif search_type == 'random':
            # 随机搜索
            for i in range(n_trials):
                params = {
                    'objective': 'binary',
                    'metric': 'auc',
                    'boosting_type': 'gbdt',
                    'random_state': 42,
                    'verbose': -1
                }
                
                # 随机选择参数
                for param_name, param_values in param_space.items():
                    params[param_name] = np.random.choice(param_values)
                
                mean_score, std_score = self.train_with_cross_validation(X_train, y_train, params)
                
                results.append({
                    'params': params,
                    'mean_auc': mean_score,
                    'std_auc': std_score
                })
                
                print(f"  试验 {i+1}/{n_trials}: AUC = {mean_score:.4f} ± {std_score:.4f}")
        
        # 排序结果
        results.sort(key=lambda x: x['mean_auc'], reverse=True)
        
        return results
    
    def train_final_model(self, X_train, y_train, X_test, y_test, best_params):
        """使用最佳参数训练最终模型"""
        print(f"\n🎯 使用最佳参数训练最终模型...")
        print(f"📋 最佳参数: {best_params}")
        
        # 创建LightGBM数据集
        train_data = lgb.Dataset(X_train, label=y_train)
        test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
        
        # 训练最终模型
        model = lgb.train(
            best_params,
            train_data,
            valid_sets=[test_data],
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)]
        )
        
        # 预测和评估
        y_pred_proba = model.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # 计算性能指标
        metrics = self.evaluate_model(y_test, y_pred, y_pred_proba)
        
        print(f"✅ 最终模型性能:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # 保存模型
        model.save_model('../results/models/lightgbm_full_dataset_model.txt')
        with open('../results/models/lightgbm_full_dataset_params.json', 'w') as f:
            json.dump(best_params, f, indent=2)
        
        self.best_model = model
        self.best_params = best_params
        
        return model, metrics
    
    def create_visualizations(self, X_test, y_test, y_pred_proba, results):
        """创建可视化图表"""
        print("\n📊 创建可视化图表...")
        
        # 1. ROC曲线
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc_score(y_test, y_pred_proba):.4f})')
        plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - LightGBM Full Dataset')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig('../results/visualizations/roc_curve_full_dataset.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 特征重要性
        feature_importance = pd.DataFrame({
            'feature': X_test.columns,
            'importance': self.best_model.feature_importance()
        }).sort_values('importance', ascending=False).head(20)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(data=feature_importance.head(15), x='importance', y='feature')
        plt.title('Top 15 Feature Importance - LightGBM')
        plt.xlabel('Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        plt.savefig('../results/visualizations/feature_importance_full_dataset.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. 超参数搜索结果
        if results:
            plt.figure(figsize=(12, 8))
            auc_scores = [r['mean_auc'] for r in results]
            plt.hist(auc_scores, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            plt.axvline(x=max(auc_scores), color='red', linestyle='--', label=f'Best AUC: {max(auc_scores):.4f}')
            plt.xlabel('AUC Score')
            plt.ylabel('Frequency')
            plt.title('Distribution of AUC Scores in Hyperparameter Search')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig('../results/visualizations/hyperparameter_search_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print("✅ 可视化图表已保存")
    
    def generate_report(self, metrics, results, training_time):
        """生成训练报告"""
        print("\n📄 生成训练报告...")
        
        report = {
            'training_info': {
                'dataset': 'KKBOX Full Dataset',
                'model': 'LightGBM',
                'training_date': datetime.now().isoformat(),
                'training_time_minutes': training_time,
                'data_shape': self.processed_data.shape,
                'feature_count': len(self.processed_data.columns) - 1
            },
            'best_hyperparameters': self.best_params,
            'performance_metrics': metrics,
            'hyperparameter_search_results': results[:10] if results else [],  # 保存前10个最佳结果
            'feature_importance': dict(zip(
                self.processed_data.drop('target', axis=1).columns,
                self.best_model.feature_importance()
            ))
        }
        
        # 保存JSON报告
        with open('../results/reports/lightgbm_full_dataset_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # 创建文本报告
        text_report = f"""
# LightGBM Full Dataset Training Report

## Training Information
- **Dataset**: KKBOX Full Dataset
- **Model**: LightGBM
- **Training Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Training Time**: {training_time:.2f} minutes
- **Data Shape**: {self.processed_data.shape}
- **Feature Count**: {len(self.processed_data.columns) - 1}

## Best Hyperparameters
{json.dumps(self.best_params, indent=2)}

## Performance Metrics
"""
        for metric, value in metrics.items():
            text_report += f"- **{metric.upper()}**: {value:.4f}\n"
        
        text_report += f"""
## Top 10 Feature Importance
"""
        feature_importance = pd.DataFrame({
            'feature': self.processed_data.drop('target', axis=1).columns,
            'importance': self.best_model.feature_importance()
        }).sort_values('importance', ascending=False).head(10)
        
        for _, row in feature_importance.iterrows():
            text_report += f"- **{row['feature']}**: {row['importance']}\n"
        
        with open('../results/reports/lightgbm_full_dataset_report.txt', 'w') as f:
            f.write(text_report)
        
        print("✅ 训练报告已生成")
        return report
    
    def run_full_training(self, search_type='grid', n_trials=30):
        """运行完整的训练流程"""
        start_time = datetime.now()
        
        print("🚀 开始LightGBM全数据集训练流程")
        print("=" * 60)
        
        # 1. 加载数据
        if not self.load_all_data():
            print("❌ 数据加载失败")
            return None
        
        # 2. 合并数据
        self.merge_data()
        
        # 3. 数据清洗
        self.clean_data()
        
        # 4. 特征工程
        self.feature_engineering()
        
        # 5. 准备数据
        X_train, X_test, y_train, y_test = self.prepare_data()
        
        # 6. 超参数搜索
        results = self.hyperparameter_search(X_train, y_train, search_type, n_trials)
        
        # 7. 选择最佳参数
        best_result = results[0]
        best_params = best_result['params']
        
        print(f"\n🏆 最佳超参数组合:")
        print(f"  AUC: {best_result['mean_auc']:.4f} ± {best_result['std_auc']:.4f}")
        print(f"  参数: {best_params}")
        
        # 8. 训练最终模型
        model, metrics = self.train_final_model(X_train, y_train, X_test, y_test, best_params)
        
        # 9. 创建可视化
        y_pred_proba = model.predict(X_test)
        self.create_visualizations(X_test, y_test, y_pred_proba, results)
        
        # 10. 生成报告
        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds() / 60
        report = self.generate_report(metrics, results, training_time)
        
        print("\n" + "=" * 60)
        print("🎉 LightGBM全数据集训练完成!")
        print(f"⏱️  总用时: {training_time:.2f} 分钟")
        print(f"📈 最终AUC: {metrics['auc']:.4f}")
        print(f"📁 结果保存在: ../results/")
        
        return report

def main():
    """主函数"""
    trainer = LightGBMFullDatasetTrainer()
    
    # 运行完整训练流程
    report = trainer.run_full_training(search_type='grid', n_trials=20)
    
    if report:
        print("\n🎯 训练成功完成!")
        print("📊 查看结果文件:")
        print("  - 模型: ../results/models/lightgbm_full_dataset_model.txt")
        print("  - 报告: ../results/reports/lightgbm_full_dataset_report.json")
        print("  - 可视化: ../results/visualizations/")
    else:
        print("❌ 训练失败")

if __name__ == "__main__":
    main()