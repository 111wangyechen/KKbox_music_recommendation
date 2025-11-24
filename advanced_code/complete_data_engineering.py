"""
KKBOX数据集完整处理和优化流程
包含数据检查、可视化分析、数据处理、算法优化、结果对比和模型记录
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
import os
import json
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')

class KKBOXDataEngineer:
    """KKBOX数据工程师类"""
    
    def __init__(self, data_dir='../datasets/data/raw'):
        self.data_dir = data_dir
        self.data = {}
        self.processed_data = None
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_auc = 0
        
        # 创建输出目录
        os.makedirs('../results/visualizations', exist_ok=True)
        os.makedirs('../results/models', exist_ok=True)
        os.makedirs('../results/reports', exist_ok=True)
        
        print("🔧 KKBOX数据工程师初始化完成")
    
    def task1_data_inspection(self):
        """任务1：数据检查"""
        print("\n" + "="*60)
        print("📊 任务1：数据检查")
        print("="*60)
        
        # 加载所有数据文件
        files = {
            'train': 'train.csv',
            'test': 'test.csv', 
            'songs': 'songs.csv',
            'members': 'members.csv',
            'song_extra_info': 'song_extra_info.csv',
            'sample_submission': 'sample_submission.csv'
        }
        
        data_info = {}
        
        for name, file in files.items():
            file_path = os.path.join(self.data_dir, file)
            if os.path.exists(file_path):
                print(f"\n📂 加载 {name} 数据...")
                df = pd.read_csv(file_path)
                self.data[name] = df
                
                # 记录基本信息
                info = {
                    'shape': df.shape,
                    'columns': list(df.columns),
                    'dtypes': df.dtypes.to_dict(),
                    'memory_usage': df.memory_usage(deep=True).sum() / 1024 / 1024,  # MB
                    'missing_values': df.isnull().sum().to_dict(),
                    'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict()
                }
                
                data_info[name] = info
                
                print(f"  📏 形状: {df.shape}")
                print(f"  📋 列数: {len(df.columns)}")
                print(f"  💾 内存使用: {info['memory_usage']:.2f} MB")
                print(f"  ❌ 缺失值: {df.isnull().sum().sum()}")
                
                # 显示前几列数据类型
                print(f"  🔍 数据类型预览:")
                for col, dtype in df.dtypes.head(10).items():
                    print(f"    {col}: {dtype}")
        
        # 保存数据检查报告
        with open('results/reports/data_inspection_report.json', 'w', encoding='utf-8') as f:
            json.dump(data_info, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"\n✅ 数据检查完成，报告已保存到 results/reports/data_inspection_report.json")
        return data_info
    
    def task2_visualization_analysis(self):
        """任务2：可视化分析"""
        print("\n" + "="*60)
        print("📈 任务2：可视化分析")
        print("="*60)
        
        # 主要分析训练数据
        train_df = self.data['train'].copy()
        
        # 设置图表风格
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('KKBOX数据集可视化分析', fontsize=16, fontweight='bold')
        
        # 1. 目标变量分布
        ax1 = axes[0, 0]
        target_counts = train_df['target'].value_counts()
        ax1.pie(target_counts.values, labels=['不重复收听', '重复收听'], autopct='%1.1f%%', 
                colors=['#ff9999', '#66b3ff'], startangle=90)
        ax1.set_title('目标变量分布')
        
        # 2. 来源系统标签分布
        ax2 = axes[0, 1]
        source_tab_counts = train_df['source_system_tab'].value_counts().head(10)
        source_tab_counts.plot(kind='bar', ax=ax2, color='skyblue')
        ax2.set_title('来源系统标签分布 (Top 10)')
        ax2.set_xlabel('来源系统标签')
        ax2.set_ylabel('数量')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. 来源屏幕名称分布
        ax3 = axes[0, 2]
        source_screen_counts = train_df['source_screen_name'].value_counts().head(10)
        source_screen_counts.plot(kind='bar', ax=ax3, color='lightgreen')
        ax3.set_title('来源屏幕名称分布 (Top 10)')
        ax3.set_xlabel('来源屏幕名称')
        ax3.set_ylabel('数量')
        ax3.tick_params(axis='x', rotation=45)
        
        # 4. 来源类型分布
        ax4 = axes[1, 0]
        source_type_counts = train_df['source_type'].value_counts().head(10)
        source_type_counts.plot(kind='bar', ax=ax4, color='orange')
        ax4.set_title('来源类型分布 (Top 10)')
        ax4.set_xlabel('来源类型')
        ax4.set_ylabel('数量')
        ax4.tick_params(axis='x', rotation=45)
        
        # 5. 不同来源系统的目标变量分布
        ax5 = axes[1, 1]
        target_by_source = train_df.groupby('source_system_tab')['target'].mean().sort_values(ascending=False).head(10)
        target_by_source.plot(kind='bar', ax=ax5, color='purple')
        ax5.set_title('不同来源系统的重复收听率')
        ax5.set_xlabel('来源系统标签')
        ax5.set_ylabel('重复收听率')
        ax5.tick_params(axis='x', rotation=45)
        
        # 6. 缺失值分析
        ax6 = axes[1, 2]
        missing_data = train_df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
        if len(missing_data) > 0:
            missing_data.plot(kind='bar', ax=ax6, color='red')
            ax6.set_title('缺失值分布')
            ax6.set_xlabel('特征')
            ax6.set_ylabel('缺失值数量')
            ax6.tick_params(axis='x', rotation=45)
        else:
            ax6.text(0.5, 0.5, '无缺失值', ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('缺失值分布')
        
        plt.tight_layout()
        plt.savefig('results/visualizations/data_exploration.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 额外的深度分析图表
        self._create_advanced_visualizations()
        
        print("✅ 可视化分析完成，图表已保存到 results/visualizations/")
    
    def _create_advanced_visualizations(self):
        """创建高级可视化图表"""
        train_df = self.data['train'].copy()
        
        # 合并歌曲信息
        if 'songs' in self.data:
            songs_df = self.data['songs']
            train_with_songs = train_df.merge(songs_df, on='song_id', how='left')
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('KKBOX高级可视化分析', fontsize=16, fontweight='bold')
            
            # 1. 歌曲长度分布
            ax1 = axes[0, 0]
            if 'song_length' in train_with_songs.columns:
                song_lengths = train_with_songs['song_length'].dropna() / 1000 / 60  # 转换为分钟
                ax1.hist(song_lengths, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
                ax1.set_title('歌曲长度分布')
                ax1.set_xlabel('歌曲长度 (分钟)')
                ax1.set_ylabel('频次')
                ax1.axvline(song_lengths.mean(), color='red', linestyle='--', label=f'平均值: {song_lengths.mean():.2f}分钟')
                ax1.legend()
            
            # 2. 流派分布
            ax2 = axes[0, 1]
            if 'genre_ids' in train_with_songs.columns:
                genre_counts = train_with_songs['genre_ids'].value_counts().head(15)
                genre_counts.plot(kind='bar', ax=ax2, color='lightcoral')
                ax2.set_title('音乐流派分布 (Top 15)')
                ax2.set_xlabel('流派ID')
                ax2.set_ylabel('数量')
                ax2.tick_params(axis='x', rotation=45)
            
            # 3. 艺术家分布
            ax3 = axes[1, 0]
            if 'artist_name' in train_with_songs.columns:
                artist_counts = train_with_songs['artist_name'].value_counts().head(15)
                artist_counts.plot(kind='bar', ax=ax3, color='gold')
                ax3.set_title('热门艺术家分布 (Top 15)')
                ax3.set_xlabel('艺术家')
                ax3.set_ylabel('歌曲数量')
                ax3.tick_params(axis='x', rotation=45)
            
            # 4. 歌曲长度与重复收听关系
            ax4 = axes[1, 1]
            if 'song_length' in train_with_songs.columns:
                song_lengths = train_with_songs['song_length'].dropna() / 1000 / 60
                # 采样以提高性能
                sample_data = train_with_songs.sample(n=min(10000, len(train_with_songs)), random_state=42)
                sample_lengths = sample_data['song_length'].dropna() / 1000 / 60
                
                # 创建箱线图
                repeat_data = []
                non_repeat_data = []
                
                for length, target in zip(sample_lengths, sample_data['target']):
                    if target == 1:
                        repeat_data.append(length)
                    else:
                        non_repeat_data.append(length)
                
                ax4.boxplot([non_repeat_data, repeat_data], labels=['不重复收听', '重复收听'])
                ax4.set_title('歌曲长度与重复收听关系')
                ax4.set_ylabel('歌曲长度 (分钟)')
            
            plt.tight_layout()
            plt.savefig('results/visualizations/advanced_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def task3_data_processing(self):
        """任务3：数据处理"""
        print("\n" + "="*60)
        print("🔧 任务3：数据处理")
        print("="*60)
        
        train_df = self.data['train'].copy()
        
        print(f"📊 原始数据形状: {train_df.shape}")
        
        # 1. 处理缺失值
        print("\n🔍 处理缺失值...")
        missing_before = train_df.isnull().sum().sum()
        
        # 对不同类型的缺失值采用不同策略
        # 数值型特征用中位数填充
        numeric_columns = train_df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if train_df[col].isnull().sum() > 0:
                median_val = train_df[col].median()
                train_df[col].fillna(median_val, inplace=True)
                print(f"  {col}: 用中位数 {median_val} 填充 {train_df[col].isnull().sum()} 个缺失值")
        
        # 类别型特征用众数填充
        categorical_columns = train_df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if train_df[col].isnull().sum() > 0:
                mode_val = train_df[col].mode()[0] if len(train_df[col].mode()) > 0 else 'unknown'
                train_df[col].fillna(mode_val, inplace=True)
                print(f"  {col}: 用众数 '{mode_val}' 填充 {train_df[col].isnull().sum()} 个缺失值")
        
        missing_after = train_df.isnull().sum().sum()
        print(f"✅ 缺失值处理完成: {missing_before} → {missing_after}")
        
        # 2. 特征编码
        print("\n🏷️ 特征编码...")
        label_encoders = {}
        
        # 对类别特征进行标签编码
        categorical_features = ['msno', 'song_id', 'source_system_tab', 'source_screen_name', 'source_type']
        
        for feature in categorical_features:
            if feature in train_df.columns:
                le = LabelEncoder()
                # 处理未见过的值
                train_df[feature] = train_df[feature].astype(str)
                le.fit(train_df[feature])
                train_df[feature] = le.transform(train_df[feature])
                label_encoders[feature] = le
                print(f"  {feature}: 编码完成，唯一值数量: {len(le.classes_)}")
        
        # 3. 特征工程
        print("\n⚡ 特征工程...")
        
        # 创建交互特征
        train_df['user_song_interaction'] = train_df.groupby(['msno', 'song_id']).cumcount() + 1
        
        # 创建用户活跃度特征
        user_activity = train_df.groupby('msno').size().reset_index(name='user_activity')
        train_df = train_df.merge(user_activity, on='msno', how='left')
        
        # 创建歌曲流行度特征
        song_popularity = train_df.groupby('song_id').size().reset_index(name='song_popularity')
        train_df = train_df.merge(song_popularity, on='song_id', how='left')
        
        print(f"  ✅ 创建了用户活跃度和歌曲流行度特征")
        
        # 4. 异常值处理
        print("\n🚨 异常值处理...")
        
        # 对数值特征进行异常值检测和处理
        numeric_features = train_df.select_dtypes(include=[np.number]).columns
        numeric_features = [col for col in numeric_features if col != 'target']
        
        for feature in numeric_features:
            if train_df[feature].std() > 0:  # 避免除零错误
                # 使用IQR方法检测异常值
                Q1 = train_df[feature].quantile(0.25)
                Q3 = train_df[feature].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((train_df[feature] < lower_bound) | (train_df[feature] > upper_bound)).sum()
                if outliers > 0:
                    # 用边界值替换异常值
                    train_df[feature] = np.where(train_df[feature] < lower_bound, lower_bound, train_df[feature])
                    train_df[feature] = np.where(train_df[feature] > upper_bound, upper_bound, train_df[feature])
                    print(f"  {feature}: 处理了 {outliers} 个异常值")
        
        # 5. 数据标准化
        print("\n📏 数据标准化...")
        
        scaler = StandardScaler()
        feature_columns = [col for col in train_df.columns if col != 'target']
        
        train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])
        
        print(f"  ✅ 标准化完成，处理了 {len(feature_columns)} 个特征")
        
        # 保存处理后的数据
        self.processed_data = train_df
        train_df.to_csv('../datasets/processed_train_data.csv', index=False)
        
        # 保存编码器和标准化器
        joblib.dump(label_encoders, 'results/label_encoders.pkl')
        joblib.dump(scaler, 'results/scaler.pkl')
        
        print(f"\n✅ 数据处理完成！")
        print(f"📊 处理后数据形状: {train_df.shape}")
        print(f"💾 数据已保存到 ../datasets/processed_train_data.csv")
        
        return train_df
    
    def task4_algorithm_optimization(self):
        """任务4：算法优化"""
        print("\n" + "="*60)
        print("🤖 任务4：算法优化")
        print("="*60)
        
        if self.processed_data is None:
            raise ValueError("请先运行数据处理任务")
        
        # 准备数据
        X = self.processed_data.drop('target', axis=1)
        y = self.processed_data['target']
        
        # 数据划分
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"📊 训练集形状: {X_train.shape}")
        print(f"📊 测试集形状: {X_test.shape}")
        print(f"📊 目标变量分布 - 训练集: {y_train.value_counts().to_dict()}")
        print(f"📊 目标变量分布 - 测试集: {y_test.value_counts().to_dict()}")
        
        # 定义要测试的算法
        algorithms = {
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                n_jobs=-1
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss'
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                random_state=42,
                max_iter=1000,
                n_jobs=-1
            )
        }
        
        # 训练和评估每个算法
        results = {}
        
        for name, model in algorithms.items():
            print(f"\n🔄 训练 {name} 模型...")
            
            # 训练模型
            start_time = datetime.now()
            model.fit(X_train, y_train)
            training_time = (datetime.now() - start_time).total_seconds()
            
            # 预测
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)
            
            # 计算指标
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            # 交叉验证
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc', n_jobs=-1)
            
            results[name] = {
                'model': model,
                'auc': auc_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'training_time': training_time,
                'predictions': y_pred_proba,
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            }
            
            print(f"  ✅ {name} 训练完成")
            print(f"    AUC: {auc_score:.4f}")
            print(f"    CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            print(f"    训练时间: {training_time:.2f}秒")
            
            # 更新最佳模型
            if auc_score > self.best_auc:
                self.best_auc = auc_score
                self.best_model = model
        
        self.results = results
        
        print(f"\n🏆 当前最佳模型: {type(self.best_model).__name__}, AUC: {self.best_auc:.4f}")
        
        return results
    
    def task5_result_comparison(self):
        """任务5：结果对比"""
        print("\n" + "="*60)
        print("📊 任务5：结果对比")
        print("="*60)
        
        if not self.results:
            raise ValueError("请先运行算法优化任务")
        
        # 创建结果对比表
        comparison_data = []
        for name, result in self.results.items():
            comparison_data.append({
                '算法': name,
                'AUC': result['auc'],
                'CV_AUC_Mean': result['cv_mean'],
                'CV_AUC_Std': result['cv_std'],
                '训练时间(秒)': result['training_time']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('AUC', ascending=False)
        
        print("\n📈 算法性能对比:")
        print(comparison_df.to_string(index=False, float_format='%.4f'))
        
        # 绘制ROC曲线对比
        plt.figure(figsize=(12, 8))
        
        # 准备测试数据
        X = self.processed_data.drop('target', axis=1)
        y = self.processed_data['target']
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.results)))
        
        for (name, result), color in zip(self.results.items(), colors):
            fpr, tpr, _ = roc_curve(y_test, result['predictions'])
            auc_score = result['auc']
            plt.plot(fpr, tpr, color=color, linewidth=2, 
                    label=f'{name} (AUC = {auc_score:.4f})')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='随机分类器 (AUC = 0.500)')
        plt.xlabel('假正率 (FPR)')
        plt.ylabel('真正率 (TPR)')
        plt.title('所有算法ROC曲线对比')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.savefig('results/visualizations/roc_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 绘制性能对比柱状图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # AUC对比
        bars1 = ax1.bar(comparison_df['算法'], comparison_df['AUC'], color='skyblue')
        ax1.set_title('算法AUC性能对比')
        ax1.set_ylabel('AUC')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # 在柱子上添加数值
        for bar, auc in zip(bars1, comparison_df['AUC']):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{auc:.4f}', ha='center', va='bottom')
        
        # 训练时间对比
        bars2 = ax2.bar(comparison_df['算法'], comparison_df['训练时间(秒)'], color='lightcoral')
        ax2.set_title('算法训练时间对比')
        ax2.set_ylabel('训练时间 (秒)')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # 在柱子上添加数值
        for bar, time in zip(bars2, comparison_df['训练时间(秒)']):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + max(comparison_df['训练时间(秒)'])*0.01,
                    f'{time:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('results/visualizations/performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 保存对比结果
        comparison_df.to_csv('../results/reports/algorithm_comparison.csv', index=False)
        
        print(f"\n✅ 结果对比完成，图表已保存到 ../results/visualizations/")
        print(f"📊 对比结果已保存到 ../results/reports/algorithm_comparison.csv")
        
        return comparison_df
    
    def task6_model_recording(self):
        """任务6：模型记录"""
        print("\n" + "="*60)
        print("💾 任务6：模型记录")
        print("="*60)
        
        if self.best_model is None:
            raise ValueError("请先运行算法优化任务")
        
        # 记录最佳模型信息
        best_model_name = type(self.best_model).__name__
        
        model_config = {
            'model_name': best_model_name,
            'model_type': str(type(self.best_model)),
            'best_auc': self.best_auc,
            'hyperparameters': self.best_model.get_params(),
            'training_date': datetime.now().isoformat(),
            'data_shape': self.processed_data.shape,
            'feature_count': len(self.processed_data.columns) - 1  # 减去target列
        }
        
        # 保存模型配置
        with open('results/reports/best_model_config.json', 'w', encoding='utf-8') as f:
            json.dump(model_config, f, indent=2, ensure_ascii=False, default=str)
        
        # 保存最佳模型
        model_filename = f'results/models/best_model_{best_model_name}.pkl'
        joblib.dump(self.best_model, model_filename)
        
        # 创建详细的模型报告
        report = f"""
# KKBOX推荐系统最佳模型报告

## 模型信息
- **模型名称**: {best_model_name}
- **最佳AUC**: {self.best_auc:.4f}
- **训练时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 超参数配置
"""
        
        for param, value in self.best_model.get_params().items():
            report += f"- **{param}**: {value}\n"
        
        report += f"""
## 性能指标
- **AUC**: {self.best_auc:.4f}
- **数据形状**: {self.processed_data.shape}
- **特征数量**: {len(self.processed_data.columns) - 1}

## 所有算法性能对比
"""
        
        for name, result in self.results.items():
            report += f"- **{name}**: AUC = {result['auc']:.4f}, CV AUC = {result['cv_mean']:.4f} ± {result['cv_std']:.4f}\n"
        
        report += f"""
## 使用说明
1. 模型文件保存在: `{model_filename}`
2. 配置文件保存在: `results/reports/best_model_config.json`
3. 使用方法:
```python
import joblib
model = joblib.load('{model_filename}')
predictions = model.predict_proba(X_test)[:, 1]
```

## 模型特点
- **优势**: AUC最高，性能最优
- **适用场景**: 音乐推荐系统的用户行为预测
- **建议**: 定期重新训练以保持模型性能
"""
        
        # 保存报告
        with open('results/reports/final_model_report.md', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ 模型记录完成！")
        print(f"🏆 最佳模型: {best_model_name}")
        print(f"📊 最佳AUC: {self.best_auc:.4f}")
        print(f"💾 模型已保存到: {model_filename}")
        print(f"📋 配置已保存到: results/reports/best_model_config.json")
        print(f"📄 报告已保存到: results/reports/final_model_report.md")
        
        return model_config
    
    def run_complete_pipeline(self):
        """运行完整的数据工程和算法优化流程"""
        print("🚀 开始运行完整的KKBOX数据工程和算法优化流程...")
        start_time = datetime.now()
        
        try:
            # 执行所有任务
            self.task1_data_inspection()
            self.task2_visualization_analysis()
            self.task3_data_processing()
            self.task4_algorithm_optimization()
            self.task5_result_comparison()
            self.task6_model_recording()
            
            # 计算总耗时
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            print(f"\n🎉 完整流程执行完成！")
            print(f"⏱️ 总耗时: {duration:.2f} 秒")
            print(f"🏆 最佳模型AUC: {self.best_auc:.4f}")
            print(f"📁 所有结果已保存到 results/ 目录")
            
            return True
            
        except Exception as e:
            print(f"❌ 流程执行失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """主函数"""
    print("="*80)
    print("🎵 KKBOX音乐推荐系统 - 数据工程与算法优化")
    print("="*80)
    
    # 初始化数据工程师
    engineer = KKBOXDataEngineer()
    
    # 运行完整流程
    success = engineer.run_complete_pipeline()
    
    if success:
        print("\n" + "="*80)
        print("🎊 数据工程和算法优化完成！")
        print("="*80)
    else:
        print("\n" + "="*80)
        print("❌ 流程执行失败，请检查错误信息")
        print("="*80)

if __name__ == "__main__":
    main()