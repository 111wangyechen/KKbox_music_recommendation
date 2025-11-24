"""
高级数据工程处理模块
包含数据清洗、特征提取、标准化、用户画像构建等功能
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class AdvancedDataEngineer:
    """高级数据工程处理类"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.feature_importance = {}
        self.user_profiles = {}
        self.item_profiles = {}
        
    def advanced_data_cleaning(self, df):
        """
        高级数据清洗
        """
        print("=== 执行高级数据清洗 ===")
        df_cleaned = df.copy()
        
        # 1. 异常值检测和处理
        print("检测和处理异常值...")
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'target':
                Q1 = df_cleaned[col].quantile(0.25)
                Q3 = df_cleaned[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # 用边界值替换异常值
                df_cleaned[col] = np.clip(df_cleaned[col], lower_bound, upper_bound)
        
        # 2. 缺失值高级处理
        print("高级缺失值处理...")
        # 对于数值特征，使用中位数填充
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'target' and df_cleaned[col].isnull().sum() > 0:
                df_cleaned[col].fillna(df_cleaned[col].median(), inplace=True)
        
        # 对于类别特征，使用众数填充
        categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_cleaned[col].isnull().sum() > 0:
                df_cleaned[col].fillna(df_cleaned[col].mode()[0], inplace=True)
        
        # 3. 重复值处理
        print("处理重复值...")
        duplicates_before = df_cleaned.duplicated().sum()
        df_cleaned = df_cleaned.drop_duplicates()
        duplicates_after = df_cleaned.duplicated().sum()
        print(f"删除了 {duplicates_before - duplicates_after} 个重复样本")
        
        print(f"数据清洗完成，数据形状: {df_cleaned.shape}")
        return df_cleaned
    
    def extract_temporal_features(self, df, timestamp_col=None):
        """
        提取时间特征
        """
        print("=== 提取时间特征 ===")
        df_temporal = df.copy()
        
        if timestamp_col and timestamp_col in df_temporal.columns:
            # 转换为datetime类型
            df_temporal[timestamp_col] = pd.to_datetime(df_temporal[timestamp_col])
            
            # 提取各种时间特征
            df_temporal['year'] = df_temporal[timestamp_col].dt.year
            df_temporal['month'] = df_temporal[timestamp_col].dt.month
            df_temporal['day'] = df_temporal[timestamp_col].dt.day
            df_temporal['dayofweek'] = df_temporal[timestamp_col].dt.dayofweek
            df_temporal['hour'] = df_temporal[timestamp_col].dt.hour
            df_temporal['weekend'] = (df_temporal['dayofweek'] >= 5).astype(int)
            
            # 周期性编码
            df_temporal['month_sin'] = np.sin(2 * np.pi * df_temporal['month'] / 12)
            df_temporal['month_cos'] = np.cos(2 * np.pi * df_temporal['month'] / 12)
            df_temporal['day_sin'] = np.sin(2 * np.pi * df_temporal['day'] / 31)
            df_temporal['day_cos'] = np.cos(2 * np.pi * df_temporal['day'] / 31)
            df_temporal['hour_sin'] = np.sin(2 * np.pi * df_temporal['hour'] / 24)
            df_temporal['hour_cos'] = np.cos(2 * np.pi * df_temporal['hour'] / 24)
            
            print("时间特征提取完成")
        else:
            print("未找到时间戳列，跳过时间特征提取")
        
        return df_temporal
    
    def build_user_profiles(self, df):
        """
        构建用户画像
        """
        print("=== 构建用户画像 ===")
        
        # 用户活跃度特征
        user_stats = df.groupby('msno').agg({
            'song_id': 'count',  # 听歌总数
            'target': ['mean', 'sum'],  # 平均重复率，重复次数
        }).reset_index()
        
        user_stats.columns = ['msno', 'total_songs', 'repeat_rate', 'total_repeats']
        
        # 用户活跃度等级
        user_stats['activity_level'] = pd.cut(user_stats['total_songs'], 
                                             bins=[0, 10, 50, 200, float('inf')], 
                                             labels=['低活跃', '中活跃', '高活跃', '超高活跃'])
        
        # 用户偏好特征
        if 'source_system_tab' in df.columns:
            user_source_pref = df.groupby('msno')['source_system_tab'].apply(
                lambda x: x.value_counts().index[0] if len(x) > 0 else 'unknown'
            ).reset_index()
            user_source_pref.columns = ['msno', 'preferred_source_tab']
            user_stats = user_stats.merge(user_source_pref, on='msno', how='left')
        
        # 用户多样性特征
        user_diversity = df.groupby('msno')['song_id'].nunique().reset_index()
        user_diversity.columns = ['msno', 'unique_songs']
        user_stats = user_stats.merge(user_diversity, on='msno', how='left')
        
        # 计算用户多样性指数
        user_stats['diversity_index'] = user_stats['unique_songs'] / user_stats['total_songs']
        
        self.user_profiles = user_stats
        print(f"用户画像构建完成，共 {len(user_stats)} 个用户")
        
        return user_stats
    
    def build_item_profiles(self, df):
        """
        构建歌曲画像
        """
        print("=== 构建歌曲画像 ===")
        
        # 歌曲流行度特征
        song_stats = df.groupby('song_id').agg({
            'msno': 'count',  # 收听次数
            'target': ['mean', 'sum'],  # 平均重复率，重复次数
        }).reset_index()
        
        song_stats.columns = ['song_id', 'play_count', 'repeat_rate', 'total_repeats']
        
        # 歌曲流行度等级
        song_stats['popularity_level'] = pd.cut(song_stats['play_count'], 
                                              bins=[0, 10, 50, 200, float('inf')], 
                                              labels=['冷门', '一般', '热门', '超热门'])
        
        # 歌曲覆盖度（不同用户数）
        song_coverage = df.groupby('song_id')['msno'].nunique().reset_index()
        song_coverage.columns = ['song_id', 'unique_users']
        song_stats = song_stats.merge(song_coverage, on='song_id', how='left')
        
        # 计算歌曲传播指数
        song_stats['spread_index'] = song_stats['unique_users'] / song_stats['play_count']
        
        self.item_profiles = song_stats
        print(f"歌曲画像构建完成，共 {len(song_stats)} 首歌曲")
        
        return song_stats
    
    def create_interaction_features(self, df):
        """
        创建交互特征
        """
        print("=== 创建交互特征 ===")
        df_interaction = df.copy()
        
        # 用户-歌曲交互强度
        user_song_counts = df.groupby(['msno', 'song_id']).size().reset_index(name='interaction_count')
        df_interaction = df_interaction.merge(user_song_counts, on=['msno', 'song_id'], how='left')
        
        # 用户活跃度 × 歌曲流行度
        if hasattr(self, 'user_profiles') and not self.user_profiles.empty:
            df_interaction = df_interaction.merge(
                self.user_profiles[['msno', 'total_songs']], on='msno', how='left'
            )
        
        if hasattr(self, 'item_profiles') and not self.item_profiles.empty:
            df_interaction = df_interaction.merge(
                self.item_profiles[['song_id', 'play_count']], on='song_id', how='left'
            )
            
            # 创建交互特征
            df_interaction['user_activity_x_song_popularity'] = (
                df_interaction['total_songs'] * df_interaction['play_count']
            )
        
        # 来源系统 × 来源类型交互
        if 'source_system_tab' in df_interaction.columns and 'source_type' in df_interaction.columns:
            df_interaction['source_interaction'] = (
                df_interaction['source_system_tab'].astype(str) + '_' + 
                df_interaction['source_type'].astype(str)
            )
        
        print("交互特征创建完成")
        return df_interaction
    
    def feature_scaling(self, df, method='standard'):
        """
        特征标准化
        """
        print(f"=== 执行特征标准化 (方法: {method}) ===")
        df_scaled = df.copy()
        
        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != 'target']
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError(f"未知的标准化方法: {method}")
        
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
        self.scalers[method] = scaler
        
        print(f"特征标准化完成，处理了 {len(numeric_cols)} 个数值特征")
        return df_scaled
    
    def dimensionality_reduction(self, df, method='pca', n_components=50):
        """
        降维处理
        """
        print(f"=== 执行降维处理 (方法: {method}, 组件数: {n_components}) ===")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != 'target']
        
        if len(numeric_cols) <= n_components:
            print(f"特征数量 ({len(numeric_cols)}) 已经小于等于目标组件数 ({n_components})，跳过降维")
            return df
        
        X = df[numeric_cols]
        
        if method == 'pca':
            reducer = PCA(n_components=n_components, random_state=42)
        elif method == 'svd':
            reducer = TruncatedSVD(n_components=n_components, random_state=42)
        else:
            raise ValueError(f"未知的降维方法: {method}")
        
        X_reduced = reducer.fit_transform(X)
        
        # 创建降维后的特征名
        reduced_cols = [f'{method}_{i}' for i in range(n_components)]
        df_reduced = pd.DataFrame(X_reduced, columns=reduced_cols, index=df.index)
        
        # 保留非数值特征和目标变量
        non_numeric_cols = [col for col in df.columns if col not in numeric_cols]
        df_final = pd.concat([df[non_numeric_cols], df_reduced], axis=1)
        
        # 保存降维器
        self.feature_importance[f'{method}_explained_variance'] = reducer.explained_variance_ratio_
        
        print(f"降维完成：从 {len(numeric_cols)} 维降到 {n_components} 维")
        print(f"解释方差比例: {reducer.explained_variance_ratio_.sum():.4f}")
        
        return df_final
    
    def detect_data_drift(self, df1, df2, threshold=0.05):
        """
        检测数据漂移
        """
        print("=== 检测数据漂移 ===")
        
        numeric_cols = df1.select_dtypes(include=[np.number]).columns
        drift_results = {}
        
        for col in numeric_cols:
            if col in df2.columns:
                # 使用Kolmogorov-Smirnov检验
                from scipy.stats import ks_2samp
                statistic, p_value = ks_2samp(df1[col].dropna(), df2[col].dropna())
                
                drift_detected = p_value < threshold
                drift_results[col] = {
                    'ks_statistic': statistic,
                    'p_value': p_value,
                    'drift_detected': drift_detected
                }
        
        drift_summary = {col: info['drift_detected'] for col, info in drift_results.items() if info['drift_detected']}
        
        print(f"检测到 {len(drift_summary)} 个特征存在数据漂移")
        if drift_summary:
            print("漂移特征:", list(drift_summary.keys()))
        
        return drift_results
    
    def generate_feature_report(self, df):
        """
        生成特征报告
        """
        print("=== 生成特征报告 ===")
        
        report = {
            'total_features': len(df.columns),
            'numeric_features': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_features': len(df.select_dtypes(include=['object']).columns),
            'missing_values': df.isnull().sum().sum(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
        }
        
        # 特征统计
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            report['feature_statistics'] = df[numeric_cols].describe().to_dict()
        
        print("特征报告生成完成")
        return report

if __name__ == "__main__":
    # 测试数据工程模块
    from data_preprocessing import create_sample_data
    
    # 创建示例数据
    sample_data = create_sample_data(n_samples=5000)
    
    # 初始化数据工程师
    engineer = AdvancedDataEngineer()
    
    # 执行数据处理流程
    print("开始高级数据处理流程...")
    
    # 1. 数据清洗
    cleaned_data = engineer.advanced_data_cleaning(sample_data)
    
    # 2. 构建用户画像
    user_profiles = engineer.build_user_profiles(cleaned_data)
    
    # 3. 构建歌曲画像
    item_profiles = engineer.build_item_profiles(cleaned_data)
    
    # 4. 创建交互特征
    interaction_data = engineer.create_interaction_features(cleaned_data)
    
    # 5. 特征标准化
    scaled_data = engineer.feature_scaling(interaction_data, method='standard')
    
    # 6. 生成特征报告
    feature_report = engineer.generate_feature_report(scaled_data)
    
    print("\n=== 处理结果摘要 ===")
    print(f"原始数据形状: {sample_data.shape}")
    print(f"清洗后数据形状: {cleaned_data.shape}")
    print(f"交互特征数据形状: {interaction_data.shape}")
    print(f"标准化后数据形状: {scaled_data.shape}")
    print(f"用户画像: {len(user_profiles)} 个用户")
    print(f"歌曲画像: {len(item_profiles)} 首歌曲")
    
    print("\n特征报告:")
    for key, value in feature_report.items():
        print(f"{key}: {value}")